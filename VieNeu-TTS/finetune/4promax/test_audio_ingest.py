"""Comprehensive unit & integration tests for Sections 6, 7, 8, 12 (audio ingest,
per-source quality/mic diagnostics, optional denoise config, speaker verification,
GPU-aware ASR, and prepare/recut/audit/conditioning gates).

Uses short synthetic waveforms and mocks; works cleanly on both Python 3.11 and
Python 3.12 without requiring optional soundfile/librosa/faster_whisper installs.
Never modifies real user recordings or starts real model training.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from asr_engine import (
    LocalFasterWhisperASR,
    load_external_transcripts,
    release_asr_model,
    resolve_asr_runtime,
)
from audio_diagnostics import (
    acoustic_similarity,
    analyze_clip_audio,
    analyze_source_file,
    compare_source_mic_profiles,
    compute_acoustic_fingerprint,
    probe_audio_info,
    read_audio_segment,
    stream_source_chunks,
    write_wav_pcm,
)
from common import (
    BASE_REVISION,
    compute_dataset_fingerprint,
    digest,
    fingerprint,
    normalize_text_key,
    pronunciation_dict_info,
    reviewed,
    write_json,
)
from conditioning import load_anchor
from import_recordings import (
    detect_cross_source_duplicates,
    ingest_recordings,
    reconcile_asr_segments,
)
from prepare import (
    build_release_metadata,
    build_train_anchor_for_selected,
    require_ready,
    select_rows,
    verify_approval_gate,
)
from recut import recut
from source_cleaning import (
    CleaningConfigBundle,
    EXTERNAL_ENHANCERS,
    SourceCleaningPolicy,
    apply_source_cleaning,
    check_enhancer_availability,
    load_cleaning_config,
)
from speaker_verify import (
    assign_source_block_split,
    build_train_speaker_reference,
    cluster_speaker_embeddings,
    discover_speaker_encoder_onnx,
    main as speaker_verify_main,
    verify_speakers,
)


def _synth_voice(
    duration_sec: float,
    sr: int = 24000,
    f0: float = 165.0,
    amp: float = 0.22,
    bright: float = 0.25,
    noise_amp: float = 0.0005,
    lead_silence: float = 0.12,
    tail_silence: float = 0.12,
    seed: int = 7,
) -> np.ndarray:
    """Create a realistic speech-like modulated harmonic signal with silent edges."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Modulate pitch and syllable envelope like spoken phrases
    inst_f = f0 * (1.0 + 0.08 * np.sin(2.0 * np.pi * 1.3 * t))
    phase = 2.0 * np.pi * np.cumsum(inst_f) / float(sr)
    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + bright * (0.25 * np.sin(14.0 * phase) + 0.20 * np.sin(21.0 * phase))
    )
    # Syllable bursts with natural brief pauses
    syllable_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * t)
    syllable_env = np.where(syllable_env > 0.25, syllable_env, 0.04)
    wav = amp * sig * syllable_env
    # Enforce clean lead/tail silence
    n_lead = min(n // 3, int(round(lead_silence * sr)))
    n_tail = min(n // 3, int(round(tail_silence * sr)))
    if n_lead > 0:
        wav[:n_lead] = 0.0
    if n_tail > 0:
        wav[n - n_tail :] = 0.0
    if noise_amp > 0:
        wav = wav + rng.normal(0.0, noise_amp, size=n)
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def _approve_decision(row, reviewer="tester", note="Verified clip and context"):
    return {
        "fingerprint": fingerprint(row),
        "decision": "approve",
        "corrected_text": row["text"],
        "transcript_ok": True,
        "speaker_ok": True,
        "audio_ok": True,
        "boundary_ok": True,
        "reviewer": reviewer,
        "note": note,
    }


class TestAudioDiagnosticsAndCleaning(unittest.TestCase):
    def test_measured_vs_estimated_for_clean_noisy_clipping_silent_and_volume_jump(self):
        sr = 24000
        clean = _synth_voice(3.0, sr=sr, amp=0.22, noise_amp=0.0003)
        d_clean = analyze_clip_audio(clean, sr)
        self.assertIn("measured", d_clean)
        self.assertIn("estimated", d_clean)
        self.assertTrue(d_clean["estimated"]["is_estimated_only"])
        self.assertFalse(d_clean["hard_errors"])
        self.assertEqual(d_clean["measured"]["clipping_count"], 0)
        self.assertGreater(d_clean["estimated"]["dynamic_range_db"], 12.0)
        self.assertAlmostEqual(sum(d_clean["measured"]["band_energy_ratio"].values()), 1.0, places=3)

        # Silent audio -> hard error
        silent = np.zeros(sr * 2, dtype=np.float32)
        d_silent = analyze_clip_audio(silent, sr)
        self.assertIn("silence_or_clipping", d_silent["hard_errors"])
        self.assertIn("silent_audio", d_silent["flags"])

        # Clipping audio -> clipping count/rate measured + hard error
        clipped = np.clip(_synth_voice(2.5, sr=sr, amp=2.5), -1.0, 1.0)
        d_clip = analyze_clip_audio(clipped, sr)
        self.assertGreater(d_clip["measured"]["clipping_count"], 0)
        self.assertGreater(d_clip["measured"]["clipping_rate"], 0.005)
        self.assertIn("silence_or_clipping", d_clip["hard_errors"])
        self.assertIn("severe_clipping", d_clip["flags"])

        # High stationary noise floor -> low estimated SNR / high noise floor flag
        noisy = _synth_voice(3.0, sr=sr, amp=0.18, noise_amp=0.08, seed=11)
        d_noisy = analyze_clip_audio(noisy, sr)
        self.assertGreater(d_noisy["estimated"]["noise_floor_db"], d_clean["estimated"]["noise_floor_db"] + 15.0)
        self.assertIn("high_noise_floor", d_noisy["flags"])

        # Sudden volume jump inside utterance
        part1 = _synth_voice(1.5, sr=sr, amp=0.04, lead_silence=0.1, tail_silence=0.0)
        part2 = _synth_voice(1.5, sr=sr, amp=0.45, lead_silence=0.0, tail_silence=0.1)
        jump = np.concatenate([part1, part2])
        d_jump = analyze_clip_audio(jump, sr)
        self.assertGreater(d_jump["measured"]["intra_utterance_level_range_db"], 15.0)
        self.assertGreater(d_jump["measured"]["max_step_level_change_db"], 8.0)
        self.assertIn("check_level_change", d_jump["flags"])

    def test_two_microphones_with_distinct_spectral_and_level_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Mic A: warm/dark low-centroid mic, very quiet room
            mic_a_path = tdir / "mic_a.wav"
            sr_a = 44100
            t_a = np.arange(sr_a * 4) / float(sr_a)
            mic_a = (0.20 * np.sin(2 * np.pi * 180 * t_a) + 0.12 * np.sin(2 * np.pi * 320 * t_a)).astype(np.float32)
            mic_a[: int(0.3 * sr_a)] = 0.0
            mic_a[-int(0.3 * sr_a) :] = 0.0
            write_wav_pcm(mic_a_path, mic_a, sr_a)

            # Mic B: bright high-presence mic, higher room noise floor, different sample rate
            mic_b_path = tdir / "mic_b.wav"
            sr_b = 16000
            rng = np.random.default_rng(42)
            t_b = np.arange(sr_b * 4) / float(sr_b)
            mic_b = (
                0.08 * np.sin(2 * np.pi * 180 * t_b)
                + 0.24 * np.sin(2 * np.pi * 2600 * t_b)
                + 0.20 * np.sin(2 * np.pi * 3800 * t_b)
                + rng.normal(0.0, 0.015, size=len(t_b))
            ).astype(np.float32)
            write_wav_pcm(mic_b_path, mic_b, sr_b)

            rep_a = analyze_source_file(mic_a_path, window_sec=4.0, max_windows=2)
            rep_b = analyze_source_file(mic_b_path, window_sec=4.0, max_windows=2)
            comp = compare_source_mic_profiles({"mic_a.wav": rep_a, "mic_b.wav": rep_b})

            self.assertTrue(comp["distinct_mic_profiles_detected"])
            pair = comp["pairwise"]["mic_a.wav__vs__mic_b.wav"]
            self.assertTrue(pair["distinct_mic_profile_suspected"])
            self.assertGreater(pair["centroid_diff_hz"], 500.0)
            self.assertGreater(pair["spectral_balance_diff_db"], 5.0)
            self.assertEqual(rep_a["recommended_default_cleaning"], "none")
            self.assertEqual(rep_b["recommended_default_cleaning"], "none")

    def test_per_source_cleaning_rejects_blanket_and_reports_external_enhancers_honestly(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = Path(tmp) / "bad.json"
            bad_cfg.write_text(json.dumps({"apply_to_all": True, "mode": "gentle_highpass"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Blanket"):
                load_cleaning_config(bad_cfg)

            good_cfg = Path(tmp) / "good.json"
            good_cfg.write_text(
                json.dumps(
                    {
                        "per_source": {
                            "src_a.wav": {"mode": "none"},
                            "src_b.wav": {"mode": "gentle_highpass", "highpass_hz": 65.0},
                            "src_bad.wav": {"mode": "none", "exclude": True, "exclude_reason": "heavy background music"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            bundle = load_cleaning_config(good_cfg)
            self.assertEqual(bundle.policy_for("src_a.wav").mode, "none")
            self.assertEqual(bundle.policy_for("src_b.wav").mode, "gentle_highpass")
            self.assertTrue(bundle.policy_for("src_bad.wav").exclude)

        # Official URLs verified for all 3 optional external enhancers
        self.assertEqual(EXTERNAL_ENHANCERS["demucs"]["official_url"], "https://github.com/facebookresearch/demucs")
        self.assertEqual(EXTERNAL_ENHANCERS["deepfilternet"]["official_url"], "https://github.com/Rikorose/DeepFilterNet")
        self.assertEqual(EXTERNAL_ENHANCERS["speechbrain"]["official_url"], "https://github.com/speechbrain/speechbrain")

        # When unavailable, never fakes denoised output
        wav = _synth_voice(1.5, sr=16000)
        for mode, tool in (
            ("external_demucs", "demucs"),
            ("external_deepfilternet", "deepfilternet"),
            ("external_speechbrain", "speechbrain"),
        ):
            pol = SourceCleaningPolicy(source="noisy.wav", mode=mode)
            with patch("source_cleaning.importlib.util.find_spec", return_value=None), patch(
                "source_cleaning.shutil.which", return_value=None
            ):
                probe = check_enhancer_availability(tool)
                self.assertFalse(probe["available"])
                self.assertEqual(probe["status"], "unavailable")
                out, meta = apply_source_cleaning(wav, 16000, pol, strict_external=False)
                self.assertFalse(meta["available"])
                self.assertFalse(meta["audio_modified"])
                self.assertTrue(np.allclose(out, wav))
                with self.assertRaises(RuntimeError):
                    apply_source_cleaning(wav, 16000, pol, strict_external=True)


class TestMultiSourceIngestAndBoundaryReconciliation(unittest.TestCase):
    def test_reconcile_fixes_overlapping_asr_timestamps_and_boundary_duplicates(self):
        # 1) Utterance spanning chunk boundary emitted twice (one truncated at edge, one complete)
        # 2) Adjacent distinct utterances with overlapping timestamps [10.0, 14.22] and [14.04, 18.10]
        raw_segments = [
            {"start": 1.0, "end": 4.2, "text": "Câu mở đầu trong chunk một.", "_chunk_margin": 1.0},
            # Boundary-clipped fragment from chunk 0 vs complete utterance from chunk 1
            {"start": 5.0, "end": 8.0, "text": "Đây là câu vượt qua", "_chunk_margin": 0.05},
            {"start": 4.98, "end": 9.4, "text": "Đây là câu vượt qua ranh giới chunk.", "_chunk_margin": 2.4},
            # Distinct consecutive segments with overlapping ASR timestamps (legacy code dropped segment #4!)
            {"start": 10.0, "end": 14.22, "text": "Câu thứ ba có phần cuối chạm nhẹ.", "_chunk_margin": 3.0},
            {"start": 14.04, "end": 18.10, "text": "Câu thứ tư không được phép bị rơi mất.", "_chunk_margin": 3.0},
            # Too short -> should be recorded in rejected with provenance
            {"start": 19.0, "end": 19.4, "text": "Ngắn.", "_chunk_margin": 2.0},
        ]
        accepted, rejected = reconcile_asr_segments(raw_segments, duration_sec=22.0, source_name="demo.wav", pad_sec=0.04)

        texts = [s["text"] for s in accepted]
        self.assertEqual(len(accepted), 4)
        self.assertIn("Đây là câu vượt qua ranh giới chunk.", texts)
        self.assertIn("Câu thứ ba có phần cuối chạm nhẹ.", texts)
        self.assertIn("Câu thứ tư không được phép bị rơi mất.", texts)
        # Strict non-overlapping output after reconciliation & consonant micro-padding
        for a, b in zip(accepted, accepted[1:]):
            self.assertLessEqual(a["end"], b["start"] + 1e-6)
        # Original ASR timestamps preserved alongside reconciled clip boundaries
        seg4 = [s for s in accepted if "thứ tư" in s["text"]][0]
        self.assertAlmostEqual(seg4["original_start"], 14.04, places=3)
        self.assertTrue(seg4.get("boundary_reconciled"))
        # Micro-padding protects start/end of isolated segment #1
        self.assertLess(accepted[0]["start"], 1.0)
        self.assertGreater(accepted[0]["end"], 4.2)
        # Short segment logged with explicit reason
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["rejection_reasons"], ["duration_too_short"])

    def test_1_2_3_sources_mixed_sample_rates_streaming_resume_and_exclude(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "sources"
            tr_dir = root / "transcripts"
            src_dir.mkdir()
            tr_dir.mkdir()

            # 3 sources with DIFFERENT sample rates (16k, 22050, 44100)
            specs = [
                ("src1.wav", 16000, "Đây là đoạn một của nguồn thứ nhất.", "Câu tiếp theo nguồn một."),
                ("src2.wav", 22050, "Đây là đoạn một của nguồn thứ hai.", "Câu tiếp theo nguồn hai."),
                ("src3.wav", 44100, "Đây là đoạn một của nguồn thứ ba.", "Câu tiếp theo nguồn ba."),
            ]
            paths = []
            orig_hashes = {}
            for name, sr, t1, t2 in specs:
                # 14s audio with two clean utterances + silence around chunk boundary at 6s
                seg1 = _synth_voice(3.2, sr=sr, f0=150.0, seed=len(name))
                gap = np.zeros(int(1.6 * sr), dtype=np.float32)
                seg2 = _synth_voice(3.5, sr=sr, f0=175.0, seed=len(name) + 10)
                tail = np.zeros(int(5.7 * sr), dtype=np.float32)
                full = np.concatenate([gap[: int(0.8 * sr)], seg1, gap, seg2, tail])
                p = src_dir / name
                write_wav_pcm(p, full, sr)
                paths.append(p)
                orig_hashes[name] = digest(p)

                (tr_dir / f"{p.stem}.jsonl").write_text(
                    "\n".join(
                        [
                            json.dumps({"start": 0.8, "end": 4.0, "text": t1}, ensure_ascii=False),
                            json.dumps({"start": 5.6, "end": 9.1, "text": t2}, ensure_ascii=False),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )

            # Verify 1-source, 2-source, and 3-source ingest all succeed
            for count in (1, 2, 3):
                out_dir = root / f"ingest_{count}"
                summary = ingest_recordings(
                    paths[:count],
                    data_dir=out_dir,
                    transcripts_path=tr_dir,
                    target_sr=24000,
                    chunk_sec=5.0,
                    overlap_sec=1.5,
                )
                self.assertEqual(summary["queue_count"], count * 2)
                queue = json.loads((out_dir / "queue.json").read_text(encoding="utf-8"))
                self.assertTrue(all(r["review_status"] == "pending" for r in queue))
                self.assertTrue(all(r["sample_rate"] == 24000 for r in queue))
                self.assertEqual({r["source_sample_rate"] for r in queue}, {s[1] for s in specs[:count]})

            # Verify source exclusion after quality evaluation
            out_excl = root / "ingest_excluded"
            excl_summary = ingest_recordings(
                paths,
                data_dir=out_excl,
                transcripts_path=tr_dir,
                exclude_sources=["src3.wav"],
            )
            self.assertEqual(excl_summary["excluded_sources"], ["src3.wav"])
            self.assertEqual(excl_summary["queue_count"], 4)
            rec_manifest = json.loads((out_excl / "recordings.json").read_text(encoding="utf-8"))
            self.assertNotIn("src3.wav", rec_manifest)

            # Verify streaming chunk boundary continuity + resumable ingest checkpointing
            out_resume = root / "ingest_resume"
            calls = []

            def fake_asr(wav_chunk, sr, offset_sec):
                calls.append((round(offset_sec, 2), round(offset_sec + len(wav_chunk) / sr, 2)))
                chunk_end = offset_sec + len(wav_chunk) / float(sr)
                # Emit utterance spanning the chunk boundary at 6.0s whenever window covers [4.8, 7.6]
                out = []
                if offset_sec <= 1.0 and chunk_end >= 3.8:
                    out.append({"start": 0.9, "end": 3.8, "text": "Utterance before boundary."})
                if offset_sec <= 5.2 and chunk_end >= 7.8:
                    out.append({"start": 5.3, "end": 7.7, "text": "Utterance spanning chunk boundary."})
                return out

            # Simulate interruption during source 2 by failing once, then resuming
            fail_once = {"triggered": False}

            def flaky_asr(wav_chunk, sr, offset_sec):
                if len(calls) == 3 and not fail_once["triggered"]:
                    fail_once["triggered"] = True
                    raise RuntimeError("Simulated Colab disconnect")
                return fake_asr(wav_chunk, sr, offset_sec)

            with self.assertRaisesRegex(RuntimeError, "Simulated Colab disconnect"):
                ingest_recordings(
                    paths[:2],
                    data_dir=out_resume,
                    asr_transcribe_chunk=flaky_asr,
                    chunk_sec=6.0,
                    overlap_sec=2.0,
                )

            calls_before_resume = len(calls)
            resumed = ingest_recordings(
                paths[:2],
                data_dir=out_resume,
                asr_transcribe_chunk=flaky_asr,
                chunk_sec=6.0,
                overlap_sec=2.0,
                resume=True,
            )
            self.assertGreaterEqual(resumed["queue_count"], 4)
            # Chunk 0..2 from source 1 were checkpointed and NOT re-transcribed on resume
            self.assertLess(len(calls) - calls_before_resume, calls_before_resume + 3)
            # Original source files remain completely untouched
            for p in paths:
                self.assertEqual(digest(p), orig_hashes[p.name])

    def test_cross_source_duplicate_detection_and_zero_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw_audio"
            raw_dir.mkdir()
            sr = 24000

            # Shared repeated intro across 3 recordings (different gains + slight ASR punctuation diff!)
            intro_base = _synth_voice(3.0, sr=sr, f0=155.0, amp=0.22, seed=99)
            rows = []
            # Intro copies placed in train (block 0), validation (block 8: 4825s), heldout (block 9: 5425s)
            intro_specs = [
                ("intro_1.wav", "3tieng13p.mp3", 30.0, 33.0, "Chào mừng các bạn đến với Trạm Dị Giới!", 1.0),
                ("intro_2.wav", "5tieng27p.mp3", 4825.0, 4828.0, "Chào mừng các bạn đến với Trạm Dị Giới.", 0.82),
                # Even if ASR text differs, identical acoustic audio MUST still be flagged & prevented from leaking!
                ("intro_3.wav", "5tieng34p.mp3", 5425.0, 5428.0, "Chào mọi người tới kênh Trạm Dị Giới", 0.90),
            ]
            for fname, src, st, en, text, scale in intro_specs:
                p = raw_dir / fname
                wav = np.clip(intro_base * scale, -1.0, 1.0).astype(np.float32)
                write_wav_pcm(p, wav, sr)
                r = {
                    "file_name": fname,
                    "audio_path": str(p),
                    "source": src,
                    "start": st,
                    "end": en,
                    "duration": en - st,
                    "text": text,
                    "audio_sha256": digest(p),
                    "acoustic_fingerprint": compute_acoustic_fingerprint(wav, sr),
                    "flags": [],
                    "hard_errors": [],
                }
                rows.append(r)

            # Distinct unique clips in train, val, heldout
            unique_specs = [
                ("u_train.wav", "3tieng13p.mp3", 100.0, 103.5, "Subaru bước vào thành phố lớn.", 201, 140.0),
                ("u_val.wav", "5tieng27p.mp3", 4900.0, 4903.5, "Abel nhìn thẳng về phía trước.", 202, 210.0),
                ("u_held.wav", "5tieng34p.mp3", 5500.0, 5503.5, "Priscilla mỉm cười đầy tự tin.", 203, 185.0),
            ]
            for fname, src, st, en, text, seed, f0 in unique_specs:
                p = raw_dir / fname
                wav = _synth_voice(en - st, sr=sr, f0=f0, bright=0.1 * (seed - 200), seed=seed)
                write_wav_pcm(p, wav, sr)
                r = {
                    "file_name": fname,
                    "audio_path": str(p),
                    "source": src,
                    "start": st,
                    "end": en,
                    "duration": en - st,
                    "text": text,
                    "audio_sha256": digest(p),
                    "acoustic_fingerprint": compute_acoustic_fingerprint(wav, sr),
                    "flags": [],
                    "hard_errors": [],
                }
                rows.append(r)

            dup_rep = detect_cross_source_duplicates(rows)
            self.assertEqual(dup_rep["cross_source_group_count"], 1)
            intro_gids = {r["duplicate_group_id"] for r in rows[:3]}
            self.assertEqual(len(intro_gids), 1)
            self.assertIsNotNone(next(iter(intro_gids)))
            for r in rows[:3]:
                self.assertIn("cross_source_duplicate", r["flags"])

            # If all 3 intros are approved, prepare.select_rows MUST exclude them (zero cross-split leakage!)
            decisions = {r["file_name"]: _approve_decision(r) for r in rows}
            selected, _ = select_rows(rows, decisions, data_dir=root)
            selected_names = {r["file_name"] for r in selected}
            self.assertEqual(selected_names, {"u_train.wav", "u_val.wav", "u_held.wav"})

            # If reviewer resolves duplicates by approving ONLY intro_1 (train) and rejecting intro_2 & intro_3:
            decisions_resolved = dict(decisions)
            decisions_resolved["intro_2.wav"] = {"decision": "reject", "reviewer": "tester", "note": "duplicate intro"}
            decisions_resolved["intro_3.wav"] = {"decision": "reject", "reviewer": "tester", "note": "duplicate intro"}
            selected2, _ = select_rows(rows, decisions_resolved, data_dir=root)
            self.assertIn("intro_1.wav", {r["file_name"] for r in selected2})
            self.assertNotIn("intro_2.wav", {r["file_name"] for r in selected2})
            self.assertNotIn("intro_3.wav", {r["file_name"] for r in selected2})


class TestSpeakerVerification(unittest.TestCase):
    def _unit(self, vec):
        arr = np.asarray(vec, dtype=np.float32)
        return (arr / np.linalg.norm(arr)).tolist()

    def test_multi_anchor_train_only_clustering_mic_shift_and_pitch_tolerance(self):
        rng = np.random.default_rng(123)
        narrator_mic1 = np.zeros(192, dtype=np.float32)
        narrator_mic1[0] = 1.0
        narrator_mic2 = np.zeros(192, dtype=np.float32)
        narrator_mic2[0] = 0.82
        narrator_mic2[1] = 0.57
        other_speaker = np.zeros(192, dtype=np.float32)
        other_speaker[10] = 1.0

        rows = [
            {"file_name": "a1.wav", "source": "s1.mp3", "start": 100, "end": 104, "text": "Neo một.", "audio_sha256": "1", "split": "train", "quality": {"offset_st": 0.0}},
            {"file_name": "a2.wav", "source": "s2.mp3", "start": 110, "end": 114, "text": "Neo hai.", "audio_sha256": "2", "split": "train", "quality": {"offset_st": 0.5}},
            {"file_name": "val_clip.wav", "source": "s1.mp3", "start": 4900, "end": 4904, "text": "Val.", "audio_sha256": "3", "split": "validation", "quality": {"offset_st": 0.0}},
            {"file_name": "held_clip.wav", "source": "s1.mp3", "start": 5500, "end": 5504, "text": "Held.", "audio_sha256": "4", "split": "heldout", "quality": {"offset_st": 0.0}},
            # Same narrator speaking excitedly at much higher pitch (+5.5 st)
            {"file_name": "high_pitch.wav", "source": "s1.mp3", "start": 200, "end": 204, "text": "Tuyệt quá!", "audio_sha256": "5", "split": "train", "quality": {"offset_st": 5.5, "rise_st": 6.0}},
            # Same narrator on a distinct mic (s3.mp3) with slight spectral shift
            {"file_name": "diff_mic.wav", "source": "s3.mp3", "start": 220, "end": 224, "text": "Mic khác.", "audio_sha256": "6", "split": "train", "quality": {"offset_st": -1.0}},
            # Distinct second speaker in s1.mp3
            {"file_name": "guest_1.wav", "source": "s1.mp3", "start": 300, "end": 304, "text": "Khách mời một.", "audio_sha256": "7", "split": "train", "quality": {"offset_st": 0.0}},
            {"file_name": "guest_2.wav", "source": "s1.mp3", "start": 310, "end": 314, "text": "Khách mời hai.", "audio_sha256": "8", "split": "train", "quality": {"offset_st": 0.0}},
        ]
        embeddings = {
            "a1.wav": self._unit(narrator_mic1),
            "a2.wav": self._unit(narrator_mic2),
            "val_clip.wav": self._unit(narrator_mic1 + 0.02 * rng.standard_normal(192)),
            "held_clip.wav": self._unit(narrator_mic1 + 0.02 * rng.standard_normal(192)),
            "high_pitch.wav": self._unit(0.92 * narrator_mic1 + 0.15 * narrator_mic2),
            "diff_mic.wav": self._unit(0.68 * narrator_mic1 + 0.73 * np.eye(192, dtype=np.float32)[2]),
            "guest_1.wav": self._unit(other_speaker),
            "guest_2.wav": self._unit(other_speaker + 0.05 * np.eye(192, dtype=np.float32)[11]),
        }
        decisions = {r["file_name"]: _approve_decision(r) for r in rows}

        # MUST reject validation or heldout clip as speaker anchor!
        with self.assertRaisesRegex(ValueError, "TRAIN split only"):
            build_train_speaker_reference(rows, embeddings, decisions, anchor_clip_ids=["a1.wav", "val_clip.wav"])
        with self.assertRaisesRegex(ValueError, "TRAIN split only"):
            build_train_speaker_reference(rows, embeddings, decisions, anchor_clip_ids=["held_clip.wav"])

        # MUST reject unapproved train clip as speaker anchor!
        unapproved = {k: v for k, v in decisions.items() if k != "a2.wav"}
        with self.assertRaisesRegex(ValueError, "not human-approved"):
            build_train_speaker_reference(rows, embeddings, unapproved, anchor_clip_ids=["a1.wav", "a2.wav"])

        # Multi-anchor TRAIN-only reference succeeds
        ref = build_train_speaker_reference(rows, embeddings, decisions, anchor_clip_ids=["a1.wav", "a2.wav"])
        self.assertEqual(ref["source_split"], "train")
        self.assertEqual(ref["anchor_count"], 2)
        self.assertEqual(ref["anchor_clip_ids"], ["a1.wav", "a2.wav"])

        mic_comp = {
            "pairwise": {
                "s1.mp3__vs__s3.mp3": {
                    "sources": ["s1.mp3", "s3.mp3"],
                    "distinct_mic_profile_suspected": True,
                }
            }
        }
        report = verify_speakers(rows, embeddings, reference=ref, mic_comparison=mic_comp)

        # High-pitch narrator clip is tolerated & NEVER rejected solely for pitch difference
        hp = report["per_clip"]["high_pitch.wav"]
        self.assertEqual(hp["status"], "consistent_with_train_anchor")
        self.assertFalse(hp["auto_rejected"])
        self.assertNotIn("speaker_other_suspected", hp["flags"])

        # Distinct mic clip benefits from mic_shift_tolerance + flagged for mic review rather than hard reject
        dm = report["per_clip"]["diff_mic.wav"]
        self.assertTrue(dm["distinct_mic_profile_applied"])
        self.assertIn("speaker_mic_shift_review", dm["flags"])
        self.assertNotIn("speaker_other_suspected", dm["flags"])

        # Guest speaker in s1.mp3 detected as distinct cluster & flagged for review
        self.assertTrue(report["source_clusters"]["s1.mp3"]["distinct_speakers_suspected"])
        self.assertGreaterEqual(report["source_clusters"]["s1.mp3"]["cluster_count"], 2)
        g1 = report["per_clip"]["guest_1.wav"]
        self.assertIn("speaker_uncertain", g1["flags"])
        self.assertIn("speaker_other_suspected", g1["flags"])

        # Conditioning load_anchor verifies TRAIN-only + fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            anchor_path = tdir / "speaker_anchor.json"
            write_json(anchor_path, ref)
            rel = {
                "conditioning": "fixed_train_speaker_anchor",
                "speaker_anchor_fingerprint": ref["speaker_anchor_sha256"],
                "files": {"speaker_anchor.json": digest(anchor_path)},
            }
            vec = load_anchor(rel, data_dir=tdir)
            self.assertEqual(vec.shape, (192,))
            # Tamper source_split -> hard error
            bad_ref = {**ref, "source_split": "heldout"}
            write_json(anchor_path, bad_ref)
            rel["files"]["speaker_anchor.json"] = digest(anchor_path)
            with self.assertRaisesRegex(ValueError, "training data only"):
                load_anchor(rel, data_dir=tdir)

    def test_discovers_local_speaker_encoder_onnx(self):
        # Local repo has merged speaker_encoder.onnx under 4promax/runs/*/merged/
        found = discover_speaker_encoder_onnx()
        if found is not None:
            self.assertTrue(found.is_file())
            self.assertEqual(found.name, "speaker_encoder.onnx")

    def test_edited_transcript_approved_train_anchor_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw_audio"
            raw_dir.mkdir()
            wav_path = raw_dir / "edited_train.wav"
            write_wav_pcm(wav_path, _synth_voice(3.0, sr=24000, seed=5), 24000)

            queue = [
                {
                    "file_name": "edited_train.wav",
                    "audio_path": str(wav_path),
                    "source": "3tieng13p.mp3",
                    "start": 100.0,
                    "end": 103.0,
                    "duration": 3.0,
                    "text": "ASR sai: Alo Abel.",
                    "audio_sha256": digest(wav_path),
                    "flags": [],
                    "hard_errors": [],
                }
            ]
            # Reviewer explicitly corrects the transcript (corrected_text != original text)
            decisions = {
                "edited_train.wav": {
                    **_approve_decision(queue[0]),
                    "corrected_text": "Câu đã sửa chính xác: Al và Abel.",
                }
            }
            selected, pending = select_rows(queue, decisions, data_dir=root)
            self.assertEqual(len(selected), 1)
            self.assertEqual(len(pending), 0)
            self.assertEqual(selected[0]["text"], "Câu đã sửa chính xác: Al và Abel.")

            emb = {"edited_train.wav": self._unit(np.eye(192, dtype=np.float32)[0])}
            # Both prepare helper and direct build_train_speaker_reference work with edited transcript
            ref1 = build_train_anchor_for_selected(
                queue, selected, emb, decisions, anchor_clip_ids=["edited_train.wav"]
            )
            ref2 = build_train_speaker_reference(
                selected, emb, decisions, anchor_clip_ids=["edited_train.wav"]
            )
            self.assertEqual(ref1["source_split"], "train")
            self.assertEqual(ref1["anchor_clip_ids"], ["edited_train.wav"])
            self.assertEqual(ref1["speaker_anchor_sha256"], ref2["speaker_anchor_sha256"])

            # Tampering selected text away from corrected_text MUST still fail approval validation
            tampered = [{**selected[0], "text": "Text bị sửa lậu sau duyệt."}]
            with self.assertRaisesRegex(ValueError, "not human-approved"):
                build_train_speaker_reference(
                    tampered, emb, decisions, anchor_clip_ids=["edited_train.wav"]
                )

    def test_speaker_verify_cli_probe_plus_queue_and_block_split_derivation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Raw queue.json rows BEFORE prepare.py (no 'split' field present)
            queue = [
                {"file_name": "train_ok.wav", "source": "s1.mp3", "start": 100.0, "end": 104.0, "text": "Câu train.", "audio_sha256": "a1", "hard_errors": []},
                {"file_name": "val_blk.wav", "source": "s1.mp3", "start": 4900.0, "end": 4904.0, "text": "Câu val.", "audio_sha256": "a2", "hard_errors": []},
                {"file_name": "held_blk.wav", "source": "s1.mp3", "start": 5500.0, "end": 5504.0, "text": "Câu held.", "audio_sha256": "a3", "hard_errors": []},
                {"file_name": "guard_blk.wav", "source": "s1.mp3", "start": 595.0, "end": 599.0, "text": "Câu guard.", "audio_sha256": "a4", "hard_errors": []},
            ]
            self.assertEqual(assign_source_block_split(queue[0]), "train")
            self.assertEqual(assign_source_block_split(queue[1]), "validation")
            self.assertEqual(assign_source_block_split(queue[2]), "heldout")
            self.assertEqual(assign_source_block_split(queue[3]), "boundary_guard_excluded")

            emb = {r["file_name"]: self._unit(np.eye(192, dtype=np.float32)[0]) for r in queue}
            decisions = {r["file_name"]: _approve_decision(r) for r in queue}
            q_path = root / "queue.json"
            e_path = root / "emb.json"
            d_path = root / "decisions.json"
            out_path = root / "speaker_out.json"
            write_json(q_path, queue)
            write_json(e_path, emb)
            write_json(d_path, decisions)

            # Passing BOTH --probe AND --queue MUST run verification and write --output!
            speaker_verify_main(
                [
                    "--probe",
                    "--queue",
                    str(q_path),
                    "--embeddings",
                    str(e_path),
                    "--decisions",
                    str(d_path),
                    "--anchor-clips",
                    "train_ok.wav",
                    "--output",
                    str(out_path),
                ]
            )
            self.assertTrue(out_path.is_file())
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIn("encoder_probe", report)
            self.assertEqual(report["reference_summary"]["source_split"], "train")
            self.assertEqual(report["reference_summary"]["anchor_clip_ids"], ["train_ok.wav"])
            self.assertEqual(report["counts"]["matched"], 4)

            # Passing validation / heldout / guard clip as --anchor-clips from raw queue.json MUST fail!
            for forbidden in ("val_blk.wav", "held_blk.wav", "guard_blk.wav"):
                with self.assertRaisesRegex(ValueError, "TRAIN split only"):
                    speaker_verify_main(
                        [
                            "--queue",
                            str(q_path),
                            "--embeddings",
                            str(e_path),
                            "--decisions",
                            str(d_path),
                            "--anchor-clips",
                            forbidden,
                        ]
                    )


class TestGpuAwareAsrAndJsonl(unittest.TestCase):
    def test_auto_t4_cuda_vs_cpu_fallback_vs_explicit_cuda_hard_error(self):
        t4_env = {
            "faster_whisper_installed": True,
            "ctranslate2_installed": True,
            "ctranslate2_cuda_device_count": 1,
            "ctranslate2_cuda_compute_types": ["float16", "int8", "int8_float16", "float32"],
            "ctranslate2_cpu_compute_types": ["int8", "float32"],
            "torch_cuda_available": True,
            "gpu_name": "Tesla T4",
            "compute_capability": [7, 5],
            "cudnn_available": True,
            "cudnn_detail": "mocked cuDNN 9",
        }
        plan_t4 = resolve_asr_runtime("auto", "auto", env=t4_env)
        self.assertEqual(plan_t4.resolved_device, "cuda")
        self.assertIn(plan_t4.resolved_compute_type, ("float16", "int8_float16"))
        self.assertFalse(plan_t4.fallback_to_cpu)

        plan_t4_i8f16 = resolve_asr_runtime("cuda", "int8_float16", env=t4_env)
        self.assertEqual(plan_t4_i8f16.resolved_device, "cuda")
        self.assertEqual(plan_t4_i8f16.resolved_compute_type, "int8_float16")

        # No CUDA / missing cuDNN -> auto falls back clearly to CPU int8
        no_cuda_env = {
            **t4_env,
            "ctranslate2_cuda_device_count": 0,
            "ctranslate2_cuda_compute_types": [],
            "torch_cuda_available": False,
            "cudnn_available": False,
            "cudnn_detail": "cuDNN missing",
        }
        plan_auto_fb = resolve_asr_runtime("auto", "auto", env=no_cuda_env)
        self.assertEqual(plan_auto_fb.resolved_device, "cpu")
        self.assertEqual(plan_auto_fb.resolved_compute_type, "int8")
        self.assertTrue(plan_auto_fb.fallback_to_cpu)
        self.assertTrue(plan_auto_fb.fallback_reason)

        # Explicit cuda -> MUST fail loudly, NO silent CPU fallback!
        with self.assertRaisesRegex(RuntimeError, "no silent CPU fallback"):
            resolve_asr_runtime("cuda", "auto", env=no_cuda_env)

        # Missing cuDNN with CUDA GPU -> explicit cuda MUST still fail loudly!
        no_cudnn_env = {**t4_env, "cudnn_available": False, "cudnn_detail": "libcudnn not found"}
        with self.assertRaisesRegex(RuntimeError, "cuDNN"):
            resolve_asr_runtime("cuda", "float16", env=no_cudnn_env)

        # Missing local model directory -> NEVER auto-downloads!
        with self.assertRaises(FileNotFoundError):
            resolve_asr_runtime("cpu", "int8", model_dir=Path("F:/nonexistent_asr_model_dir_xyz"), env=no_cuda_env)

    def test_local_only_wrapper_and_memory_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "whisper_local"
            mdir.mkdir()
            captured = {}

            class DummyModel:
                def __init__(self, path, **kwargs):
                    captured["path"] = path
                    captured["kwargs"] = kwargs
                    self.unloaded = False

                def unload_model(self):
                    self.unloaded = True

                def transcribe(self, audio, **kwargs):
                    seg = type("Seg", (), {"start": 0.5, "end": 2.5, "text": "Xin chào.", "words": [], "avg_logprob": -0.2, "no_speech_prob": 0.01})()
                    return [seg], {}

            cpu_env = {
                "faster_whisper_installed": True,
                "ctranslate2_installed": True,
                "ctranslate2_cuda_device_count": 0,
                "ctranslate2_cuda_compute_types": [],
                "ctranslate2_cpu_compute_types": ["int8"],
                "torch_cuda_available": False,
                "cudnn_available": False,
            }
            asr = LocalFasterWhisperASR(mdir, device="auto", compute_type="auto", model_factory=DummyModel, env=cpu_env)
            self.assertTrue(captured["kwargs"]["local_files_only"])
            self.assertEqual(captured["kwargs"]["device"], "cpu")
            self.assertEqual(captured["kwargs"]["compute_type"], "int8")
            segs = asr.transcribe_chunk(np.zeros(16000 * 3, dtype=np.float32), 16000, offset_sec=10.0)
            self.assertEqual(len(segs), 1)
            self.assertAlmostEqual(segs[0]["start"], 10.5)
            self.assertAlmostEqual(segs[0]["end"], 12.5)
            raw_model = asr.model
            rel = asr.release()
            self.assertTrue(rel["released"])
            self.assertTrue(raw_model.unloaded)
            self.assertIsNone(asr.model)

    def test_external_jsonl_transcript_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "3tieng13p.mp3"
            src.write_bytes(b"")
            jsonl = tdir / "3tieng13p.jsonl"
            jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"start": 1.0, "end": 4.2, "text": "Câu hợp lệ."}, ensure_ascii=False),
                        json.dumps({"start": 5.0, "end": 6.0, "text": "   "}),  # empty -> rejected
                        "{bad json",  # malformed -> rejected
                        json.dumps({"start": 7.0, "text": "Thiếu end"}),  # missing end -> rejected
                    ]
                ),
                encoding="utf-8",
            )
            valid, rejected = load_external_transcripts(tdir, src)
            self.assertEqual(len(valid), 1)
            self.assertEqual(valid[0]["text"], "Câu hợp lệ.")
            self.assertEqual(len(rejected), 3)


class TestApprovalGateRecutAndManifestFingerprints(unittest.TestCase):
    def test_approve_reject_recut_and_block_unapproved_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_path = root / "narrator_1.wav"
            sr = 24000
            full = np.concatenate(
                [
                    np.zeros(sr * 25, dtype=np.float32),
                    _synth_voice(5.0, sr=sr, f0=160.0, seed=1),
                    np.zeros(sr * 5, dtype=np.float32),
                    _synth_voice(4.0, sr=sr, f0=170.0, seed=2),
                    np.zeros(sr * 5, dtype=np.float32),
                ]
            )
            write_wav_pcm(src_path, full, sr)
            tr_file = root / "narrator_1.jsonl"
            tr_file.write_text(
                "\n".join(
                    [
                        json.dumps({"start": 25.0, "end": 30.0, "text": "Câu đầu tiên để duyệt."}, ensure_ascii=False),
                        json.dumps({"start": 35.0, "end": 39.0, "text": "Câu thứ hai cần cắt lại."}, ensure_ascii=False),
                    ]
                ),
                encoding="utf-8",
            )

            data_dir = root / "v_test"
            ingest_recordings([src_path], data_dir=data_dir, transcripts_path=tr_file, target_sr=sr)
            queue = json.loads((data_dir / "queue.json").read_text(encoding="utf-8"))
            self.assertEqual(len(queue), 2)

            # 1) Unapproved data MUST be blocked from preparation AND training!
            selected, pending, status = verify_approval_gate(queue, {}, data_dir=data_dir, min_train=1, min_validation=0, min_heldout=0)
            self.assertEqual(len(selected), 0)
            self.assertEqual(len(pending), 2)
            self.assertFalse(status["ready"])

            from train import verified_release

            with patch("train.DATA", data_dir):
                with self.assertRaisesRegex(ValueError, "No reviewed dataset release"):
                    verified_release()

            # 2) Recut clip #2 -> old clip marked superseded, new clip stays pending (NEVER self-approved!)
            old_clip_name = queue[1]["file_name"]
            new_clip_name = recut(
                source="narrator_1.wav",
                start=35.1,
                end=38.8,
                text="Câu thứ hai đã cắt lại tự nhiên.",
                replaces=old_clip_name,
                note="Trimmed noisy breath at edge",
                data_dir=data_dir,
            )
            queue_after = json.loads((data_dir / "queue.json").read_text(encoding="utf-8"))
            decisions_after = json.loads((data_dir / "decisions.json").read_text(encoding="utf-8"))
            self.assertEqual(decisions_after[old_clip_name]["decision"], "superseded")
            self.assertEqual(decisions_after[old_clip_name]["replacement"], new_clip_name)
            new_row = next(r for r in queue_after if r["file_name"] == new_clip_name)
            self.assertEqual(new_row["review_status"], "pending")
            self.assertIn("recut_requires_new_listening_review", new_row["flags"])
            # Original clip audio file still exists untouched
            self.assertTrue(Path(queue[1]["audio_path"]).is_file())

            # 3) Approve clip #1 and the new recut clip, reject nothing else -> only approved clips enter selected!
            decisions_after[queue_after[0]["file_name"]] = _approve_decision(queue_after[0])
            decisions_after[new_clip_name] = _approve_decision(new_row)
            selected2, pending2 = select_rows(queue_after, decisions_after, data_dir=data_dir)
            self.assertEqual({r["file_name"] for r in selected2}, {queue_after[0]["file_name"], new_clip_name})
            self.assertNotIn(old_clip_name, {r["file_name"] for r in selected2})

            # 4) Manifest stores dataset_fingerprint & pronunciation_dict_fingerprint; dict change updates both
            #    and train.verified_release() accepts matching dict & blocks changed dict!
            write_json(data_dir / "decisions.json", decisions_after)
            train_pq = data_dir / "train.parquet"
            train_pq.write_bytes(b"synthetic_parquet_bytes")
            dict_path = root / "pron_dict.json"
            dict_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "version": "1.0",
                        "entries": [
                            {
                                "term": "Roswaal",
                                "category": "foreign_name",
                                "candidates": ["Rô wa"],
                                "approved": True,
                                "approved_spoken": "Rô wa",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rel1 = build_release_metadata(
                data_dir=data_dir,
                output_rows=selected2,
                counts={"train": len(selected2), "validation": 0, "heldout": 0},
                decision_path=data_dir / "decisions.json",
                encoding_identity={"base_revision": BASE_REVISION},
                files_digests={"train.parquet": digest(train_pq)},
                pronunciation_dict_path=dict_path,
            )
            self.assertTrue(rel1["dataset_fingerprint"])
            self.assertTrue(rel1["pronunciation_dict_fingerprint"])
            self.assertEqual(rel1["pronunciation_dict_version"], "1.0")
            self.assertEqual(rel1["dataset_fingerprint"], compute_dataset_fingerprint(rel1))
            write_json(data_dir / "release.json", rel1)
            with patch("train.DATA", data_dir):
                verified = verified_release(pronunciation_dict_path=dict_path)
                self.assertEqual(verified["dataset_fingerprint"], rel1["dataset_fingerprint"])

            dict_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "version": "1.1",
                        "entries": [
                            {
                                "term": "Roswaal",
                                "category": "foreign_name",
                                "candidates": ["Rô-oa"],
                                "approved": True,
                                "approved_spoken": "Rô-oa",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with patch("train.DATA", data_dir):
                with self.assertRaisesRegex(ValueError, "Pronunciation dictionary changed"):
                    verified_release(pronunciation_dict_path=dict_path)

            rel2 = build_release_metadata(
                data_dir=data_dir,
                output_rows=selected2,
                counts={"train": len(selected2), "validation": 0, "heldout": 0},
                decision_path=data_dir / "decisions.json",
                encoding_identity={"base_revision": BASE_REVISION},
                files_digests={"train.parquet": digest(train_pq)},
                pronunciation_dict_path=dict_path,
            )
            self.assertNotEqual(rel1["pronunciation_dict_fingerprint"], rel2["pronunciation_dict_fingerprint"])
            self.assertNotEqual(rel1["dataset_fingerprint"], rel2["dataset_fingerprint"])


if __name__ == "__main__":
    unittest.main()
