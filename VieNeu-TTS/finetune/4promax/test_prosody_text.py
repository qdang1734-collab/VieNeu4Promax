"""Regression tests for Sections 9, 10, and 11:
- Pitch, resonance, prosody analysis, factor separation, suggested tags & train-only weights
- 4-stage pronunciation pipeline, external versioned dictionary, SHA-256 fingerprint,
  longest-match-first word boundaries, multi-candidate comparison (Al != AI / ây ai / An)
- Meaning-based chunk splitting, silence-aware ending-preserving join_chunks,
  and V4 legacy mode A/B compatibility.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pitch import (
    PROSODY_FACTOR_TAXONOMY,
    PROSODY_TAG_VOCABULARY,
    _numpy_yin_f0,
    analyze_pitch,
    classify_prosody_tags,
    compute_training_sample_weights,
    describe_recordings,
    mark_pitch_drift,
    pitch_summary,
    prosody_distribution_report,
)
from text_pipeline import (
    DEFAULT_PRONUNCIATION_DICT,
    apply_pronunciation_rules,
    compare_pronunciation_candidates,
    load_pronunciation_dict,
    load_rules,
    prepare_text_stages,
    pronunciation_dict_fingerprint,
    pronunciation_dict_info,
    spoken_form,
    validate_pronunciation_dict,
)
from inference import (
    join_chunks,
    resolve_pause_config,
    split_text,
)


def _tone(freq_hz: float, dur_s: float, sr: int = 16000, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr)), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _chirp(f0: float, f1: float, dur_s: float, sr: int = 16000, amp: float = 0.2) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Exponential frequency sweep (constant semitones/second)
    ratio = f1 / f0
    if abs(ratio - 1.0) < 1e-6:
        phase = 2.0 * np.pi * f0 * t
    else:
        phase = 2.0 * np.pi * f0 * dur_s * (np.power(ratio, t / dur_s) - 1.0) / np.log(ratio)
    return (amp * np.sin(phase)).astype(np.float32)


class Section9PitchProsodyTests(unittest.TestCase):
    def test_natural_rising_and_falling_pitch_contours_never_modify_audio(self):
        sr = 16000
        rising = _chirp(120.0, 220.0, 1.4, sr=sr, amp=0.2)
        rising_orig = rising.copy()
        res_rise = analyze_pitch(rising, sr, text="Thật sao? Bạn vừa nói gì cơ?", reference_hz=155.0)
        self.assertTrue(np.array_equal(rising, rising_orig))
        self.assertFalse(res_rise["audio_pitch_modified"])
        self.assertFalse(res_rise["pitch_normalization_applied"])
        self.assertTrue(res_rise["estimated_only"])
        self.assertTrue(res_rise["tags_require_review"])
        self.assertEqual(res_rise["tag_status"], "suggested_requires_human_review")
        self.assertGreater(res_rise["pitch_slope_st_per_s"], 2.0)
        self.assertGreater(res_rise["pitch_range_st"], 4.0)
        self.assertIn("rise", res_rise["suggested_tags"])
        self.assertIn("question", res_rise["suggested_tags"])
        self.assertIsNotNone(res_rise["p10_hz"])
        self.assertIsNotNone(res_rise["p90_hz"])
        self.assertGreater(res_rise["p90_hz"], res_rise["p10_hz"])
        self.assertTrue(res_rise["pitch_contour"]["times_s"])

        falling = _chirp(220.0, 120.0, 1.4, sr=sr, amp=0.2)
        res_fall = analyze_pitch(falling, sr, text="Cuối cùng chuyện cũng kết thúc rồi.", reference_hz=155.0)
        self.assertLess(res_fall["pitch_slope_st_per_s"], -2.0)
        self.assertIn("fall", res_fall["suggested_tags"])
        self.assertIn("narration", res_fall["suggested_tags"])

    def test_sudden_volume_change_separated_from_pitch_jump(self):
        sr = 16000
        wav = np.concatenate(
            [
                _tone(160.0, 0.6, sr=sr, amp=0.04),
                _tone(160.0, 0.6, sr=sr, amp=0.32),
                _tone(160.0, 0.6, sr=sr, amp=0.04),
            ]
        )
        res = analyze_pitch(wav, sr, reference_hz=160.0)
        self.assertTrue(res["sudden_volume_change"])
        self.assertGreater(res["energy_range_db"], 12.0)
        self.assertGreater(res["energy_jump_db"], 10.0)
        self.assertLess(res["max_pitch_jump_st"], 2.0)
        self.assertTrue(res["factor_analysis"]["volume_changes"]["independent_of_f0_shift"])
        self.assertTrue(res["energy_contour"]["rms_db"])

    def test_pitch_uncertain_speaker_uncertain_and_all_8_factors(self):
        sr = 16000
        # Silence -> pitch_uncertain
        sil = analyze_pitch(np.zeros(sr, dtype=np.float32), sr)
        self.assertIsNone(sil["median_hz"])
        self.assertIn("pitch_uncertain", sil["suggested_tags"])
        self.assertTrue(sil["tags_require_review"])

        # Pure white noise -> pitch_uncertain
        rng = np.random.default_rng(12345)
        noise = (0.12 * rng.standard_normal(sr)).astype(np.float32)
        res_noise = analyze_pitch(noise, sr)
        self.assertIn("pitch_uncertain", res_noise["suggested_tags"])

        # Speaker uncertainty via similarity < threshold
        tone = _tone(160.0, 1.0, sr=sr)
        res_spk = analyze_pitch(
            tone,
            sr,
            reference_hz=160.0,
            speaker_similarity=0.61,
            speaker_threshold=0.75,
        )
        self.assertIn("speaker_uncertain", res_spk["suggested_tags"])
        self.assertTrue(res_spk["tags_require_review"])

        expected_factors = {
            "natural_speaker_pitch",
            "emphasis_variation",
            "vietnamese_sentence_intonation",
            "lexical_tone",
            "mic_spectral_level_differences",
            "volume_changes",
            "f0_measurement_uncertainty",
            "model_pitch_drift",
        }
        self.assertEqual(set(PROSODY_FACTOR_TAXONOMY.keys()), expected_factors)
        self.assertEqual(set(res_spk["factor_analysis"].keys()), expected_factors)

    def test_pauses_speaking_rate_and_canonical_tag_vocabulary(self):
        sr = 16000
        # Two voiced bursts separated by a 0.26s internal pause
        wav = np.concatenate(
            [
                np.zeros(int(0.10 * sr), dtype=np.float32),
                _tone(150.0, 0.50, sr=sr, amp=0.22),
                np.zeros(int(0.26 * sr), dtype=np.float32),
                _tone(155.0, 0.50, sr=sr, amp=0.22),
                np.zeros(int(0.10 * sr), dtype=np.float32),
            ]
        )
        text = '"Subaru ơi!" Emilia gọi to khi đọc Light Novel.'
        res = analyze_pitch(wav, sr, text=text, reference_hz=152.0)
        self.assertEqual(res["pause_count"], 1)
        self.assertGreaterEqual(res["max_pause_s"], 0.20)
        self.assertGreater(res["speaking_rate_wps"], 5.0)
        self.assertIn("fast", res["suggested_tags"])
        self.assertIn("dialogue", res["suggested_tags"])
        self.assertIn("exclamation", res["suggested_tags"])
        self.assertIn("english", res["suggested_tags"])
        self.assertIn("foreign_name", res["suggested_tags"])

        # Slow + emphasis + low/high checks via classify_prosody_tags
        slow_tags = classify_prosody_tags(
            {
                "median_hz": 115.0,
                "voiced_fraction": 0.7,
                "f0_uncertainty_score": 0.1,
                "pitch_range_st": 7.5,
                "max_pitch_jump_st": 5.0,
                "rise_st": 5.0,
                "fall_st": -1.0,
                "energy_range_db": 12.0,
                "energy_jump_db": 9.0,
                "speaking_rate_wps": 1.6,
            },
            text="Anh ấy nói chậm lại rất rõ ràng!",
            reference_hz=150.0,
        )
        self.assertIn("low", slow_tags["suggested_tags"])
        self.assertIn("slow", slow_tags["suggested_tags"])
        self.assertIn("emphasis", slow_tags["suggested_tags"])
        self.assertTrue(slow_tags["tags_require_review"])
        for tag in slow_tags["suggested_tags"]:
            self.assertIn(tag, PROSODY_TAG_VOCABULARY)

    def test_distribution_report_per_source_and_split(self):
        rows = [
            {
                "file_name": "a1.wav",
                "source": "mic_a.mp3",
                "split": "train",
                "duration": 3.0,
                "text": "Subaru đọc Light Novel rất chăm chú.",
                "flags": [],
                "quality": {"median_hz": 120.0, "pitch_range_st": 4.0, "speaking_rate_wps": 3.2, "total_pause_s": 0.2, "energy_range_db": 7.0, "voiced_fraction": 0.8},
            },
            {
                "file_name": "a2.wav",
                "source": "mic_a.mp3",
                "split": "train",
                "duration": 2.5,
                "text": "Ủa? Thật sao?!",
                "flags": [],
                "quality": {"median_hz": 155.0, "pitch_range_st": 8.0, "rise_st": 5.0, "speaking_rate_wps": 3.5, "total_pause_s": 0.1, "energy_range_db": 11.0, "voiced_fraction": 0.75},
            },
            {
                "file_name": "a3.wav",
                "source": "mic_a.mp3",
                "split": "validation",
                "duration": 2.0,
                "text": "Trời tối dần.",
                "flags": [],
                "quality": {"median_hz": 98.0, "pitch_range_st": 3.0, "fall_st": -4.0, "speaking_rate_wps": 2.0, "total_pause_s": 0.3, "energy_range_db": 6.0, "voiced_fraction": 0.7},
            },
            {
                "file_name": "b1.wav",
                "source": "mic_b.mp3",
                "split": "heldout",
                "duration": 4.0,
                "text": "Emilia nhìn ra cửa sổ.",
                "flags": [],
                "quality": {"median_hz": 195.0, "pitch_range_st": 3.5, "speaking_rate_wps": 3.0, "total_pause_s": 0.25, "energy_range_db": 6.5, "voiced_fraction": 0.8},
            },
        ]
        per_src = describe_recordings(rows)
        self.assertEqual(per_src["mic_a.mp3"]["clip_count"], 3)
        self.assertEqual(per_src["mic_b.mp3"]["clip_count"], 1)
        self.assertTrue(all(r["tags_require_review"] for r in rows))
        self.assertFalse(per_src["mic_a.mp3"]["audio_pitch_modified"])

        dist = prosody_distribution_report(rows)
        self.assertEqual(dist["total_clips"], 4)
        self.assertEqual(dist["by_source"]["mic_a.mp3"]["clip_count"], 3)
        self.assertEqual(dist["by_source"]["mic_b.mp3"]["clip_count"], 1)
        self.assertEqual(dist["by_split"]["train"]["clip_count"], 2)
        self.assertEqual(dist["by_split"]["validation"]["clip_count"], 1)
        self.assertEqual(dist["by_split"]["heldout"]["clip_count"], 1)
        self.assertEqual(dist["by_source_and_split"]["mic_a.mp3"]["train"]["clip_count"], 2)
        self.assertIn("p50", dist["by_source"]["mic_a.mp3"]["quantiles"]["median_hz"])
        self.assertTrue(dist["tags_require_review"])

    def test_bounded_train_only_sample_weights(self):
        train_rows = [
            {"file_name": f"n{i}.wav", "split": "train", "prosody_tags": ["normal", "narration"]}
            for i in range(8)
        ] + [
            {"file_name": "rare_ex.wav", "split": "train", "prosody_tags": ["exclamation", "emphasis", "high"]},
            {"file_name": "uncertain.wav", "split": "train", "prosody_tags": ["pitch_uncertain", "exclamation"]},
        ]
        result = compute_training_sample_weights(train_rows, max_repeat=2.5, min_weight=1.0, split="train")
        weights = result["weights"]
        self.assertEqual(len(weights), len(train_rows))
        self.assertTrue(all(1.0 <= w <= 2.5 for w in weights))
        # Rare expressive row is boosted above baseline normal rows
        self.assertGreater(weights[8], weights[0])
        # Uncertain row is NEVER boosted
        self.assertEqual(weights[9], 1.0)
        self.assertLessEqual(result["effective_max_ratio"], 2.5)
        self.assertTrue(result["train_only_enforced"])

        # Strictly refuses validation or heldout splits
        with self.assertRaises(ValueError):
            compute_training_sample_weights(train_rows, split="validation")
        with self.assertRaises(ValueError):
            compute_training_sample_weights(
                [{"file_name": "v1.wav", "split": "heldout", "prosody_tags": ["high"]}],
                split="train",
            )

    def test_numpy_yin_fallback_tracks_sine_and_ignores_silence(self):
        sr = 16000
        f0, voiced, prob = _numpy_yin_f0(_tone(160.0, 1.0, sr=sr, amp=0.2), sr=sr)
        keep = voiced & np.isfinite(f0) & (prob >= 0.5)
        self.assertGreater(np.count_nonzero(keep), 10)
        self.assertTrue(155.0 < float(np.median(f0[keep])) < 165.0)
        f0_s, voiced_s, prob_s = _numpy_yin_f0(np.zeros(sr, dtype=np.float32), sr=sr)
        self.assertEqual(np.count_nonzero(voiced_s & (prob_s >= 0.5)), 0)


class Section10PronunciationPipelineTests(unittest.TestCase):
    REQUIRED_TERMS = [
        "Re:Zero",
        "Light Novel",
        "Anime Wiki",
        "Series",
        "Mushoku Tensei",
        "Subaru",
        "Emilia",
        "Rem",
        "Roswaal",
        "Vollachia",
        "Priscilla",
        "Arakiya",
        "Al",
        "Abel",
        "Jamal",
        "Mizelda",
        "Cecilus",
    ]

    def test_default_dictionary_has_all_required_terms_unapproved_and_safe(self):
        parsed = load_pronunciation_dict(DEFAULT_PRONUNCIATION_DICT)
        self.assertIsNotNone(parsed)
        entries_by_term = {e["term"]: e for e in parsed["entries"]}

        for term in self.REQUIRED_TERMS:
            self.assertIn(term, entries_by_term, f"Missing required term: {term}")
            entry = entries_by_term[term]
            # Never auto-approve experimental guesses
            self.assertFalse(entry["approved"], f"Entry {term} must default to approved=False")
            self.assertEqual(entry["status"], "candidate_needs_review")
            self.assertIsNone(entry["approved_spoken"])
            self.assertTrue(entry["candidates"], f"Entry {term} needs comparison candidates")

        # Critical Al checks: candidates include Al, A-l, A ru; NEVER AI, ây ai, or An
        al_entry = entries_by_term["Al"]
        al_spokens = [c["spoken"] for c in al_entry["candidates"]]
        self.assertIn("Al", al_spokens)
        self.assertIn("A-l", al_spokens)
        self.assertIn("A ru", al_spokens)
        for bad in ("AI", "A I", "ây ai", "ây-ai", "An", "an"):
            self.assertNotIn(bad, al_spokens)

        # Ensure default dictionary leaves display_text untouched until human approval
        sample = (
            "Trong Re:Zero và Mushoku Tensei, Subaru, Emilia, Rem, Roswaal, "
            "Priscilla, Arakiya, Al, Abel, Jamal, Mizelda và Cecilus xuất hiện ở Vollachia, "
            "cùng các thuật ngữ Light Novel, Anime Wiki và Series."
        )
        res = apply_pronunciation_rules(sample)
        self.assertEqual(res["display_text"], sample)
        self.assertEqual(res["spoken_text"], sample)
        self.assertEqual(res["applied_rules"], [])
        matched_terms = {m["term"] for m in res["unapproved_matches"]}
        for term in self.REQUIRED_TERMS:
            self.assertIn(term, matched_terms)

    def test_forbidden_al_and_blind_r_rewrites_are_rejected(self):
        for bad_spoken in ("AI", "A I", "ây ai", "An", "an"):
            with self.assertRaises(ValueError):
                validate_pronunciation_dict({"Al": bad_spoken})
            with self.assertRaises(ValueError):
                apply_pronunciation_rules("Al nói chuyện.", candidate_overrides={"Al": bad_spoken})

        with self.assertRaises(ValueError):
            validate_pronunciation_dict({"r": "gi"})

    def test_strict_word_boundaries_and_longest_match_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            dict_file = Path(tmp) / "custom_dict.json"
            dict_file.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "version": "test-1.0",
                        "entries": [
                            {
                                "term": "Anime Wiki",
                                "category": "english",
                                "case_sensitive": False,
                                "approved": True,
                                "status": "approved",
                                "approved_spoken": "A-ni-me Wi-ki",
                                "candidates": [{"id": "c1", "spoken": "A-ni-me Wi-ki"}],
                            },
                            {
                                "term": "Wiki",
                                "category": "english",
                                "case_sensitive": False,
                                "approved": True,
                                "status": "approved",
                                "approved_spoken": "Wi-ki-riêng",
                                "candidates": [{"id": "c1", "spoken": "Wi-ki-riêng"}],
                            },
                            {
                                "term": "Al",
                                "category": "foreign_name",
                                "case_sensitive": True,
                                "approved": True,
                                "status": "approved",
                                "approved_spoken": "A-l",
                                "candidates": [{"id": "c1", "spoken": "A-l"}],
                            },
                            {
                                "term": "Rem",
                                "category": "foreign_name",
                                "case_sensitive": True,
                                "approved": True,
                                "status": "approved",
                                "approved_spoken": "Rem-chuẩn",
                                "candidates": [{"id": "c1", "spoken": "Rem-chuẩn"}],
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            text = (
                "Chào mừng đến Anime Wiki và Wiki! "
                "Al gặp Abel, Jamal, Alan, Always, Alpha, Final, Roswaal và [Al]. "
                "Rem kéo rèm cửa rồi nói Remember."
            )
            spoken = spoken_form(text, dict_path=dict_file)
            # Longest-match-first: Anime Wiki uses full rule, standalone Wiki uses shorter rule
            self.assertIn("A-ni-me Wi-ki và Wi-ki-riêng!", spoken)
            # Standalone Al changed, substrings & inline tags preserved
            self.assertIn("A-l gặp Abel, Jamal, Alan, Always, Alpha, Final, Roswaal và [Al].", spoken)
            # Standalone Rem changed, Vietnamese 'rèm' and English 'Remember' untouched
            self.assertIn("Rem-chuẩn kéo rèm cửa rồi nói Remember.", spoken)
            # No Al -> AI / ây ai / An
            self.assertNotIn("ây ai", spoken.lower())
            self.assertNotIn(" An ", spoken)

    def test_multi_candidate_comparison_for_al_and_4_stage_logging(self):
        text = "Al và Abel đang nói chuyện với Mizelda ở Vollachia."
        comps = compare_pronunciation_candidates(text, term="Al", include_phonemes=False)
        spokens = [c["candidate_spoken"] for c in comps]
        self.assertEqual(spokens, ["Al", "A-l", "A ru"])
        for row in comps:
            self.assertFalse(row["approved"])
            self.assertEqual(row["status"], "candidate_needs_review")
            self.assertEqual(row["display_text"], text)
            self.assertIn("Abel", row["spoken_text"])
            self.assertIn("Mizelda", row["spoken_text"])
            self.assertNotIn("ây ai", row["spoken_text"].lower())

        # Test 4-stage pipeline + pre-infer phones_for_text logging with mocked SEA-G2P
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "phones_pre_infer.jsonl"
            with (
                patch("vieneu_utils.phonemize_text.is_sea_g2p_available", return_value=True),
                patch("vieneu_utils.phonemize_text.normalize_text_stage", side_effect=lambda s, **kw: s.lower()),
                patch("vieneu_utils.phonemize_text._phonemize_cached", side_effect=lambda s, **kw: f"PH({s})"),
            ):
                stages = prepare_text_stages(
                    "Al đọc Light Novel Re:Zero!",
                    candidate_overrides={"Al": "A-l"},
                    require_phonemes=True,
                    log_path=log_file,
                    chunk_index=0,
                )
            self.assertEqual(stages["display_text"], "Al đọc Light Novel Re:Zero!")
            self.assertEqual(stages["spoken_text"], "A-l đọc Light Novel Re:Zero!")
            self.assertEqual(stages["normalized_text"], "a-l đọc light novel re:zero!")
            self.assertEqual(stages["phones_for_text"], "PH(A-l đọc Light Novel Re:Zero!)")
            self.assertEqual(stages["phonemes"], stages["phones_for_text"])
            self.assertIsNotNone(stages["pronunciation_dict_fingerprint"])
            logged = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(logged["phones_for_text"], stages["phones_for_text"])
            self.assertEqual(logged["display_text"], stages["display_text"])
            self.assertEqual(logged["chunk_index"], 0)

    def test_dictionary_fingerprint_changes_on_any_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pronunciation_dict.json"
            original_data = json.loads(DEFAULT_PRONUNCIATION_DICT.read_text(encoding="utf-8"))
            p.write_text(json.dumps(original_data, ensure_ascii=False, indent=2), encoding="utf-8")

            info1 = pronunciation_dict_info(p)
            fp1 = pronunciation_dict_fingerprint(p)
            self.assertEqual(info1["fingerprint"], fp1)
            self.assertEqual(info1["pronunciation_dict_fingerprint"], fp1)
            self.assertEqual(info1["approved_count"], 0)

            # Simulate human approving ONE term after build -> fingerprint MUST change
            for entry in original_data["entries"]:
                if entry["term"] == "Al":
                    entry["approved"] = True
                    entry["status"] = "approved"
                    entry["approved_spoken"] = "A-l"
            p.write_text(json.dumps(original_data, ensure_ascii=False, indent=2), encoding="utf-8")

            info2 = pronunciation_dict_info(p)
            fp2 = pronunciation_dict_fingerprint(p)
            self.assertNotEqual(fp1, fp2)
            self.assertEqual(info2["approved_count"], 1)

    def test_same_size_same_mtime_dict_edit_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dict_same_size.json"
            v1 = json.dumps(
                {
                    "schema_version": 2,
                    "version": "1.0",
                    "entries": [
                        {
                            "term": "Roswaal",
                            "category": "foreign_name",
                            "case_sensitive": True,
                            "approved": True,
                            "status": "approved",
                            "approved_spoken": "Rô wa",
                            "candidates": [{"id": "c1", "spoken": "Rô wa"}],
                        }
                    ],
                },
                ensure_ascii=False,
            )
            v2 = json.dumps(
                {
                    "schema_version": 2,
                    "version": "1.1",
                    "entries": [
                        {
                            "term": "Roswaal",
                            "category": "foreign_name",
                            "case_sensitive": True,
                            "approved": True,
                            "status": "approved",
                            "approved_spoken": "Rô-oa",
                            "candidates": [{"id": "c1", "spoken": "Rô-oa"}],
                        }
                    ],
                },
                ensure_ascii=False,
            )
            b1 = v1.encode("utf-8")
            b2 = v2.encode("utf-8")
            self.assertEqual(len(b1), len(b2), "Test requires identical byte lengths")

            p.write_bytes(b1)
            st1 = p.stat()
            info1 = pronunciation_dict_info(p)
            self.assertEqual(info1["version"], "1.0")
            self.assertEqual(spoken_form("Roswaal", dict_path=p), "Rô wa")
            _, rules1 = load_rules(p, st1.st_mtime_ns)
            self.assertEqual(rules1["Roswaal"], "Rô wa")

            # Overwrite with identical byte size AND explicitly preserve identical mtime_ns
            p.write_bytes(b2)
            os.utime(p, ns=(st1.st_atime_ns, st1.st_mtime_ns))
            st2 = p.stat()
            self.assertEqual(st2.st_size, st1.st_size)
            self.assertEqual(st2.st_mtime_ns, st1.st_mtime_ns)

            info2 = pronunciation_dict_info(p)
            self.assertEqual(info2["version"], "1.1")
            self.assertNotEqual(info2["fingerprint"], info1["fingerprint"])
            self.assertEqual(info2["fingerprint"], pronunciation_dict_fingerprint(p))
            self.assertEqual(spoken_form("Roswaal", dict_path=p), "Rô-oa")
            _, rules2 = load_rules(p, st2.st_mtime_ns)
            self.assertEqual(rules2["Roswaal"], "Rô-oa")


class Section11ChunkingPauseJoinTests(unittest.TestCase):
    def test_meaning_based_splitting_keeps_names_and_english_phrases_intact(self):
        text = (
            "Hôm nay chúng ta sẽ cùng xem lại bộ Light Novel nổi tiếng Re:Zero "
            "cùng Anime Wiki và so sánh với Mushoku Tensei nơi Rudeus Greyrat "
            "gặp Roxy Migurdia còn Subaru gặp Priscilla Barielle ở Vollachia."
        )
        protected = [
            "Light Novel",
            "Re:Zero",
            "Anime Wiki",
            "Mushoku Tensei",
            "Rudeus Greyrat",
            "Roxy Migurdia",
            "Priscilla Barielle",
        ]
        for max_chars in (45, 55, 70, 90):
            chunks, gaps = split_text(text, max_chars=max_chars, profile="v5_natural")
            self.assertEqual(" ".join(text.split()), " ".join(" ".join(chunks).split()))
            self.assertEqual(len(gaps), len(chunks) - 1)
            for phrase in protected:
                self.assertTrue(
                    any(phrase in ch for ch in chunks),
                    f"Phrase {phrase!r} was split across chunks at max_chars={max_chars}: {chunks}",
                )

    def test_gap_classification_speaker_change_vs_light_para_and_v4_legacy(self):
        narration = "Đoạn một kết thúc êm dịu.\n\nĐoạn hai chuyển ý nhẹ nhàng."
        chunks_v5, gaps_v5 = split_text(narration, max_chars=120, profile="v5_natural")
        self.assertEqual(gaps_v5, ["para"])

        dialogue = 'Subaru nói: "Chúng ta đi ngay thôi."\n\n"Được rồi!" Emilia đáp lại.'
        chunks_dlg, gaps_dlg = split_text(dialogue, max_chars=120, profile="v5_natural")
        self.assertEqual(gaps_dlg, ["speaker_change"])

        # Pause duration check: v5 light para 260-320ms vs speaker_change longer vs v4 legacy 420ms
        cfg_v5 = resolve_pause_config(profile="v5_natural", sentence_pause=0.28)
        cfg_v4 = resolve_pause_config(profile="v4_legacy", sentence_pause=0.28)
        self.assertTrue(0.26 <= cfg_v5.pause_for_gap("para") <= 0.32)
        self.assertGreater(cfg_v5.pause_for_gap("speaker_change"), cfg_v5.pause_for_gap("para"))
        self.assertAlmostEqual(cfg_v4.pause_for_gap("para"), 0.42, places=3)

        # V4_PARAGRAPH_MS override works cleanly
        with patch.dict(os.environ, {"V4_PARAGRAPH_MS": "310"}):
            self.assertAlmostEqual(cfg_v4.pause_for_gap("para"), 0.31, places=3)
            self.assertAlmostEqual(cfg_v5.pause_for_gap("para"), 0.31, places=3)

    def test_join_chunks_no_double_silence_and_preserves_active_tails(self):
        sr = 24000
        # Case A: Existing trailing 0.20s + leading 0.15s = 0.35s already exceeds target 0.29s
        c1 = np.concatenate([_tone(180.0, 0.40, sr=sr, amp=0.2), np.zeros(int(0.20 * sr), dtype=np.float32)])
        c2 = np.concatenate([np.zeros(int(0.15 * sr), dtype=np.float32), _tone(180.0, 0.40, sr=sr, amp=0.2)])
        joined_a, diag_a = join_chunks(
            [c1, c2], ["para"], sr, 0.28, profile="v5_natural", return_diagnostics=True
        )
        self.assertEqual(diag_a["boundaries"][0]["inserted_pad_s"], 0.0)
        self.assertEqual(len(joined_a), len(c1) + len(c2))
        self.assertFalse(diag_a["time_stretch_applied"])
        self.assertEqual(diag_a["speed_factor"], 1.0)
        self.assertFalse(diag_a["tail_trimmed"])

        # Case B: Active speech right up to the final sample (no trailing silence) ->
        # pad inserted to meet target AND final consonant / active tail NOT clipped or faded!
        active1 = _tone(200.0, 0.40, sr=sr, amp=0.25)
        active2 = _tone(200.0, 0.40, sr=sr, amp=0.25)
        joined_b, diag_b = join_chunks(
            [active1, active2],
            ["para"],
            sr,
            0.28,
            profile="v5_natural",
            level_consistency=False,
            return_diagnostics=True,
        )
        self.assertAlmostEqual(diag_b["boundaries"][0]["inserted_pad_s"], 0.29, delta=0.02)
        # Verify final 5ms of chunk 1 remain completely intact (not faded or trimmed)
        n_tail = int(0.005 * sr)
        np.testing.assert_allclose(joined_b[len(active1) - n_tail : len(active1)], active1[-n_tail:], atol=1e-6)

        # Case C: Gentle level consistency narrows chunk RMS step without clipping or peak-normalizing
        soft = _tone(170.0, 0.50, sr=sr, amp=0.10)
        loud = _tone(170.0, 0.50, sr=sr, amp=0.30)
        joined_c, diag_c = join_chunks(
            [soft, loud], ["sentence"], sr, 0.28, profile="v5_natural", return_diagnostics=True
        )
        self.assertTrue(diag_c["level_consistency_applied"])
        self.assertFalse(diag_c["peak_normalization_applied"])
        self.assertLessEqual(float(np.max(np.abs(joined_c))), 0.98)
        self.assertGreater(diag_c["chunk_gain_db"][0], 0.0)
        self.assertLess(diag_c["chunk_gain_db"][1], 0.0)
        self.assertLessEqual(abs(diag_c["chunk_gain_db"][0]), 2.5)
        self.assertLessEqual(abs(diag_c["chunk_gain_db"][1]), 2.5)

    def test_v4_legacy_mode_full_compatibility(self):
        sr = 24000
        text = "Anh hỏi: bạn đã về chưa? Tuyệt quá!\n\nTôi đã trở về nhà, và sẽ kể lại mọi chuyện; bạn đợi nhé."
        chunks, gaps = split_text(text, max_chars=30, profile="v4_legacy")
        self.assertEqual(" ".join(text.split()), " ".join(" ".join(chunks).split()))
        self.assertIn("para", gaps)
        self.assertTrue(set(gaps) <= {"para", "sentence", "minor"})

        a = _tone(160.0, 0.30, sr=sr, amp=0.15)
        b = _tone(160.0, 0.30, sr=sr, amp=0.30)
        joined_v4, diag_v4 = join_chunks(
            [a, b], ["para"], sr, 0.28, profile="v4_legacy", return_diagnostics=True
        )
        self.assertEqual(diag_v4["profile"], "v4_legacy")
        self.assertFalse(diag_v4["level_consistency_applied"])
        self.assertAlmostEqual(diag_v4["boundaries"][0]["target_pause_s"], 0.42, places=3)
        self.assertEqual(len(joined_v4), len(a) + len(b) + int(round(0.42 * sr)))


if __name__ == "__main__":
    unittest.main()
