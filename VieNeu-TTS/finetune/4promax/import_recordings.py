"""Build a versioned listening queue from local recordings. Never starts training.

Upgraded real-world multi-source ingest pipeline (Sections 6, 7, 8, 12):
- Supports 1, 2, or 3+ source recordings (MP3/AAC/WAV/FLAC) with mixed sample rates.
- Streams audio in bounded chunks (NEVER loads 14h into RAM) while preserving originals untouched.
- Resumable per-chunk & per-source checkpoint state (`ingest_state.json`, `--resume`).
- Symmetric chunk overlap & boundary reconciliation (fixes the overlapping ASR timestamp
  drop bug and prevents clipping leading/trailing consonants).
- Independent per-source quality & microphone diagnostics (`measured` vs `estimated`),
  optional per-source cleaning/exclusion config (no blanket processing).
- Cross-source duplicate detection (normalized text + audio SHA-256 + acoustic fingerprint)
  tagging duplicate groups for strict anti-leakage downstream.
- GPU-aware local Faster Whisper ASR (`--asr-device`, `--asr-compute-type`, `--asr-model-dir`)
  with explicit VRAM release, plus external timestamped JSONL transcript ingest (`--transcripts`).
- Optional speaker embedding extraction & clustering via local OnnxSpeakerEncoder.
- Always outputs a manual review queue (`review_status="pending"`); NEVER auto-approves data.
"""
from __future__ import annotations

import argparse
import collections
from difflib import SequenceMatcher
import json
import math
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from asr_engine import (
    LocalFasterWhisperASR,
    VALID_ASR_COMPUTE_TYPES,
    VALID_ASR_DEVICES,
    load_external_transcripts,
    release_asr_model,
)
from audio_diagnostics import (
    acoustic_similarity,
    analyze_clip_audio,
    compare_source_mic_profiles,
    compute_acoustic_fingerprint,
    probe_audio_info,
    read_audio_segment,
    stream_source_chunks,
    summarize_source_diagnostics,
    write_wav_pcm,
)
from common import (
    DATA,
    DATA_VERSION,
    digest,
    fingerprint,
    normalize_text_key,
    write_json,
)
from source_cleaning import (
    CleaningConfigBundle,
    apply_source_cleaning,
    load_cleaning_config,
)
from speaker_verify import extract_embeddings_for_clips, verify_speakers

NAMES = ("3tieng13p.mp3", "5tieng27p.mp3", "5tieng34p.mp3")


def assess(x, sr):
    """Backward-compatible clip quality summary returning (metrics, flags, errors)."""
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all() or len(x) < sr:
        raise ValueError("Invalid audio")
    hop = sr // 50
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    levels = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor, speech = np.percentile(levels, [10, 90])
    peak = float(np.max(np.abs(x)))
    flags = []
    if speech - floor < 12:
        flags.append("check_music_noise_or_continuous_speech")
    if max(levels[0], levels[-1]) > speech - 8:
        flags.append("check_cut_boundary")
    errors = []
    if speech < -45 or np.mean(np.abs(x) >= 0.999) > 0.005:
        errors.append("silence_or_clipping")
    # A single conservative gain for each utterance, no compression or time warp.
    gain = min(6.0, -20.0 - speech, -2.0 - 20 * math.log10(max(peak, 1e-8)))
    return (
        dict(
            floor_db=float(floor),
            speech_db=float(speech),
            contrast_db=float(speech - floor),
            gain_db=float(gain),
        ),
        flags,
        errors,
    )


def speech_range(x, sr):
    """Ignore silent frames when checking changes in volume within an utterance."""
    x = np.asarray(x, dtype=np.float32)
    hop = sr // 10
    db = 10 * np.log10(np.mean(x[: len(x) // hop * hop].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    active = db[db > max(-55, np.percentile(db, 90) - 25)]
    return float(np.ptp(np.percentile(active, [10, 90]))) if len(active) else 0.0


def _text_similarity(a: str, b: str) -> float:
    ka = normalize_text_key(a)
    kb = normalize_text_key(b)
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0
    return SequenceMatcher(None, ka, kb, autojunk=False).ratio()


def reconcile_asr_segments(
    raw_segments: Sequence[Dict[str, object]],
    duration_sec: float,
    *,
    source_name: str = "",
    min_dur: float = 1.0,
    max_dur: float = 20.0,
    pad_sec: float = 0.04,
    quiet_cut_fn: Optional[Callable[[float, float], Optional[float]]] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Reconcile chunk-overlapped and overlapping-timestamp ASR segments without dropping speech.

    Fixes the legacy bug where `last <= a` dropped valid adjacent segments whenever
    ASR emitted slightly overlapping timestamps (`curr.start < prev.end`).
    Also deduplicates identical utterances captured in two overlapping decode chunks,
    and applies non-overlapping micro-padding so leading/trailing consonants are preserved.
    """
    candidates: List[Dict[str, object]] = []
    rejected: List[Dict[str, object]] = []

    for seg in raw_segments:
        text = str(seg.get("text") or "").strip()
        try:
            a = float(seg["start"])
            b = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            rejected.append(
                {
                    "source": source_name,
                    "original_start": seg.get("start"),
                    "original_end": seg.get("end"),
                    "text": text,
                    "rejection_reasons": ["invalid_timestamps"],
                }
            )
            continue

        reasons: List[str] = []
        if not text:
            reasons.append("empty_transcript")
        if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
            reasons.append("non_increasing_timestamps")
        if a < -0.05 or b > duration_sec + 0.15:
            reasons.append("out_of_source_bounds")
        if reasons:
            rejected.append(
                {
                    "source": source_name,
                    "original_start": a,
                    "original_end": b,
                    "text": text,
                    "rejection_reasons": reasons,
                }
            )
            continue

        a_clamped = max(0.0, a)
        b_clamped = min(float(duration_sec), b)
        if b_clamped <= a_clamped:
            rejected.append(
                {
                    "source": source_name,
                    "original_start": a,
                    "original_end": b,
                    "text": text,
                    "rejection_reasons": ["zero_duration_after_clamp"],
                }
            )
            continue

        candidates.append(
            {
                "start": a_clamped,
                "end": b_clamped,
                "original_start": a,
                "original_end": b,
                "text": text,
                "words": seg.get("words") or [],
                "confidence": seg.get("confidence"),
                "avg_logprob": seg.get("avg_logprob"),
                "no_speech_prob": seg.get("no_speech_prob"),
                "chunk_margin": float(seg.get("_chunk_margin", 999.0)),
                "reconcile_flags": [],
            }
        )

    # Sort deterministically by start, then longer span first
    candidates.sort(key=lambda s: (s["start"], -s["end"]))

    reconciled: List[Dict[str, object]] = []
    for curr in candidates:
        if not reconciled:
            reconciled.append(curr)
            continue

        prev = reconciled[-1]
        ov = prev["end"] - curr["start"]
        if ov <= 0.0:
            reconciled.append(curr)
            continue

        # Compute temporal overlap ratio & text similarity to distinguish
        # window-boundary duplicates from distinct overlapping consecutive segments
        union = max(prev["end"], curr["end"]) - min(prev["start"], curr["start"])
        inter = max(0.0, min(prev["end"], curr["end"]) - max(prev["start"], curr["start"]))
        iou = inter / max(union, 1e-6)
        min_span = max(1e-6, min(prev["end"] - prev["start"], curr["end"] - curr["start"]))
        containment = inter / min_span
        tsim = _text_similarity(str(prev["text"]), str(curr["text"]))

        ka = normalize_text_key(str(prev["text"]))
        kb = normalize_text_key(str(curr["text"]))
        is_text_subset = bool(ka and kb and (ka in kb or kb in ka))
        has_edge_clip = min(float(prev["chunk_margin"]), float(curr["chunk_margin"])) <= 0.35

        # Case 1: Same utterance captured twice in adjacent overlapping decode windows -> keep better-centered copy
        if (
            (iou >= 0.50 and tsim >= 0.50)
            or (containment >= 0.70 and tsim >= 0.65)
            or (containment >= 0.85 and has_edge_clip and (is_text_subset or tsim >= 0.35))
            or (iou >= 0.85)
        ):
            # Prefer the copy farther from a chunk interior boundary, or longer text
            curr_score = (curr["chunk_margin"], len(str(curr["text"])), curr["end"] - curr["start"])
            prev_score = (prev["chunk_margin"], len(str(prev["text"])), prev["end"] - prev["start"])
            if curr_score > prev_score:
                reconciled[-1] = curr
            continue

        # Case 2: Completely nested different speech -> likely simultaneous/overlapping speakers
        if curr["end"] <= prev["end"] + 1e-4:
            if "overlapping_asr_timestamps_check_overlap_speech" not in prev["reconcile_flags"]:
                prev["reconcile_flags"].append("overlapping_asr_timestamps_check_overlap_speech")
            rejected.append(
                {
                    "source": source_name,
                    "original_start": curr["original_start"],
                    "original_end": curr["original_end"],
                    "text": curr["text"],
                    "rejection_reasons": ["nested_overlapping_segment"],
                }
            )
            continue

        # Case 3: Distinct consecutive segments with overlapping timestamps (the exact Whisper bug!)
        # Reconcile shared boundary cleanly using quietest audio frame (if available) or midpoint.
        cut = None
        if quiet_cut_fn is not None:
            try:
                cut = quiet_cut_fn(curr["start"], prev["end"])
            except Exception:
                cut = None
        if cut is None or not (curr["start"] <= cut <= prev["end"]):
            cut = 0.5 * (curr["start"] + prev["end"])

        # Only accept split if both segments stay positive; otherwise handle extreme overlap cleanly
        if cut > prev["start"] + 0.1 and curr["end"] > cut + 0.1:
            prev["end"] = cut
            curr["start"] = cut
            prev["boundary_reconciled"] = True
            curr["boundary_reconciled"] = True
            curr["reconciled_overlap_sec"] = round(float(ov), 4)
            if ov > 1.0:
                prev["reconcile_flags"].append("heavy_asr_overlap_listen")
                curr["reconcile_flags"].append("heavy_asr_overlap_listen")
            reconciled.append(curr)
        else:
            rejected.append(
                {
                    "source": source_name,
                    "original_start": curr["original_start"],
                    "original_end": curr["original_end"],
                    "text": curr["text"],
                    "rejection_reasons": ["severe_overlapping_timestamps"],
                }
            )

    # Apply safe micro-padding without crossing neighbor midpoints so consonants & endings are never clipped
    if pad_sec > 0.0 and reconciled:
        for i, seg in enumerate(reconciled):
            if seg.get("boundary_reconciled"):
                left_limit = reconciled[i - 1]["end"] if i > 0 else 0.0
            else:
                left_limit = 0.5 * (reconciled[i - 1]["end"] + seg["start"]) if i > 0 else 0.0
            if i + 1 < len(reconciled):
                next_seg = reconciled[i + 1]
                right_limit = (
                    next_seg["start"]
                    if next_seg.get("boundary_reconciled")
                    else 0.5 * (seg["end"] + next_seg["start"])
                )
            else:
                right_limit = float(duration_sec)
            seg["start"] = max(left_limit, seg["start"] - pad_sec)
            seg["end"] = min(right_limit, seg["end"] + pad_sec)

    # Final duration filter with explicit provenance for every rejected segment
    accepted: List[Dict[str, object]] = []
    for seg in reconciled:
        dur = seg["end"] - seg["start"]
        if dur < min_dur:
            rejected.append(
                {
                    "source": source_name,
                    "original_start": seg["original_start"],
                    "original_end": seg["original_end"],
                    "reconciled_start": seg["start"],
                    "reconciled_end": seg["end"],
                    "duration": round(dur, 4),
                    "text": seg["text"],
                    "rejection_reasons": ["duration_too_short"],
                }
            )
            continue
        if dur > max_dur:
            rejected.append(
                {
                    "source": source_name,
                    "original_start": seg["original_start"],
                    "original_end": seg["original_end"],
                    "reconciled_start": seg["start"],
                    "reconciled_end": seg["end"],
                    "duration": round(dur, 4),
                    "text": seg["text"],
                    "rejection_reasons": ["duration_too_long"],
                }
            )
            continue
        seg.pop("chunk_margin", None)
        accepted.append(seg)

    return accepted, rejected


def detect_cross_source_duplicates(
    queue: Sequence[Dict[str, object]],
    *,
    acoustic_threshold: float = 0.92,
) -> Dict[str, object]:
    """Detect within-source and cross-source duplicates via text, audio SHA-256, and acoustic fingerprint.

    Assigns deterministic `duplicate_group_id` and duplicate review flags directly onto rows
    (catching repeated intros across all 3 MP3s and preventing train/val/heldout leakage).
    """
    n = len(queue)
    parent = list(range(n))
    reasons: Dict[Tuple[int, int], List[str]] = collections.defaultdict(list)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int, reason: str) -> None:
        key = (min(i, j), max(i, j))
        if reason not in reasons[key]:
            reasons[key].append(reason)
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    # 1) Exact normalized text groups
    by_text: Dict[str, List[int]] = collections.defaultdict(list)
    # 2) Exact audio SHA-256 groups
    by_sha: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, row in enumerate(queue):
        tk = normalize_text_key(str(row.get("text", "")))
        if tk:
            by_text[tk].append(idx)
        sha = row.get("audio_sha256")
        if sha:
            by_sha[str(sha)].append(idx)

    for indices in by_text.values():
        if len(indices) >= 2:
            for k in range(1, len(indices)):
                union(indices[0], indices[k], "normalized_text_duplicate")

    for indices in by_sha.values():
        if len(indices) >= 2:
            for k in range(1, len(indices)):
                union(indices[0], indices[k], "audio_sha256_duplicate")

    # 3) Acoustic fingerprint matching (duration-gated cosine similarity)
    fp_indices = [
        idx
        for idx, r in enumerate(queue)
        if isinstance(r.get("acoustic_fingerprint"), dict) and r["acoustic_fingerprint"].get("vector")
    ]
    for a_pos in range(len(fp_indices)):
        i = fp_indices[a_pos]
        ri = queue[i]
        di = float(ri.get("duration") or (ri["end"] - ri["start"]))
        fi = ri["acoustic_fingerprint"]
        for b_pos in range(a_pos + 1, len(fp_indices)):
            j = fp_indices[b_pos]
            rj = queue[j]
            dj = float(rj.get("duration") or (rj["end"] - rj["start"]))
            if di > 0 and dj > 0:
                if min(di, dj) / max(di, dj) < 0.80:
                    continue
            sim = acoustic_similarity(fi, rj["acoustic_fingerprint"])
            if sim >= acoustic_threshold:
                union(i, j, "acoustic_fingerprint_duplicate")

    # Collect connected components of size >= 2
    comp: Dict[int, List[int]] = collections.defaultdict(list)
    for idx in range(n):
        comp[find(idx)].append(idx)

    groups: List[Dict[str, object]] = []
    group_counter = 0
    for root in sorted(comp.keys()):
        members = sorted(comp[root])
        if len(members) < 2:
            queue[members[0]].setdefault("duplicate_group_id", None)
            continue
        group_counter += 1
        gid = f"dup_{group_counter:04d}"
        member_sources = sorted({str(queue[m]["source"]) for m in members})
        is_cross_source = len(member_sources) > 1
        group_reasons = sorted(
            {
                r
                for a in members
                for b in members
                if a < b
                for r in reasons.get((a, b), [])
            }
        )
        for m in members:
            row = queue[m]
            row["duplicate_group_id"] = gid
            row_flags = row.setdefault("flags", [])
            dup_flag = "cross_source_duplicate" if is_cross_source else "intra_source_duplicate"
            if dup_flag not in row_flags:
                row_flags.append(dup_flag)
            if "normalized_text_duplicate" in group_reasons and "duplicate_text" not in row_flags:
                row_flags.append("duplicate_text")
            if "acoustic_fingerprint_duplicate" in group_reasons and "acoustic_duplicate" not in row_flags:
                row_flags.append("acoustic_duplicate")

        groups.append(
            {
                "duplicate_group_id": gid,
                "cross_source": is_cross_source,
                "sources": member_sources,
                "match_reasons": group_reasons,
                "members": [
                    {
                        "file_name": queue[m]["file_name"],
                        "source": queue[m]["source"],
                        "start": queue[m]["start"],
                        "end": queue[m]["end"],
                        "text": queue[m]["text"],
                    }
                    for m in members
                ],
            }
        )

    return {
        "duplicate_group_count": len(groups),
        "cross_source_group_count": sum(1 for g in groups if g["cross_source"]),
        "total_duplicated_clips": sum(len(g["members"]) for g in groups),
        "groups": groups,
    }


def _safe_pitch_summary(wav: np.ndarray, sr: int, text: Optional[str] = None) -> Dict[str, object]:
    """Call @prosody-text's pitch_summary cleanly, degrading safely if librosa is absent."""
    try:
        from pitch import pitch_summary

        try:
            return dict(pitch_summary(wav, sr, text=text))
        except TypeError:
            return dict(pitch_summary(wav, sr))
    except Exception:
        return {
            "median_hz": None,
            "p10_hz": None,
            "p90_hz": None,
            "voiced_fraction": 0.0,
            "estimated_only": True,
            "pitch_backend_unavailable": True,
        }


def _safe_describe_recordings(queue: List[Dict[str, object]]) -> Dict[str, object]:
    """Call @prosody-text's describe_recordings and ensure suggested tag fields exist."""
    try:
        from pitch import describe_recordings

        report = describe_recordings(queue)
    except Exception:
        report = {}
    for row in queue:
        tags = row.get("suggested_tags") or row.get("prosody_tags") or row.get("quality", {}).get("prosody") or ["pitch_uncertain"]
        row["prosody_tags"] = list(tags)
        row["suggested_tags"] = list(tags)
        row["tags_require_review"] = True
    return report


def _source_file_signature(path: Path) -> Dict[str, object]:
    st = path.stat()
    info = probe_audio_info(path)
    return {
        "name": path.name,
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "sample_rate": int(info["sample_rate"]),
        "channels": int(info["channels"]),
        "duration_sec": round(float(info["duration_sec"]), 4),
        "codec_name": info["codec_name"],
    }


def _extract_source_segments_streamed(
    source_path: Path,
    *,
    info: Dict[str, object],
    checkpoint_dir: Path,
    target_sr: int,
    chunk_sec: float,
    overlap_sec: float,
    transcripts_path: Optional[Path] = None,
    asr_transcribe_chunk: Optional[Callable[[np.ndarray, int, float], List[Dict[str, object]]]] = None,
    resume: bool = False,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    """Stream source in bounded chunks, collecting raw segments + per-window diagnostics + checkpoints."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    window_diags: List[Dict[str, object]] = []
    pre_rejected: List[Dict[str, object]] = []

    if transcripts_path is not None:
        raw_segments, pre_rejected = load_external_transcripts(transcripts_path, source_path)
        # Still run bounded-chunk audio diagnostics so per-source mic/noise report is measured
        for chunk in stream_source_chunks(
            source_path,
            chunk_sec=chunk_sec,
            overlap_sec=0.0,
            target_sr=target_sr,
        ):
            if len(chunk.samples) >= max(64, chunk.sample_rate // 5):
                window_diags.append(analyze_clip_audio(chunk.samples, chunk.sample_rate))
        return raw_segments, pre_rejected, window_diags

    if asr_transcribe_chunk is None:
        raise ValueError("Either transcripts_path or an ASR backend must be provided.")

    raw_segments: List[Dict[str, object]] = []
    dur = float(info["duration_sec"])
    for chunk in stream_source_chunks(
        source_path,
        chunk_sec=chunk_sec,
        overlap_sec=overlap_sec,
        target_sr=target_sr,
    ):
        ck_path = checkpoint_dir / f"{source_path.stem}_chunk_{chunk.chunk_index:05d}.json"
        if resume and ck_path.exists():
            saved = json.loads(ck_path.read_text(encoding="utf-8-sig"))
            if abs(float(saved.get("core_start", -1)) - chunk.core_start) < 1e-2:
                raw_segments.extend(saved.get("segments") or [])
                if saved.get("window_diagnostic"):
                    window_diags.append(saved["window_diagnostic"])
                continue

        w_diag = None
        if len(chunk.samples) >= max(64, chunk.sample_rate // 5):
            # Measure diagnostics on the non-overlapping core slice so chunks aren't double-counted
            core_lo = max(0, int(round((chunk.core_start - chunk.read_start) * chunk.sample_rate)))
            core_hi = min(len(chunk.samples), int(round((chunk.core_end - chunk.read_start) * chunk.sample_rate)))
            core_slice = chunk.samples[core_lo:core_hi]
            if len(core_slice) >= max(64, chunk.sample_rate // 5):
                w_diag = analyze_clip_audio(core_slice, chunk.sample_rate)
                window_diags.append(w_diag)

        chunk_segs = asr_transcribe_chunk(chunk.samples, chunk.sample_rate, chunk.read_start)
        kept_for_chunk: List[Dict[str, object]] = []
        is_first = chunk.read_start <= 1e-3
        is_last = chunk.read_end >= dur - 0.1
        for seg in chunk_segs:
            s_a = float(seg["start"])
            s_b = float(seg["end"])
            # Distance to interior chunk edges; segments cleanly inside the window score higher
            left_margin = 999.0 if is_first else (s_a - chunk.read_start)
            right_margin = 999.0 if is_last else (chunk.read_end - s_b)
            min_margin = min(left_margin, right_margin)
            # Drop fragments clipped right against an interior window boundary when the
            # neighboring overlapping chunk will contain the complete utterance
            if (not is_first and s_a < chunk.read_start + 0.15 and s_b < chunk.core_start) or (
                not is_last and s_b > chunk.read_end - 0.15 and s_a > chunk.core_end
            ):
                continue
            seg_copy = dict(seg)
            seg_copy["_chunk_margin"] = round(float(min_margin), 4)
            kept_for_chunk.append(seg_copy)

        write_json(
            ck_path,
            {
                "source": source_path.name,
                "chunk_index": chunk.chunk_index,
                "core_start": chunk.core_start,
                "core_end": chunk.core_end,
                "read_start": chunk.read_start,
                "read_end": chunk.read_end,
                "segments": kept_for_chunk,
                "window_diagnostic": w_diag,
            },
        )
        raw_segments.extend(kept_for_chunk)

    return raw_segments, pre_rejected, window_diags


def ingest_recordings(
    source_paths: Sequence[Path],
    *,
    data_dir: Path,
    transcripts_path: Optional[Path] = None,
    asr_model_dir: Optional[Path] = None,
    asr_device: str = "auto",
    asr_compute_type: str = "auto",
    asr_transcribe_chunk: Optional[Callable[[np.ndarray, int, float], List[Dict[str, object]]]] = None,
    asr_env: Optional[Dict[str, object]] = None,
    target_sr: int = 24000,
    chunk_sec: float = 90.0,
    overlap_sec: float = 15.0,
    min_dur: float = 1.0,
    max_dur: float = 20.0,
    pad_sec: float = 0.04,
    resume: bool = False,
    cleaning_config: Optional[CleaningConfigBundle] = None,
    exclude_sources: Sequence[str] = (),
    speaker_encoder_onnx: Optional[Path] = None,
    speaker_embed_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    data_version: str = "",
) -> Dict[str, object]:
    """Run the full resumable multi-source ingest pipeline without modifying original audio."""
    data_dir = Path(data_dir)
    if any((data_dir / name).exists() for name in ("release.json", "decisions.json")):
        raise ValueError("Reviewed or frozen dataset. Choose a new version before ingest.")
    if not resume and (data_dir / "queue.json").exists():
        raise ValueError(f"Output directory already contains queue.json ({data_dir}); choose a new version or pass resume=True.")
    if not source_paths:
        raise ValueError("At least one source recording must be provided.")

    resolved_sources = [Path(p).resolve(strict=True) for p in dict.fromkeys(source_paths)]
    bundle = cleaning_config or CleaningConfigBundle()
    excluded_set = set(exclude_sources)
    for src_name, pol in bundle.per_source.items():
        if pol.exclude:
            excluded_set.add(src_name)

    if len({p.stem.casefold() for p in resolved_sources}) != len(resolved_sources):
        raise ValueError("Source filenames must have unique stems")
    transcripts = {}
    if transcripts_path is not None:
        root = Path(transcripts_path)
        if root.is_file() and len(resolved_sources) > 1:
            for line in root.read_text(encoding="utf-8-sig").splitlines():
                if line.strip() and not json.loads(line).get("source"):
                    raise ValueError("Shared transcript requires source on every row")
        for src in resolved_sources:
            if src.name in excluded_set:
                continue
            candidate = root / (src.stem + ".jsonl") if root.is_dir() else root
            if not candidate.is_file():
                candidate = root / (src.name + ".jsonl")
            transcripts[src.name] = digest(candidate)
    contract = json.loads(json.dumps(dict(
        files={str(p): digest(p) for p in resolved_sources if p.name not in excluded_set},
        version=data_version, excluded=sorted(excluded_set), cleaning=bundle.to_dict(),
        transcripts=transcripts, model=str(asr_model_dir), custom=asr_transcribe_chunk is not None,
        device=asr_device, compute=asr_compute_type, sr=target_sr, chunk=chunk_sec,
        overlap=overlap_sec, minimum=min_dur, maximum=max_dur, pad=pad_sec,
        encoder=digest(speaker_encoder_onnx) if speaker_encoder_onnx else None,
    )))
    dest = data_dir / "raw_audio"
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = data_dir / "ingest_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_path = data_dir / "ingest_state.json"

    state: Dict[str, object] = {}
    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    else:
        state = {
            "data_version": data_version,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sources": {},
            "completed_sources": [],
        }

    if resume and state_path.exists():
        if state.get("contract") != contract:
            raise ValueError("Ingest settings or inputs changed. Choose a new data version.")
    elif any(checkpoint_dir.iterdir()):
        raise ValueError("Orphaned ingestion cache. Choose a new data version.")
    state["contract"] = contract
    write_json(state_path, state)

    asr_wrapper: Optional[LocalFasterWhisperASR] = None
    asr_report: Dict[str, object] = {
        "mode": "external_jsonl" if transcripts_path is not None else ("custom_transcribe_fn" if asr_transcribe_chunk is not None else "faster_whisper"),
        "released": False,
    }
    if transcripts_path is None and asr_transcribe_chunk is None:
        if asr_model_dir is None:
            raise ValueError("Provide --transcripts or --asr-model-dir/--local-asr")
        asr_wrapper = LocalFasterWhisperASR(
            asr_model_dir,
            device=asr_device,
            compute_type=asr_compute_type,
            env=asr_env,
        )
        asr_report["plan"] = asr_wrapper.plan.to_dict()
        asr_transcribe_chunk = lambda wav, sr, off: asr_wrapper.transcribe_chunk(wav, sr, offset_sec=off)

    recordings_manifest: Dict[str, str] = {}
    excluded_report: Dict[str, Dict[str, object]] = {}
    source_diagnostics: Dict[str, Dict[str, object]] = {}
    source_report: Dict[str, Dict[str, object]] = {}
    queue: List[Dict[str, object]] = []
    rejected_all: List[Dict[str, object]] = []

    try:
        for src in resolved_sources:
            sig = _source_file_signature(src)
            prev_sig = (state.get("sources") or {}).get(src.name)
            if resume and prev_sig is not None:
                if prev_sig.get("size_bytes") != sig["size_bytes"] or prev_sig.get("duration_sec") != sig["duration_sec"]:
                    raise ValueError(
                        f"Source file {src.name} changed since interrupted ingest; refusing inconsistent resume."
                    )
            state.setdefault("sources", {})[src.name] = sig

            policy = bundle.policy_for(src.name)
            if src.name in excluded_set or policy.exclude:
                reason = policy.exclude_reason or "excluded_by_user_after_quality_evaluation"
                excluded_report[src.name] = {
                    "source": src.name,
                    "path": str(src),
                    "excluded": True,
                    "exclude_reason": reason,
                    "info": sig,
                }
                write_json(state_path, state)
                continue

            recordings_manifest[src.name] = str(src)
            src_cache = checkpoint_dir / f"{src.stem}_completed.json"
            if resume and src.name in (state.get("completed_sources") or []) and src_cache.exists():
                cached = json.loads(src_cache.read_text(encoding="utf-8-sig"))
                queue.extend(cached["rows"])
                rejected_all.extend(cached["rejected"])
                source_diagnostics[src.name] = cached["diagnostics"]
                source_report[src.name] = cached["report"]
                continue

            info = probe_audio_info(src)
            raw_segments, pre_rejected, window_diags = _extract_source_segments_streamed(
                src,
                info=info,
                checkpoint_dir=checkpoint_dir,
                target_sr=target_sr,
                chunk_sec=chunk_sec,
                overlap_sec=overlap_sec,
                transcripts_path=transcripts_path,
                asr_transcribe_chunk=asr_transcribe_chunk,
                resume=resume,
            )
            rejected_all.extend(pre_rejected)

            def _quiet_cut(lo_sec: float, hi_sec: float) -> Optional[float]:
                if hi_sec <= lo_sec:
                    return None
                seg_wav, seg_sr = read_audio_segment(src, lo_sec, hi_sec, target_sr=target_sr, mono=True)
                hop = max(1, int(round(seg_sr * 0.01)))
                n_frames = len(seg_wav) // hop
                if n_frames < 2:
                    return None
                env = np.sqrt(np.mean(seg_wav[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
                min_idx = int(np.argmin(env))
                return lo_sec + (min_idx + 0.5) * 0.01

            reconciled, seg_rejected = reconcile_asr_segments(
                raw_segments,
                float(info["duration_sec"]),
                source_name=src.name,
                min_dur=min_dur,
                max_dur=max_dur,
                pad_sec=pad_sec,
                quiet_cut_fn=_quiet_cut,
            )
            rejected_all.extend(seg_rejected)

            stats = collections.Counter()
            levels = []
            clip_diags: List[Dict[str, object]] = []
            src_rows: List[Dict[str, object]] = []
            src_rejected: List[Dict[str, object]] = list(pre_rejected) + list(seg_rejected)

            for idx, seg in enumerate(reconciled):
                a, b = float(seg["start"]), float(seg["end"])
                text = str(seg["text"]).strip()
                x, sr = read_audio_segment(src, a, b, target_sr=target_sr, mono=True)
                if len(x) < max(64, int(sr * min_dur * 0.9)):
                    rej = {
                        "source": src.name,
                        "original_start": seg["original_start"],
                        "original_end": seg["original_end"],
                        "start": a,
                        "end": b,
                        "text": text,
                        "rejection_reasons": ["decoded_audio_too_short"],
                    }
                    src_rejected.append(rej)
                    rejected_all.append(rej)
                    stats["rejected"] += 1
                    continue

                diag = analyze_clip_audio(x, sr)
                try:
                    q, assess_flags, assess_errors = assess(x, sr)
                except ValueError:
                    q = {
                        "floor_db": diag["estimated"]["noise_floor_db"],
                        "speech_db": diag["estimated"]["speech_loudness_db"],
                        "contrast_db": diag["estimated"]["dynamic_range_db"],
                        "gain_db": diag["estimated"]["conservative_gain_db"],
                    }
                    assess_flags = []
                    assess_errors = ["silence_or_clipping"]

                hard_errors = list(dict.fromkeys(list(assess_errors) + list(diag["hard_errors"])))
                if hard_errors:
                    rej = {
                        "source": src.name,
                        "original_start": seg["original_start"],
                        "original_end": seg["original_end"],
                        "start": a,
                        "end": b,
                        "duration": round(len(x) / float(sr), 4),
                        "text": text,
                        "rejection_reasons": hard_errors,
                        "diagnostics": {
                            "measured": diag["measured"],
                            "estimated": diag["estimated"],
                        },
                    }
                    src_rejected.append(rej)
                    rejected_all.append(rej)
                    stats["rejected"] += 1
                    continue

                clip_diags.append(diag)
                q.update(_safe_pitch_summary(x, sr, text=text))
                q["level_range_db"] = float(speech_range(x, sr))
                q["rms"] = diag["measured"]["rms"]
                q["peak"] = diag["measured"]["peak"]
                q["clipped_fraction"] = diag["measured"]["clipping_rate"]

                flags = list(
                    dict.fromkeys(
                        list(assess_flags)
                        + list(diag["flags"])
                        + list(seg.get("reconcile_flags") or [])
                    )
                )
                if q["level_range_db"] > 15 and "check_level_change" not in flags:
                    flags.append("check_level_change")
                if re.search(r"[A-Z][a-z]+", text) and "check_names_and_english" not in flags:
                    flags.append("check_names_and_english")

                # Per-source optional cleaning (default: conservative gain only, never blanket denoise/EQ)
                cleaned_wav, cleaning_meta = apply_source_cleaning(
                    x, sr, policy, conservative_gain_db=float(q["gain_db"])
                )
                clip_path = dest / f"{src.stem}_{idx:06d}.wav"
                write_wav_pcm(clip_path, cleaned_wav, sr, subtype="PCM_24")

                row = {
                    "file_name": clip_path.name,
                    "audio_path": str(clip_path),
                    "source": src.name,
                    "source_sample_rate": int(info["sample_rate"]),
                    "start": round(a, 6),
                    "end": round(b, 6),
                    "original_start": round(float(seg["original_start"]), 6),
                    "original_end": round(float(seg["original_end"]), 6),
                    "duration": round(len(cleaned_wav) / float(sr), 6),
                    "text": text,
                    "display_text": text,
                    "quality": q,
                    "diagnostics": {
                        "measured": diag["measured"],
                        "estimated": diag["estimated"],
                    },
                    "cleaning": cleaning_meta,
                    "acoustic_fingerprint": compute_acoustic_fingerprint(x, sr),
                    "scene_group": f"{src.name}:{int(a // 600)}",
                    "duplicate_group_id": None,
                    "sample_rate": int(sr),
                    "channels": 1,
                    "audio_sha256": digest(clip_path),
                    "flags": flags,
                    "hard_errors": [],
                    "review_status": "pending",
                    "boundary_reconciled": bool(seg.get("boundary_reconciled", False)),
                }
                row["fingerprint"] = fingerprint(row)
                src_rows.append(row)
                queue.append(row)
                stats.update(flags)
                stats["pending"] += 1
                levels.append(q["contrast_db"])

            diag_for_source = summarize_source_diagnostics(
                src.name, clip_diags if clip_diags else window_diags, source_info=info
            )
            source_diagnostics[src.name] = diag_for_source
            src_rep = dict(
                stats,
                source_sample_rate=int(info["sample_rate"]),
                source_duration_sec=round(float(info["duration_sec"]), 3),
                rejected_total=len(src_rejected),
                median_contrast_db=float(np.median(levels)) if levels else None,
                cleaning_mode=policy.mode,
            )
            source_report[src.name] = src_rep

            write_json(
                src_cache,
                {
                    "source": src.name,
                    "rows": src_rows,
                    "rejected": src_rejected,
                    "diagnostics": diag_for_source,
                    "report": src_rep,
                },
            )
            if src.name not in state["completed_sources"]:
                state["completed_sources"].append(src.name)
            state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            write_json(state_path, state)
    finally:
        if asr_wrapper is not None:
            asr_report["release_info"] = asr_wrapper.release()
            asr_report["released"] = True
        else:
            release_asr_model(None)

    # Cross-source microphone comparison
    mic_comparison = compare_source_mic_profiles(source_diagnostics)

    # Cross-source duplicate detection (text + audio hash + acoustic fingerprint)
    duplicates_report = detect_cross_source_duplicates(queue)

    # Prosody summary & suggested tags (calls @prosody-text's pitch.describe_recordings)
    pitch_report = _safe_describe_recordings(queue)

    # Optional speaker embedding extraction & per-source cluster / mic-aware review analysis
    speaker_report: Dict[str, object] = {"status": "not_run"}
    if speaker_embed_fn is not None or speaker_encoder_onnx is not None:
        embeddings, emb_meta = extract_embeddings_for_clips(
            queue,
            embed_fn=speaker_embed_fn,
            onnx_path=speaker_encoder_onnx,
        )
        if embeddings:
            write_json(data_dir / "speaker_embeddings.json", embeddings)
            spk_res = verify_speakers(queue, embeddings, mic_comparison=mic_comparison)
            speaker_report = {"status": "completed", "extraction": emb_meta, **spk_res}
            for row in queue:
                clip_spk = spk_res["per_clip"].get(row["file_name"]) or {}
                row["speaker_similarity"] = clip_spk.get("speaker_similarity")
                row["speaker_cluster_id"] = clip_spk.get("speaker_cluster_id")
                for fl in clip_spk.get("flags") or []:
                    if fl not in row["flags"]:
                        row["flags"].append(fl)
        else:
            speaker_report = {"status": "encoder_unavailable", "extraction": emb_meta}

    # Refresh fingerprints after any metadata/flag updates (fingerprint only hashes core provenance fields)
    for row in queue:
        row["fingerprint"] = fingerprint(row)

    write_json(data_dir / "recordings.json", recordings_manifest)
    write_json(data_dir / "pitch_report.json", pitch_report)
    write_json(data_dir / "source_report.json", source_report)
    write_json(
        data_dir / "source_diagnostics.json",
        {
            "sources": source_diagnostics,
            "excluded_sources": excluded_report,
            "mic_comparison": mic_comparison,
        },
    )
    write_json(data_dir / "duplicates_report.json", duplicates_report)
    write_json(data_dir / "rejected_segments.json", rejected_all)
    write_json(data_dir / "asr_report.json", asr_report)
    write_json(data_dir / "speaker_report.json", speaker_report)
    write_json(data_dir / "queue.json", queue)

    state["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state["queue_count"] = len(queue)
    state["rejected_count"] = len(rejected_all)
    write_json(state_path, state)

    return {
        "queue_count": len(queue),
        "rejected_count": len(rejected_all),
        "sources": source_report,
        "excluded_sources": list(excluded_report.keys()),
        "duplicates": {
            "groups": duplicates_report["duplicate_group_count"],
            "cross_source_groups": duplicates_report["cross_source_group_count"],
        },
        "mic_comparison": mic_comparison,
        "asr": asr_report,
        "speaker": speaker_report.get("counts") if isinstance(speaker_report, dict) else None,
    }


def _resolve_cli_sources(folder: Path, requested: Optional[Sequence[str]]) -> List[Path]:
    if requested:
        paths = []
        for item in dict.fromkeys(requested):
            p = Path(item)
            if not p.is_absolute():
                p = folder / item
            paths.append(p.resolve(strict=True))
        return paths
    # Default: pick whichever of the 3 standard narrator files exist in folder
    found = [(folder / n).resolve(strict=True) for n in NAMES if (folder / n).is_file()]
    if not found:
        raise FileNotFoundError(f"None of default sources {NAMES} found in {folder}; specify --sources explicitly.")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="Directory containing source recordings")
    ap.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="1, 2, or 3+ source filenames (or paths). Defaults to existing files from the 3 narrator MP3s.",
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--transcripts", type=Path, help="Directory or file of external timestamped JSONL transcripts")
    group.add_argument("--local-asr", "--asr-model-dir", dest="asr_model_dir", type=Path, help="Local Faster Whisper model directory (never downloads)")
    ap.add_argument("--asr-device", choices=VALID_ASR_DEVICES, default="auto")
    ap.add_argument("--asr-compute-type", choices=VALID_ASR_COMPUTE_TYPES, default="auto")
    ap.add_argument("--target-sr", type=int, default=24000)
    ap.add_argument("--chunk-sec", type=float, default=90.0)
    ap.add_argument("--overlap-sec", type=float, default=15.0)
    ap.add_argument("--resume", action="store_true", help="Resume an interrupted ingest for the current VIENEU_4PROMAX_DATA_VERSION")
    ap.add_argument("--source-config", type=Path, default=None, help="Optional per-source cleaning/exclusion config JSON")
    ap.add_argument("--exclude-sources", nargs="*", default=[], help="Source filenames to exclude after quality evaluation")
    ap.add_argument("--speaker-encoder-onnx", type=Path, default=None, help="Optional local speaker_encoder.onnx path")
    args = ap.parse_args()

    if not DATA_VERSION:
        ap.error("Choose a VIENEU_4PROMAX_DATA_VERSION")
    if DATA.exists() and not args.resume:
        ap.error("Choose an unused VIENEU_4PROMAX_DATA_VERSION or pass --resume")

    files = _resolve_cli_sources(args.folder, args.sources)
    cleaning_cfg = load_cleaning_config(args.source_config) if args.source_config else None
    summary = ingest_recordings(
        files,
        data_dir=DATA,
        transcripts_path=args.transcripts,
        asr_model_dir=args.asr_model_dir,
        asr_device=args.asr_device,
        asr_compute_type=args.asr_compute_type,
        target_sr=args.target_sr,
        chunk_sec=args.chunk_sec,
        overlap_sec=args.overlap_sec,
        resume=args.resume,
        cleaning_config=cleaning_cfg,
        exclude_sources=args.exclude_sources,
        speaker_encoder_onnx=args.speaker_encoder_onnx,
        data_version=DATA_VERSION,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
