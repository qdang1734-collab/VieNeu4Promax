"""Single-narrator speaker verification with multi-anchor TRAIN-only references.

Key guarantees:
- Reuses VieNeu's frozen ONNX speaker encoder (`OnnxSpeakerEncoder` + `speaker_encoder.onnx`)
  when locally available, without downloading models or fabricating ONNX embeddings.
- Supports multiple human-approved anchor clips; strictly enforces TRAIN-only anchors
  (NEVER validation or heldout clips).
- Detects distinct speaker clusters per source and flags uncertain or likely-other-speaker
  clips (`speaker_uncertain`, `speaker_other_suspected`) for human review.
- Accounts for same narrator across multiple microphones (using mic spectral/level
  diagnostics) and NEVER rejects clips solely because of pitch differences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from common import HOME, PINNED_BASE, PROJECT, digest, reviewed, machine_screened, write_json

EMBED_DIM = 192


def discover_speaker_encoder_onnx(explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Locate a compatible local speaker_encoder.onnx without downloading anything."""
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            PINNED_BASE / "speaker_encoder.onnx",
            PROJECT / "model" / "speaker_encoder.onnx",
        ]
    )
    runs_dir = HOME / "runs"
    if runs_dir.is_dir():
        for merged_onnx in sorted(runs_dir.glob("*/merged/speaker_encoder.onnx")):
            candidates.append(merged_onnx)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def probe_speaker_encoder(explicit_path: Optional[Path] = None) -> Dict[str, object]:
    """Report whether the existing VieNeu ONNX speaker encoder can run in this environment."""
    onnx_path = discover_speaker_encoder_onnx(explicit_path)
    missing: List[str] = []
    for mod in ("onnxruntime", "soxr"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    has_fbank = False
    for fb_mod in ("kaldi_native_fbank", "torchaudio"):
        try:
            __import__(fb_mod)
            has_fbank = True
            break
        except Exception:
            pass
    if not has_fbank:
        missing.append("kaldi_native_fbank (or torchaudio)")

    available = bool(onnx_path is not None and not missing)
    return {
        "available": available,
        "onnx_path": str(onnx_path) if onnx_path else None,
        "onnx_sha256": digest(onnx_path) if onnx_path else None,
        "missing_dependencies": missing,
        "encoder_class": "vieneu._v3_turbo_engine.speaker.onnx_extractor.OnnxSpeakerEncoder",
        "embedding_dim": EMBED_DIM,
    }


def load_speaker_encoder(explicit_path: Optional[Path] = None, device: str = "cpu"):
    """Load VieNeu's existing OnnxSpeakerEncoder locally (never downloads from HF)."""
    status = probe_speaker_encoder(explicit_path)
    if not status["available"]:
        raise RuntimeError(
            "Local OnnxSpeakerEncoder unavailable: "
            f"onnx_path={status['onnx_path']}, missing={status['missing_dependencies']}"
        )
    import onnxruntime as ort  # type: ignore
    from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return OnnxSpeakerEncoder(str(status["onnx_path"]), device=device, sess_options=opts)


def _normalize_vector(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Invalid non-finite or empty speaker embedding")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        raise ValueError("Zero-norm speaker embedding")
    return (arr / norm).astype(np.float32)


def assign_source_block_split(
    row: Dict[str, object],
    *,
    validation_blocks: Sequence[int] = (8,),
    heldout_blocks: Sequence[int] = (9,),
    block_sec: float = 600.0,
    guard_sec: float = 20.0,
) -> str:
    """Derive deterministic 600s-block split matching prepare.py when queue rows lack 'split'."""
    if "start" not in row or "end" not in row:
        return "unsplit"
    start = float(row["start"])
    end = float(row["end"])
    block = int(start // block_sec)
    if start < block * block_sec + guard_sec or end > (block + 1) * block_sec - guard_sec:
        return "boundary_guard_excluded"
    if block % 10 in set(heldout_blocks):
        return "heldout"
    if block % 10 in set(validation_blocks):
        return "validation"
    return "train"


def _row_passes_review(row: Dict[str, object], dec: Optional[Dict[str, object]], *, allow_automatic: bool) -> bool:
    """Check approval on raw queue rows or post-select_rows rows whose text was corrected."""
    check_fn = machine_screened if allow_automatic else reviewed
    if check_fn(row, dec):
        return True
    orig_text = row.get("original_text")
    if orig_text is not None and dec is not None:
        corrected = str(dec.get("corrected_text", "")).strip()
        if str(row.get("text", "")).strip() == corrected:
            unmutated = {**row, "text": orig_text}
            if check_fn(unmutated, dec):
                return True
    return False


def build_train_speaker_reference(
    rows: Sequence[Dict[str, object]],
    embeddings: Dict[str, Sequence[float]],
    decisions: Optional[Dict[str, Dict[str, object]]] = None,
    *,
    anchor_clip_ids: Optional[Sequence[str]] = None,
    allow_automatic: bool = False,
    method: str = "coordinate_median",
) -> Dict[str, object]:
    """Build speaker reference strictly from APPROVED TRAIN split clips ONLY.

    Raises ValueError if:
    - Any requested anchor clip is from validation, heldout, or lacks split=='train'.
    - Any anchor clip is not approved (human `reviewed` by default).
    - No valid embeddings exist for the approved TRAIN anchors.
    """
    by_name = {str(r["file_name"]): r for r in rows}
    decisions = decisions or {}

    if anchor_clip_ids is not None:
        if len(anchor_clip_ids) == 0:
            raise ValueError("anchor_clip_ids cannot be empty when explicitly provided")
        candidate_rows = []
        for clip_id in anchor_clip_ids:
            if clip_id not in by_name:
                raise ValueError(f"Requested speaker anchor clip not found in dataset: {clip_id}")
            candidate_rows.append(by_name[clip_id])
    else:
        candidate_rows = [r for r in rows if r.get("split") == "train"]

    approved_train_rows: List[Dict[str, object]] = []
    for row in candidate_rows:
        name = str(row["file_name"])
        split = row.get("split")
        if split != "train":
            raise ValueError(
                f"Speaker anchor clip {name!r} has split={split!r}; anchors MUST come from TRAIN split only (never validation or heldout)."
            )
        dec = decisions.get(name)
        is_ok = _row_passes_review(row, dec, allow_automatic=allow_automatic)
        if not is_ok:
            if anchor_clip_ids is not None:
                raise ValueError(
                    f"Requested speaker anchor clip {name!r} is not human-approved; approve clip before using as speaker anchor."
                )
            continue
        if name not in embeddings:
            if anchor_clip_ids is not None:
                raise ValueError(f"Requested speaker anchor clip {name!r} has no speaker embedding.")
            continue
        approved_train_rows.append(row)

    if not approved_train_rows:
        raise ValueError("No approved TRAIN clips with valid speaker embeddings available to build reference.")

    vectors = np.stack([_normalize_vector(embeddings[str(r["file_name"])]) for r in approved_train_rows], axis=0)
    if method == "mean":
        ref = np.mean(vectors, axis=0)
    else:
        ref = np.median(vectors, axis=0)
    ref = _normalize_vector(ref)

    sims = [float(np.dot(v, ref)) for v in vectors]
    anchor_ids = [str(r["file_name"]) for r in approved_train_rows]
    anchor_sources = sorted({str(r.get("source", "")) for r in approved_train_rows if r.get("source")})
    anchor_vectors = {str(r["file_name"]): vectors[i].tolist() for i, r in enumerate(approved_train_rows)}

    payload = {
        "source_split": "train",
        "human_approved_anchors_only": not allow_automatic,
        "rows": len(approved_train_rows),
        "anchor_count": len(approved_train_rows),
        "anchor_clip_ids": anchor_ids,
        "anchor_sources": anchor_sources,
        "method": (
            "coordinate median of normalized approved TRAIN x-vectors, unit normalized"
            if method != "mean"
            else "mean of normalized approved TRAIN x-vectors, unit normalized"
        ),
        "embedding_dim": int(ref.shape[0]),
        "anchor_self_similarity": {
            "min": round(min(sims), 4),
            "median": round(float(np.median(sims)), 4),
            "max": round(max(sims), 4),
        },
        "speaker_embedding": ref.tolist(),
        "anchor_embeddings": anchor_vectors,
    }
    canonical = json.dumps(
        {
            "source_split": payload["source_split"],
            "anchor_clip_ids": payload["anchor_clip_ids"],
            "speaker_embedding": payload["speaker_embedding"],
        },
        sort_keys=True,
    ).encode("utf-8")
    payload["speaker_anchor_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def cluster_speaker_embeddings(
    clip_ids: Sequence[str],
    embeddings: Dict[str, Sequence[float]],
    *,
    merge_cosine_threshold: float = 0.72,
) -> Dict[str, object]:
    """Pure-numpy cosine clustering per source to detect distinct speaker groups.

    Uses greedy centroid clustering followed by deterministic cluster ordering
    (cluster 0 = largest group). Never assumes all clips are the same speaker.
    """
    valid_ids = [cid for cid in clip_ids if cid in embeddings]
    if not valid_ids:
        return {"cluster_count": 0, "assignments": {}, "clusters": [], "distinct_speakers_suspected": False}

    vecs = {cid: _normalize_vector(embeddings[cid]) for cid in valid_ids}
    clusters: List[Dict[str, object]] = []

    for cid in valid_ids:
        v = vecs[cid]
        best_idx = -1
        best_sim = -2.0
        for idx, cl in enumerate(clusters):
            sim = float(np.dot(v, cl["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= merge_cosine_threshold:
            cl = clusters[best_idx]
            cl["members"].append(cid)
            cl["sum"] = cl["sum"] + v
            cl["centroid"] = _normalize_vector(cl["sum"])
        else:
            clusters.append({"members": [cid], "sum": v.copy(), "centroid": v.copy()})

    # Second pass: reassign each clip to closest final centroid for stability
    reassigned: List[List[str]] = [[] for _ in clusters]
    for cid in valid_ids:
        v = vecs[cid]
        best_idx = int(np.argmax([float(np.dot(v, cl["centroid"])) for cl in clusters]))
        reassigned[best_idx].append(cid)

    non_empty = []
    for members in reassigned:
        if not members:
            continue
        mat = np.stack([vecs[m] for m in members], axis=0)
        centroid = _normalize_vector(np.mean(mat, axis=0))
        non_empty.append({"members": members, "centroid": centroid})

    # Sort largest cluster first (deterministic tie-breaker on first member name)
    non_empty.sort(key=lambda c: (-len(c["members"]), c["members"][0]))

    assignments: Dict[str, int] = {}
    cluster_summaries: List[Dict[str, object]] = []
    for cid_num, cl in enumerate(non_empty):
        for m in cl["members"]:
            assignments[m] = cid_num
        mat = np.stack([vecs[m] for m in cl["members"]], axis=0)
        cohesion = float(np.mean(mat @ cl["centroid"]))
        cluster_summaries.append(
            {
                "cluster_id": cid_num,
                "size": len(cl["members"]),
                "cohesion_cosine": round(cohesion, 4),
                "sample_clips": cl["members"][:5],
            }
        )

    # Check whether secondary clusters are well-separated from primary cluster
    distinct_suspected = False
    if len(non_empty) >= 2:
        c0 = non_empty[0]["centroid"]
        for cl in non_empty[1:]:
            inter_sim = float(np.dot(c0, cl["centroid"]))
            if inter_sim < merge_cosine_threshold:
                distinct_suspected = True
                break

    return {
        "cluster_count": len(non_empty),
        "assignments": assignments,
        "clusters": cluster_summaries,
        "distinct_speakers_suspected": distinct_suspected,
    }


def verify_speakers(
    rows: Sequence[Dict[str, object]],
    embeddings: Dict[str, Sequence[float]],
    *,
    reference: Optional[Dict[str, object]] = None,
    mic_comparison: Optional[Dict[str, object]] = None,
    accept_threshold: float = 0.72,
    uncertain_threshold: float = 0.55,
    mic_shift_tolerance: float = 0.08,
    cluster_threshold: float = 0.72,
) -> Dict[str, object]:
    """Score per-clip speaker similarity, cluster per source, and flag review items.

    Design rules:
    - Never assumes all clips across the 3 MP3s are the same person.
    - Never auto-rejects a clip solely because of pitch difference (`offset_st`, `rise_st`, `fall_st`).
    - When two sources have distinct detected mic profiles (spectral/level differences),
      moderately lowered similarity is flagged as `speaker_uncertain` / `speaker_mic_shift_review`
      rather than assuming a different speaker.
    """
    ref_vec: Optional[np.ndarray] = None
    anchor_vecs: List[np.ndarray] = []
    anchor_sources: set = set()
    if reference is not None:
        if reference.get("source_split") != "train":
            raise ValueError("Speaker reference must be built strictly from TRAIN split.")
        ref_vec = _normalize_vector(reference["speaker_embedding"])
        anchor_sources = set(reference.get("anchor_sources") or [])
        for v in (reference.get("anchor_embeddings") or {}).values():
            anchor_vecs.append(_normalize_vector(v))
    if not anchor_vecs and ref_vec is not None:
        anchor_vecs = [ref_vec]

    # Identify sources known to have a distinct mic profile relative to anchor sources
    distinct_mic_sources: set = set()
    if mic_comparison and mic_comparison.get("pairwise"):
        for pair_info in mic_comparison["pairwise"].values():
            if pair_info.get("distinct_mic_profile_suspected"):
                pair_srcs = set(pair_info.get("sources") or [])
                if not anchor_sources or (pair_srcs & anchor_sources):
                    distinct_mic_sources.update(pair_srcs - anchor_sources)

    # Cluster clips independently within each source
    by_source: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_source.setdefault(str(row.get("source", "unknown")), []).append(row)

    source_clusters: Dict[str, Dict[str, object]] = {}
    for src, grp in sorted(by_source.items()):
        source_clusters[src] = cluster_speaker_embeddings(
            [str(r["file_name"]) for r in grp],
            embeddings,
            merge_cosine_threshold=cluster_threshold,
        )

    per_clip: Dict[str, Dict[str, object]] = {}
    counts = {
        "total": len(rows),
        "with_embedding": 0,
        "missing_embedding": 0,
        "matched": 0,
        "speaker_uncertain": 0,
        "speaker_other_suspected": 0,
        "speaker_mic_shift_review": 0,
        "pitch_variation_tolerated": 0,
    }

    for row in rows:
        cid = str(row["file_name"])
        src = str(row.get("source", "unknown"))
        cluster_id = source_clusters[src]["assignments"].get(cid)
        flags: List[str] = []

        if cid not in embeddings:
            counts["missing_embedding"] += 1
            flags.append("speaker_embedding_missing")
            per_clip[cid] = {
                "file_name": cid,
                "source": src,
                "speaker_similarity": None,
                "best_anchor_similarity": None,
                "speaker_cluster_id": cluster_id,
                "status": "embedding_missing",
                "flags": flags,
                "auto_rejected": False,
            }
            continue

        counts["with_embedding"] += 1
        vec = _normalize_vector(embeddings[cid])
        ref_sim = float(np.dot(vec, ref_vec)) if ref_vec is not None else None
        best_anchor_sim = max(float(np.dot(vec, av)) for av in anchor_vecs) if anchor_vecs else ref_sim
        effective_sim = max(ref_sim, best_anchor_sim) if (ref_sim is not None and best_anchor_sim is not None) else ref_sim

        # Inspect pitch & mic context so pitch changes / mic swaps are never misclassified as hard rejects
        quality = row.get("quality") or {}
        offset_st = abs(float(quality.get("offset_st") or 0.0))
        rise_st = abs(float(quality.get("rise_st") or 0.0))
        fall_st = abs(float(quality.get("fall_st") or 0.0))
        has_large_pitch_variation = max(offset_st, rise_st, fall_st) >= 3.0
        has_mic_shift = src in distinct_mic_sources

        eff_accept = accept_threshold - (mic_shift_tolerance if has_mic_shift else 0.0)
        eff_uncertain = uncertain_threshold - (mic_shift_tolerance if has_mic_shift else 0.0)

        status = "unreferenced_clustered_only"
        if effective_sim is not None:
            if effective_sim >= eff_accept:
                status = "consistent_with_train_anchor"
                counts["matched"] += 1
                if has_large_pitch_variation:
                    counts["pitch_variation_tolerated"] += 1
                if has_mic_shift and effective_sim < accept_threshold:
                    flags.append("speaker_mic_shift_review")
                    counts["speaker_mic_shift_review"] += 1
            elif effective_sim >= eff_uncertain:
                status = "speaker_uncertain"
                flags.append("speaker_uncertain")
                counts["speaker_uncertain"] += 1
                if has_mic_shift:
                    flags.append("speaker_mic_shift_review")
                    counts["speaker_mic_shift_review"] += 1
                if has_large_pitch_variation:
                    flags.append("pitch_shift_listen_not_identity_proof")
            else:
                # Very low speaker embedding similarity -> flag for human review (never auto-reject on pitch alone!)
                status = "speaker_other_suspected"
                flags.extend(["speaker_uncertain", "speaker_other_suspected"])
                counts["speaker_uncertain"] += 1
                counts["speaker_other_suspected"] += 1
                if has_mic_shift:
                    flags.append("speaker_mic_shift_review")
                    counts["speaker_mic_shift_review"] += 1
        elif source_clusters[src]["distinct_speakers_suspected"] and cluster_id not in (None, 0):
            status = "speaker_uncertain"
            flags.extend(["speaker_uncertain", "secondary_speaker_cluster_in_source"])
            counts["speaker_uncertain"] += 1

        per_clip[cid] = {
            "file_name": cid,
            "source": src,
            "speaker_similarity": round(ref_sim, 4) if ref_sim is not None else None,
            "best_anchor_similarity": round(best_anchor_sim, 4) if best_anchor_sim is not None else None,
            "effective_similarity": round(effective_sim, 4) if effective_sim is not None else None,
            "speaker_cluster_id": cluster_id,
            "distinct_mic_profile_applied": has_mic_shift,
            "large_pitch_variation_present": has_large_pitch_variation,
            "status": status,
            "flags": list(dict.fromkeys(flags)),
            "auto_rejected": False,
        }

    return {
        "counts": counts,
        "thresholds": {
            "accept_threshold": accept_threshold,
            "uncertain_threshold": uncertain_threshold,
            "mic_shift_tolerance": mic_shift_tolerance,
            "cluster_threshold": cluster_threshold,
        },
        "reference_summary": (
            {
                "source_split": reference["source_split"],
                "anchor_count": reference["anchor_count"],
                "anchor_clip_ids": reference["anchor_clip_ids"],
                "anchor_sources": reference["anchor_sources"],
                "speaker_anchor_sha256": reference.get("speaker_anchor_sha256"),
            }
            if reference
            else None
        ),
        "distinct_mic_sources": sorted(distinct_mic_sources),
        "source_clusters": source_clusters,
        "per_clip": per_clip,
        "policy_notes": [
            "Speaker similarity is a human-review signal, never sole proof of identity.",
            "Clips are NEVER rejected solely because of pitch variation.",
            "All three source recordings are analyzed independently without assuming a single speaker.",
            "Speaker reference anchors MUST come strictly from approved TRAIN split clips.",
        ],
    }


def extract_embeddings_for_clips(
    rows: Sequence[Dict[str, object]],
    *,
    embed_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    onnx_path: Optional[Path] = None,
    device: str = "cpu",
    existing_embeddings: Optional[Dict[str, Sequence[float]]] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, object]]:
    """Extract speaker embeddings using injected embed_fn or local OnnxSpeakerEncoder."""
    from audio_diagnostics import read_audio_segment

    embeddings: Dict[str, List[float]] = {
        k: [float(x) for x in v] for k, v in (existing_embeddings or {}).items()
    }
    meta: Dict[str, object] = {"extracted": 0, "reused": len(embeddings), "failed": {}, "encoder": None}

    if embed_fn is None:
        probe = probe_speaker_encoder(onnx_path)
        meta["encoder"] = probe
        if not probe["available"]:
            return embeddings, meta
        encoder = load_speaker_encoder(onnx_path, device=device)
        embed_fn = encoder.embed
    else:
        meta["encoder"] = {"available": True, "custom_embed_fn": True}

    for row in rows:
        cid = str(row["file_name"])
        if cid in embeddings:
            continue
        try:
            wav, sr = read_audio_segment(Path(row["audio_path"]), mono=True)
            vec = _normalize_vector(embed_fn(wav, sr))
            embeddings[cid] = vec.tolist()
            meta["extracted"] = int(meta["extracted"]) + 1
        except Exception as exc:
            meta["failed"][cid] = str(exc)
    return embeddings, meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Probe local ONNX speaker encoder or run speaker verification report.")
    ap.add_argument("--probe", action="store_true", help="Inspect local ONNX speaker encoder compatibility.")
    ap.add_argument("--onnx", type=Path, help="Explicit path to speaker_encoder.onnx.")
    ap.add_argument("--queue", type=Path, help="Path to queue.json.")
    ap.add_argument("--embeddings", type=Path, help="Path to speaker_embeddings.json.")
    ap.add_argument("--decisions", type=Path, help="Optional decisions.json for approved TRAIN anchor building.")
    ap.add_argument("--anchor-clips", nargs="*", help="Explicit approved TRAIN clip IDs to use as multi-anchor reference.")
    ap.add_argument("--output", type=Path, help="Optional output report JSON.")
    args = ap.parse_args(argv)

    probe_info = None
    if args.probe or not args.queue:
        probe_info = probe_speaker_encoder(args.onnx)
        if not args.queue:
            print(json.dumps(probe_info, ensure_ascii=False, indent=2))
            return

    rows = json.loads(args.queue.read_text(encoding="utf-8-sig"))
    # Queue rows written before prepare.py lack 'split'; derive deterministic 600s-block splits
    # (strictly excluding validation/heldout/20s-guard clips from TRAIN anchor eligibility).
    normalized_rows = [
        row if row.get("split") else {**row, "split": assign_source_block_split(row)}
        for row in rows
    ]
    emb = json.loads(args.embeddings.read_text(encoding="utf-8-sig")) if args.embeddings and args.embeddings.exists() else {}
    decisions = json.loads(args.decisions.read_text(encoding="utf-8-sig")) if args.decisions and args.decisions.exists() else {}
    ref = None
    if args.anchor_clips:
        ref = build_train_speaker_reference(normalized_rows, emb, decisions, anchor_clip_ids=args.anchor_clips)
    report = verify_speakers(normalized_rows, emb, reference=ref)
    if probe_info is not None:
        report["encoder_probe"] = probe_info
    if args.output:
        write_json(args.output, report)
    summary = {"counts": report["counts"]}
    if probe_info is not None:
        summary["encoder_probe"] = probe_info
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
