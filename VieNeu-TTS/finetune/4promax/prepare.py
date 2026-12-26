"""Build newly encoded, reviewed, source-block-separated train/validation/test data."""
import argparse
import collections
import json
import math
import time
from pathlib import Path

from audio_diagnostics import acoustic_similarity
from common import (
    BASE,
    BASE_REVISION,
    DATA,
    DATA_VERSION,
    PROJECT,
    REPO,
    audio_path,
    base_path,
    compute_dataset_fingerprint,
    digest,
    fingerprint,
    machine_screened,
    normalize_text_key,
    pronunciation_dict_info,
    recording_paths,
    reviewed,
    write_json,
)
from speaker_verify import build_train_speaker_reference


def _is_real_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)


def _check_no_split_leakage(selected, *, check_audio_hash=True):
    """Verify strict zero-leakage across train, validation, and heldout splits."""
    split_blocks = collections.defaultdict(set)
    split_scenes = collections.defaultdict(set)
    split_texts = collections.defaultdict(set)
    split_audio = collections.defaultdict(set)
    split_dup_groups = collections.defaultdict(set)
    for row in selected:
        sp = row["split"]
        split_blocks[sp].add(row["source_block"])
        if row.get("scene_group"):
            split_scenes[sp].add(row["scene_group"])
        split_texts[sp].add(normalize_text_key(row["text"]))
        sha = row.get("audio_sha256")
        if sha and (check_audio_hash or _is_real_sha256(sha)):
            split_audio[sp].add(sha)
        if row.get("duplicate_group_id"):
            split_dup_groups[sp].add(row["duplicate_group_id"])

    splits = ("train", "validation", "heldout")
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            if split_blocks[a] & split_blocks[b]:
                raise ValueError(f"Source-block leakage between {a} and {b}")
            if split_scenes[a] & split_scenes[b]:
                raise ValueError(f"Scene-group leakage between {a} and {b}")
            if split_texts[a] & split_texts[b]:
                raise ValueError(f"Normalized transcript leakage between {a} and {b}")
            if split_dup_groups[a] & split_dup_groups[b]:
                raise ValueError(f"Duplicate-group leakage between {a} and {b}")
            if split_audio[a] & split_audio[b]:
                raise ValueError(f"Audio hash leakage between {a} and {b}")


def select_rows(queue, decisions, automatic=False, *, data_dir=None, acoustic_dup_threshold=0.94):
    base_data = Path(data_dir) if data_dir is not None else DATA
    selected, pending = [], []
    validation_blocks, heldout_blocks = {8}, {9}
    if automatic:
        policy = json.loads((base_data / "screening_policy.json").read_text(encoding="utf-8-sig"))
        validation_blocks = set(policy.get("validation_block_modulo", [8]))
        heldout_blocks = set(policy.get("heldout_block_modulo", [9]))
        if validation_blocks & heldout_blocks or not (validation_blocks | heldout_blocks) <= set(range(10)):
            raise ValueError("Invalid or overlapping source-block split policy")

    for row in queue:
        decision = decisions.get(row["file_name"])
        if not (machine_screened(row, decision) if automatic else reviewed(row, decision)):
            pending.append(row["file_name"])
            continue
        path = audio_path(row, data_dir=base_data)
        if digest(path) != row["audio_sha256"]:
            raise ValueError("Reviewed audio changed: " + row["file_name"])
        # Ten-minute blocks are assigned before filtering; a 20-second guard on
        # either boundary excludes neighboring sentences from different splits.
        block = int(row["start"] // 600)
        if row["start"] < block * 600 + 20 or row["end"] > (block + 1) * 600 - 20:
            continue
        split = (
            "heldout"
            if block % 10 in heldout_blocks
            else "validation"
            if block % 10 in validation_blocks
            else "train"
        )
        source_block = f"{row['source']}:{block}"
        selected.append(
            {
                **row,
                "original_text": row["text"],
                "reviewed_fingerprint": fingerprint(row),
                "text": decision["corrected_text"].strip(),
                "display_text": row.get("display_text") or decision["corrected_text"].strip(),
                "split": split,
                "source_block": source_block,
                "scene_group": row.get("scene_group") or source_block,
            }
        )

    # Anti-leakage duplicate suppression:
    # 1) Text duplicates cannot be used across splits or as repeated copies.
    # 2) Audio hash duplicates (when recordings.json exists or across splits) are excluded.
    # 3) Explicit cross-source/intra-source duplicate_group_id duplicates are excluded.
    # 4) Near-identical acoustic fingerprints across clips are excluded so repeated intros
    #    never leak across train/validation/heldout even if ASR text varies slightly.
    has_recordings_manifest = (base_data / "recordings.json").exists()
    audio_counts = collections.Counter(r["audio_sha256"] for r in selected)
    audio_splits = collections.defaultdict(set)
    for r in selected:
        audio_splits[r["audio_sha256"]].add(r["split"])
    text_counts = collections.Counter(normalize_text_key(r["text"]) for r in selected)
    dup_group_counts = collections.Counter(
        r["duplicate_group_id"] for r in selected if r.get("duplicate_group_id")
    )
    scene_splits = collections.defaultdict(set)
    for r in selected:
        scene_splits[r["scene_group"]].add(r["split"])

    # Pairwise acoustic fingerprint check for clips that carry acoustic_fingerprint
    acoustic_excluded = set()
    fp_rows = [r for r in selected if isinstance(r.get("acoustic_fingerprint"), dict) and r["acoustic_fingerprint"].get("vector")]
    for i in range(len(fp_rows)):
        ra = fp_rows[i]
        fa = ra["acoustic_fingerprint"]
        da = float(ra.get("duration") or (ra["end"] - ra["start"]))
        for j in range(i + 1, len(fp_rows)):
            rb = fp_rows[j]
            db = float(rb.get("duration") or (rb["end"] - rb["start"]))
            if da > 0 and db > 0:
                ratio = min(da, db) / max(da, db)
                if ratio < 0.80:
                    continue
            sim = acoustic_similarity(fa, rb["acoustic_fingerprint"])
            if sim >= acoustic_dup_threshold:
                acoustic_excluded.add(ra["file_name"])
                acoustic_excluded.add(rb["file_name"])

    filtered = []
    for r in selected:
        sha = r["audio_sha256"]
        enforce_audio_sha = has_recordings_manifest or _is_real_sha256(sha)
        if text_counts[normalize_text_key(r["text"])] != 1:
            continue
        if enforce_audio_sha and audio_counts[sha] != 1:
            continue
        if enforce_audio_sha and len(audio_splits[sha]) > 1:
            continue
        if r.get("duplicate_group_id") and dup_group_counts[r["duplicate_group_id"]] > 1:
            continue
        if len(scene_splits[r["scene_group"]]) > 1:
            continue
        if r["file_name"] in acoustic_excluded:
            continue
        filtered.append(r)
    selected = filtered

    for source in {r["source"] for r in selected}:
        group = sorted([r for r in selected if r["source"] == source], key=lambda r: r["start"])
        for a, b in zip(group, group[1:]):
            if a["end"] > b["start"]:
                raise ValueError("Overlapping approved intervals require boundary review")

    _check_no_split_leakage(selected, check_audio_hash=has_recordings_manifest)
    return selected, pending


def require_ready(
    selected,
    *,
    min_train=100,
    min_validation=20,
    min_heldout=20,
    expected_sources=None,
    data_dir=None,
):
    targets = set(expected_sources) if expected_sources is not None else set(recording_paths(data_dir=data_dir))
    for split, minimum in (("train", min_train), ("validation", min_validation), ("heldout", min_heldout)):
        rows = [r for r in selected if r["split"] == split]
        if len(rows) < minimum:
            raise ValueError(f"{split}: {len(rows)} approved usable rows; need >= {minimum}")
        if targets and {r["source"] for r in rows} != targets:
            raise ValueError(f"{split}: need reviewed examples from each selected recording")


def verify_approval_gate(queue, decisions, *, automatic=False, data_dir=None, min_train=100, min_validation=20, min_heldout=20):
    """Evaluate readiness without building; never auto-approves clips."""
    selected, pending = select_rows(queue, decisions, automatic=automatic, data_dir=data_dir)
    status = {
        "approved_usable": len(selected),
        "pending": len(pending),
        "splits": dict(collections.Counter(r["split"] for r in selected)),
        "ready": False,
        "human_review_required": not automatic,
    }
    try:
        require_ready(
            selected,
            min_train=min_train,
            min_validation=min_validation,
            min_heldout=min_heldout,
            data_dir=data_dir,
        )
        status["ready"] = True
    except ValueError as e:
        status["blocker"] = str(e)
    return selected, pending, status


def build_train_anchor_for_selected(
    queue,
    selected,
    embeddings,
    decisions,
    *,
    anchor_clip_ids=None,
    allow_automatic=False,
):
    """Build TRAIN-only speaker anchor validating against original unmutated queue rows."""
    queue_by_name = {r["file_name"]: r for r in queue}
    anchor_rows = []
    for row in selected:
        orig = queue_by_name.get(row["file_name"])
        if orig is not None:
            anchor_rows.append({**orig, "split": row["split"]})
        else:
            anchor_rows.append(row)
    return build_train_speaker_reference(
        anchor_rows,
        embeddings,
        decisions,
        anchor_clip_ids=anchor_clip_ids,
        allow_automatic=allow_automatic,
    )


def build_release_metadata(
    *,
    data_dir,
    output_rows,
    counts,
    decision_path,
    encoding_identity,
    files_digests,
    automatic=False,
    data_version=DATA_VERSION,
    pronunciation_dict_path=None,
    anchor_info=None,
):
    """Create canonical release.json dict including dataset_fingerprint & pronunciation_dict_fingerprint."""
    base_data = Path(data_dir)
    dict_info = pronunciation_dict_info(path=pronunciation_dict_path)
    release = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "review_mode": "automatic_approximate" if automatic else "human_reviewed",
        "human_clip_review": not automatic,
        "data_version": data_version,
        "base": BASE,
        "base_revision": BASE_REVISION,
        "queue_sha256": digest(base_data / "queue.json"),
        "decisions_sha256": digest(decision_path),
        "files": dict(files_digests),
        "counts": dict(counts),
        "text_pipeline_sha256": digest(REPO / "finetune/4promax/text_pipeline.py"),
        "pronunciation_dict_path": dict_info.get("path"),
        "pronunciation_dict_fingerprint": dict_info.get("pronunciation_dict_fingerprint"),
        "pronunciation_dict_version": dict_info.get("pronunciation_dict_version"),
        "encoding": encoding_identity,
        "emotion_train_clips": sum(r["split"] == "train" and bool(r.get("emotion_tokens")) for r in output_rows),
        "split_hours": {
            s: sum(float(r["duration"]) for r in output_rows if r["split"] == s) / 3600.0
            for s in ("train", "validation", "heldout")
        },
        "split_policy": "600s source blocks; split assignment fixed in screening policy for automatic data; manual validation=8, heldout=9 modulo 10; 20s guards; strict cross-split duplicate/scene anti-leakage",
    }
    if automatic and (base_data / "screening_policy.json").exists():
        release["screening_policy_sha256"] = digest(base_data / "screening_policy.json")
    if anchor_info is not None:
        release["conditioning"] = "fixed_train_speaker_anchor"
        release["speaker_anchor_fingerprint"] = anchor_info.get("speaker_anchor_sha256")
        release["speaker_anchor_clips"] = anchor_info.get("anchor_clip_ids")
    release["dataset_fingerprint"] = compute_dataset_fingerprint(release)
    return release


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="Encode only when review gate passes")
    ap.add_argument("--automatic-approximate", action="store_true")
    ap.add_argument(
        "--anchor-clips",
        nargs="*",
        default=None,
        help="Optional list of human-approved TRAIN clip filenames to form fixed speaker anchor",
    )
    ap.add_argument(
        "--pronunciation-dict",
        type=Path,
        default=None,
        help="Optional pronunciation dictionary JSON path (defaults to V4_PRONUNCIATION or 4promax/pronunciation_dict.json)",
    )
    args = ap.parse_args()
    queue = json.loads((DATA / "queue.json").read_text(encoding="utf-8-sig"))
    decision_path = DATA / "decisions.json"
    decisions = json.loads(decision_path.read_text(encoding="utf-8-sig")) if decision_path.exists() else {}
    if args.automatic_approximate:
        if not DATA_VERSION or not (DATA / "screening_policy.json").exists():
            raise ValueError("Automatic approximate data requires a separate version and recorded user authorization")
    selected, pending = select_rows(queue, decisions, automatic=args.automatic_approximate)
    if args.automatic_approximate:
        policy = json.loads((DATA / "screening_policy.json").read_text(encoding="utf-8-sig"))
        for split, expected in policy.get("frozen_evaluation_rows", {}).items():
            actual = [
                {k: r[k] for k in ("file_name", "text", "source", "start", "end", "audio_sha256")}
                for r in selected
                if r["split"] == split
            ]
            if sorted(actual, key=lambda r: r["file_name"]) != sorted(expected, key=lambda r: r["file_name"]):
                raise ValueError("Frozen evaluation data changed: " + split)

    dict_info = pronunciation_dict_info(path=args.pronunciation_dict)
    status = {
        "approved_usable": len(selected),
        "pending": len(pending),
        "splits": dict(collections.Counter(r["split"] for r in selected)),
        "pronunciation_dict_fingerprint": dict_info.get("pronunciation_dict_fingerprint"),
        "pronunciation_dict_version": dict_info.get("pronunciation_dict_version"),
        "ready": False,
    }
    if (DATA / "recordings.json").exists():
        coverage = {}
        for source in recording_paths():
            coverage[source] = {}
            for split in ("train", "validation", "heldout"):
                group = [r for r in selected if r["source"] == source and r["split"] == split]
                coverage[source][split] = dict(
                    collections.Counter(
                        tag for r in group for tag in r.get("quality", {}).get("prosody", ["pitch_uncertain"])
                    )
                )
        status["prosody_by_source"] = coverage
        status["missing_train_examples"] = {
            source: sorted(set(("high", "low", "rise", "fall")) - set(counts["train"]))
            for source, counts in coverage.items()
        }
    try:
        require_ready(selected)
        status["ready"] = True
    except ValueError as e:
        status["blocker"] = str(e)
    write_json(DATA / "gate_status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    if not args.build:
        return
    if not status["ready"]:
        raise SystemExit("DATA REVIEW GATE CLOSED: " + status["blocker"])
    if (DATA / "release.json").exists():
        raise SystemExit("Release already exists. Archive it under a new version before rebuilding.")

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from transformers import AutoTokenizer
    from vieneu import Vieneu
    from text_pipeline import phones_for_text, spoken_form

    tts = Vieneu(
        mode="v3turbo",
        backend="onnx",
        precision="fp32",
        backbone_repo=base_path(),
        onnx_dir=str(Path(base_path()) / "onnx_update"),
    )
    encoder = tts.engine._ensure_speaker_encoder()
    output = []
    cache_dir = DATA / "encoded_rows"
    cache_dir.mkdir(exist_ok=True)
    encoding_identity = {
        "base_revision": BASE_REVISION,
        "text_pipeline_sha256": digest(REPO / "finetune/4promax/text_pipeline.py"),
        "pronunciation_dict_fingerprint": dict_info.get("pronunciation_dict_fingerprint"),
        "codec_encoder_sha256": digest(tts.engine._codec_enc_path),
        "speaker_encoder_sha256": digest(Path(base_path()) / "speaker_encoder.onnx"),
    }
    tokenizer = AutoTokenizer.from_pretrained(base_path(), subfolder="update", trust_remote_code=True)
    for i, row in enumerate(selected):
        path = audio_path(row)
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if not 1 <= len(wav) / sr <= 20:
            raise ValueError("Duration changed after audit")
        try:
            phones = phones_for_text(row["text"], dict_path=args.pronunciation_dict)
        except TypeError:
            phones = phones_for_text(row["text"])
        if not phones:
            raise ValueError("Empty phonemes: " + row["file_name"])
        cache = cache_dir / (row["file_name"] + ".json")
        identity = {**encoding_identity, "fingerprint": fingerprint(row)}
        if cache.exists():
            values = json.loads(cache.read_text(encoding="utf-8-sig"))
            if values["identity"] != identity or values["phones"] != phones:
                raise ValueError("Encoded row cache changed; select a new version")
            codes = np.asarray(values["codes"], np.int64)
            emb = np.asarray(values["speaker_embedding"], np.float32)
        else:
            codes = np.asarray(tts.engine._encode_ref_wav(wav, sr), dtype=np.int64)
            emb = np.asarray(encoder.embed(wav, sr), dtype=np.float32)
        if codes.ndim != 2 or codes.shape[1] != 16 or not codes.size or codes.min() < 0 or codes.max() >= 1024:
            raise ValueError("Invalid codec targets: " + row["file_name"])
        if emb.shape != (192,) or not np.isfinite(emb).all():
            raise ValueError("Invalid speaker embedding")
        if len(tokenizer.encode(phones, add_special_tokens=False)) + 3 + len(codes) + 1 > 1024:
            raise ValueError("Sequence budget exceeded; recut naturally in a new release, never truncate EOS")
        if not cache.exists():
            write_json(
                cache,
                {
                    "identity": identity,
                    "phones": phones,
                    "codes": codes.tolist(),
                    "speaker_embedding": emb.tolist(),
                },
            )
        try:
            spoken = spoken_form(row["text"], dict_path=args.pronunciation_dict)
        except TypeError:
            spoken = spoken_form(row["text"])
        output.append(
            {
                **row,
                "display_text": row.get("display_text") or row["text"],
                "spoken_text": spoken,
                "phones": phones,
                "codes": codes.tolist(),
                "speaker_embedding": emb.tolist(),
            }
        )
        if (i + 1) % 20 == 0:
            print(f"encoded reviewed rows {i + 1}/{len(selected)}", flush=True)

    last = collections.Counter(r["codes"][-1][0] for r in output)
    if last.most_common(1)[0][1] / len(output) > 0.5:
        raise ValueError("Suspicious shared final codec frame; investigate issue #198 before training")

    files_digests = {}
    for split in ("train", "validation", "heldout"):
        path = DATA / (split + ".parquet")
        if path.exists():
            raise ValueError("Refusing to overwrite encoded dataset: " + str(path))
        pq.write_table(pa.Table.from_pylist([r for r in output if r["split"] == split]), path)
        files_digests[path.name] = digest(path)
    write_json(DATA / "approved_manifest.json", selected)

    anchor_info = None
    build_anchor = bool(args.anchor_clips)
    parent_anchor = None
    if args.automatic_approximate:
        policy = json.loads((DATA / "screening_policy.json").read_text(encoding="utf-8-sig"))
        if policy.get("conditioning") == "fixed_train_speaker_anchor":
            build_anchor = True
            parent_anchor = policy.get("frozen_parent_anchor")

    if build_anchor:
        anchor_path = DATA / "speaker_anchor.json"
        if parent_anchor:
            source = Path(parent_anchor["path"]).resolve()
            if not source.is_relative_to((PROJECT / "4promax/data_versions").resolve()) or digest(source) != parent_anchor["sha256"]:
                raise ValueError("Frozen parent speaker anchor changed")
            values = json.loads(source.read_text(encoding="utf-8-sig"))
            if values.get("source_split") != "train":
                raise ValueError("Parent anchor must be TRAIN-only")
            write_json(anchor_path, values)
            anchor_info = values
        else:
            emb_map = {r["file_name"]: r["speaker_embedding"] for r in output}
            anchor_info = build_train_anchor_for_selected(
                queue,
                selected,
                emb_map,
                decisions,
                anchor_clip_ids=args.anchor_clips,
                allow_automatic=args.automatic_approximate,
            )
            write_json(anchor_path, anchor_info)
        files_digests[anchor_path.name] = digest(anchor_path)

    release = build_release_metadata(
        data_dir=DATA,
        output_rows=output,
        counts=status["splits"],
        decision_path=decision_path,
        encoding_identity=encoding_identity,
        files_digests=files_digests,
        automatic=args.automatic_approximate,
        data_version=DATA_VERSION,
        pronunciation_dict_path=args.pronunciation_dict,
        anchor_info=anchor_info,
    )
    write_json(DATA / "release.json", release)


if __name__ == "__main__":
    main()
