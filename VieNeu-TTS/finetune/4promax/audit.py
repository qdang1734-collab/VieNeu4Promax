"""Read-only legacy audit; writes reports and review queue only under 4promax."""
import argparse
import collections
import json
import math
import subprocess
import time

import numpy as np

from common import DATA, HOME, PROJECT, REPO, digest, fingerprint, read_metadata, write_json


def audio_metrics(wav, sr):
    x = np.asarray(wav, dtype=np.float32)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError("Empty/nonfinite waveform")
    hop = max(1, int(sr * 0.01))
    env = np.sqrt(np.mean(mono[: len(mono) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    active = np.flatnonzero(env > max(0.002, float(env.max()) * 0.03))
    return {
        "rms": float(np.sqrt(np.mean(mono ** 2))),
        "peak": float(np.max(np.abs(mono))),
        "clipped_fraction": float(np.mean(np.abs(x) >= 0.999)),
        "lead_s": float(active[0] * 0.01) if len(active) else len(mono) / sr,
        "tail_s": float((len(env) - active[-1] - 1) * 0.01) if len(active) else 0.0,
        "edge_start_rms": float(np.sqrt(np.mean(mono[: hop * 3] ** 2))),
        "edge_end_rms": float(np.sqrt(np.mean(mono[-hop * 3 :] ** 2))),
        "silence_fraction": float(np.mean(env < 0.002)),
    }


def full_audio_diagnostics(wav, sr):
    """Return full measured-vs-estimated diagnostics alongside legacy metrics."""
    from audio_diagnostics import analyze_clip_audio

    return analyze_clip_audio(wav, sr)


def main():
    import pyarrow.parquet as pq
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--complete-embeddings", action="store_true")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    records = json.loads((PROJECT / "dataset/manifest.json").read_text())
    encoded = pq.read_table(PROJECT / "dataset/train.parquet").to_pylist()
    embeddings = {r["file_name"]: r["speaker_embedding"] for r in encoded}
    cached = DATA / "speaker_embeddings.json"
    if cached.exists():
        embeddings.update(json.loads(cached.read_text()))
    encoder = None
    if args.complete_embeddings:
        from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        encoder = OnnxSpeakerEncoder(str(PROJECT / "model/speaker_encoder.onnx"), sess_options=options)
    report = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transcripts_verified": False,
        "sources": {},
        "flags": {},
        "limitations": [
            "ASR is not ground truth",
            "Music/noise/reverb require listening",
            "Speaker cosine is a review signal, not identity proof",
            "Existing embeddings are diagnostic only; rebuild training codes after review",
        ],
    }
    source_info = {}
    for path in sorted((PROJECT / "raw").glob("*")):
        info = sf.info(path)
        source_info[path.name] = {
            "duration": info.duration,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
    names = collections.Counter(r["file_name"] for r in records)
    seen_text = collections.Counter(" ".join(r["text"].casefold().split()) for r in records)
    queue = []
    for i, original in enumerate(records):
        row = dict(original)
        flags, hard = [], []
        name = row["file_name"]
        path = (PROJECT / "dataset/raw_audio" / name).resolve()
        if path.parent != (PROJECT / "dataset/raw_audio").resolve():
            hard.append("unsafe_path")
        if names[name] > 1:
            hard.append("duplicate_filename")
        if row["source"] not in source_info:
            hard.append("missing_source")
        elif not (0 <= row["start"] < row["end"] <= source_info[row["source"]]["duration"] + 0.001):
            hard.append("invalid_source_interval")
        try:
            if hard:
                raise ValueError("Invalid provenance")
            info = sf.info(path)
            row.update(
                duration=info.duration,
                sample_rate=info.samplerate,
                channels=info.channels,
                audio_sha256=digest(path),
            )
            if not 1 <= info.duration <= 20:
                hard.append("duration_outside_1_20")
            if abs(info.duration - (row["end"] - row["start"])) > 0.05:
                hard.append("source_duration_mismatch")
            wav, sr = sf.read(path, dtype="float32", always_2d=True)
            row["quality"] = q = audio_metrics(wav, sr)
            row["diagnostics"] = full_audio_diagnostics(wav, sr)
            if q["rms"] < 0.002 or q["clipped_fraction"] > 0.005:
                hard.append("silence_or_clipping")
            if q["silence_fraction"] > 0.3:
                flags.append("long_silence")
            if q["edge_start_rms"] > max(0.01, q["rms"] * 0.3):
                flags.append("possible_cut_start")
            if q["edge_end_rms"] > max(0.01, q["rms"] * 0.3):
                flags.append("possible_cut_end")
            if encoder and name not in embeddings:
                embeddings[name] = encoder.embed(wav.mean(axis=1), sr).tolist()
        except Exception as e:
            hard.append("audio_read_error:" + str(e))
        text = row["text"].strip()
        if not text:
            hard.append("empty_transcript")
        if text and text.rstrip('\"\u201d\u2019)').endswith((".", "?", "!", "\u2026")) is False:
            flags.append("unfinished_sentence")
        if row.get("confidence", 1) < 0.92:
            flags.append("low_asr_confidence")
        if any(ch.isdigit() for ch in text):
            flags.append("numbers_require_listening")
        if any(ch.isascii() and ch.isalpha() and ch.isupper() for ch in text[1:]):
            flags.append("proper_names_require_listening")
        if "|" in text:
            flags.append("literal_pipe")
        if seen_text[" ".join(text.casefold().split())] > 1:
            flags.append("duplicate_text")
        row.update(flags=flags, hard_errors=hard, review_status="pending")
        queue.append(row)
        if (i + 1) % 500 == 0:
            print(f"audited {i + 1}/{len(records)}", flush=True)
            if encoder:
                write_json(cached, embeddings)
    valid = {
        k: np.asarray(v, np.float32)
        for k, v in embeddings.items()
        if len(v) == 192 and np.isfinite(v).all() and np.linalg.norm(v) > 0
    }
    vectors = np.stack([v / np.linalg.norm(v) for v in valid.values()])
    center = np.median(vectors, axis=0)
    center /= np.linalg.norm(center)
    sims = {k: float(v / np.linalg.norm(v) @ center) for k, v in valid.items()}
    scores = np.array([sims[r["file_name"]] for r in queue if r["file_name"] in sims])
    threshold = float(np.median(scores) - max(0.08, 3 * 1.4826 * np.median(np.abs(scores - np.median(scores)))))
    for row in queue:
        row["speaker_similarity"] = sims.get(row["file_name"])
        if row["speaker_similarity"] is None:
            row["flags"].append("speaker_embedding_missing")
        elif row["speaker_similarity"] < threshold:
            row["flags"].append("speaker_outlier_investigate")
            row["flags"].append("speaker_uncertain")
        row["fingerprint"] = fingerprint(row)
    # Flag overlapping provenance explicitly, including existing held-out/train crossings.
    for source in source_info:
        group = sorted((r for r in queue if r["source"] == source), key=lambda r: r["start"])
        previous = None
        for row in group:
            if previous and row["start"] < previous["end"]:
                row["flags"].append("source_overlap")
                previous["flags"].append("source_overlap")
            if previous is None or row["end"] > previous["end"]:
                previous = row
        report["sources"][source] = {
            **source_info[source],
            "clips": len(group),
            "clip_hours": sum(r["duration"] for r in group) / 3600,
            "legacy_heldout": sum(bool(r.get("heldout")) for r in group),
        }
    flags = collections.Counter(f for r in queue for f in set(r["flags"]))
    report.update(
        clips=len(queue),
        hours=sum(r["duration"] for r in queue) / 3600,
        flags=dict(flags),
        hard_errors=dict(collections.Counter(f for r in queue for f in r["hard_errors"])),
        speaker_threshold=threshold,
        speaker_embeddings=len(scores),
        duration_range=[min(r["duration"] for r in queue), max(r["duration"] for r in queue)],
        legacy_parquet_rows=len(encoded),
        legacy_rejected=len(json.loads((PROJECT / "dataset/rejected.json").read_text())),
    )
    metadata = read_metadata(PROJECT / "dataset/metadata.csv")
    expected = {r["file_name"]: r["text"] for r in records if not r.get("heldout")}
    report["metadata_mismatches"] = [r["file_name"] for r in metadata if expected.get(r["file_name"]) != r["text"]]
    by_name = {r["file_name"]: r for r in records}
    report["parquet_sources"] = dict(
        collections.Counter(by_name.get(r["file_name"], {}).get("source", "UNKNOWN") for r in encoded)
    )
    report["parquet_manifest_mismatches"] = [
        r["file_name"] for r in encoded if by_name.get(r["file_name"], {}).get("text") != r["text"]
    ]
    report["heldout_in_legacy_parquet"] = sum(bool(by_name.get(r["file_name"], {}).get("heldout")) for r in encoded)
    report["legacy_codec_shape_errors"] = sum(
        not r["codes"] or any(len(frame) != 16 for frame in r["codes"]) for r in encoded
    )
    report["legacy_codec_last_cb0"] = dict(collections.Counter(r["codes"][-1][0] for r in encoded if r["codes"]))
    report["legacy_review_decisions"] = "review_100.csv is not imported as approval; explicit four checks required"
    corrections = DATA / "corrections.json"
    if corrections.exists():
        queue.extend(json.loads(corrections.read_text()))
    write_json(DATA / "audit.json", report)
    write_json(DATA / "queue.json", queue)
    write_json(cached, embeddings)
    protected = [
        REPO / "finetune/train_lora.py",
        REPO / "src/vieneu_utils/core_utils.py",
        REPO / "src/vieneu_utils/core_utils.py.bak-edgefade",
        PROJECT / "web_ui.py",
    ]
    protected += [
        p
        for folder in (PROJECT / "model", PROJECT / "training/full/best_adapter")
        for p in folder.rglob("*")
        if p.is_file()
    ]
    baseline = HOME / "legacy_checksums.json"
    if not baseline.exists():
        write_json(baseline, {str(p): digest(p) for p in protected})
        diff = subprocess.check_output(["git", "-C", str(REPO), "diff"], text=True)
        (HOME / "legacy_uncommitted.patch").write_text(diff, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "legacy_codec_last_cb0"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
