"""Create a proposed natural-boundary replacement without modifying a legacy clip."""
import argparse
import json
import math
import uuid
from pathlib import Path

from audio_diagnostics import (
    analyze_clip_audio,
    compute_acoustic_fingerprint,
    probe_audio_info,
    read_audio_segment,
    write_wav_pcm,
)
from common import DATA, PROJECT, digest, fingerprint, recording_paths, write_json


def recut(source, start, end, text, replaces, note, *, data_dir=None):
    base_data = Path(data_dir) if data_dir is not None else DATA
    sources = recording_paths(data_dir=base_data)
    if source not in sources:
        raise ValueError("Unknown recording")
    start = float(start)
    end = float(end)
    if not (1 <= end - start <= 20) or not str(text).strip() or not str(note).strip():
        raise ValueError("Need 1-20 seconds, exact proposed transcript and boundary rationale")
    path = Path(sources[source])
    info = probe_audio_info(path)
    duration_limit = float(info["duration_sec"])
    if not (0 <= start < end <= duration_limit + 1e-4):
        raise ValueError("Source interval out of range")
    queue_path = base_data / "queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8-sig"))
    if replaces and replaces not in {r["file_name"] for r in queue}:
        raise ValueError("Unknown replaced clip")

    name = "recut_" + uuid.uuid4().hex + ".wav"
    output = base_data / "raw_audio" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    wav, sr = read_audio_segment(path, start, min(end, duration_limit), mono=True)
    write_wav_pcm(output, wav, sr, subtype="PCM_24")

    from audit import audio_metrics

    q = audio_metrics(wav, sr)
    diag = analyze_clip_audio(wav, sr)
    q["noise_floor_db"] = diag["estimated"]["noise_floor_db"]
    q["speech_loudness_db"] = diag["estimated"]["speech_loudness_db"]
    q["level_range_db"] = diag["measured"]["intra_utterance_level_range_db"]

    prosody_tags = []
    if (base_data / "recordings.json").exists():
        try:
            from pitch import pitch_summary

            q.update(pitch_summary(wav, sr))
            pitch_report_path = base_data / "pitch_report.json"
            ref = None
            if pitch_report_path.exists():
                ref = (json.loads(pitch_report_path.read_text(encoding="utf-8-sig")).get(source) or {}).get("reference_hz")
            if ref and q.get("median_hz"):
                shift = 12 * math.log2(q["median_hz"] / ref)
                q["offset_st"] = float(shift)
                prosody_tags = ["low" if shift < -2 else "high" if shift > 2 else "middle"]
                if q.get("rise_st", 0) >= 3:
                    prosody_tags.append("rise")
                if q.get("fall_st", 0) <= -3:
                    prosody_tags.append("fall")
                if max(abs(shift), q.get("rise_st", 0), -q.get("fall_st", 0)) >= 7:
                    prosody_tags.append("listen_pitch_jump")
                q["prosody"] = prosody_tags
            else:
                prosody_tags = ["pitch_uncertain"]
                q["prosody"] = prosody_tags
        except Exception:
            prosody_tags = ["pitch_uncertain"]
            q["prosody"] = prosody_tags

    clean_text = str(text).strip()
    flags = ["recut_requires_new_listening_review", "speaker_embedding_missing"]
    for fl in list(diag["flags"]) + list(prosody_tags):
        if fl not in flags:
            flags.append(fl)

    hard_errors = list(diag["hard_errors"])
    if (q["rms"] < 0.002 or q["clipped_fraction"] > 0.005) and "silence_or_clipping" not in hard_errors:
        hard_errors.append("silence_or_clipping")

    row = {
        "file_name": name,
        "audio_path": str(output),
        "source": source,
        "start": start,
        "end": end,
        "original_start": start,
        "original_end": end,
        "duration": len(wav) / float(sr),
        "text": clean_text,
        "display_text": clean_text,
        "audio_sha256": digest(output),
        "sample_rate": int(sr),
        "channels": 1,
        "quality": q,
        "diagnostics": {
            "measured": diag["measured"],
            "estimated": diag["estimated"],
        },
        "acoustic_fingerprint": compute_acoustic_fingerprint(wav, sr),
        "scene_group": f"{source}:{int(start // 600)}",
        "prosody_tags": list(prosody_tags),
        "suggested_tags": list(prosody_tags),
        "tags_require_review": True,
        "flags": flags,
        "hard_errors": hard_errors,
        "review_status": "pending",
        "replaces": replaces,
        "boundary_rationale": str(note).strip(),
    }
    row["fingerprint"] = fingerprint(row)
    queue.append(row)
    write_json(queue_path, queue)

    corrections_path = base_data / "corrections.json"
    corrections = json.loads(corrections_path.read_text(encoding="utf-8-sig")) if corrections_path.exists() else []
    corrections.append(row)
    write_json(corrections_path, corrections)

    # Replacement proposals never approve themselves. The original stays intact,
    # but is excluded from training until the replacement is reviewed.
    if replaces:
        decisions_path = base_data / "decisions.json"
        decisions = json.loads(decisions_path.read_text(encoding="utf-8-sig")) if decisions_path.exists() else {}
        decisions[replaces] = {"decision": "superseded", "replacement": name, "note": str(note).strip()}
        write_json(decisions_path, decisions)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--replaces", default="")
    ap.add_argument("--note", required=True)
    args = ap.parse_args()
    print(recut(**vars(args)))
