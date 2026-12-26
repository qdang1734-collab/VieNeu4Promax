"""Create a proposed natural-boundary replacement without modifying a legacy clip."""
import argparse
import json
import uuid

import soundfile as sf

from common import recording_paths, DATA, PROJECT, digest, fingerprint, write_json


def recut(source, start, end, text, replaces, note):
    if source not in recording_paths():
        raise ValueError("Unknown recording")
    if not (1 <= end-start <= 20) or not text.strip() or not note.strip():
        raise ValueError("Need 1-20 seconds, exact proposed transcript and boundary rationale")
    path = recording_paths()[source]
    info = sf.info(path)
    if not 0 <= start < end <= info.duration:
        raise ValueError("Source interval out of range")
    queue = json.loads((DATA/"queue.json").read_text())
    if replaces and replaces not in {r["file_name"] for r in queue}:
        raise ValueError("Unknown replaced clip")
    name = "recut_"+uuid.uuid4().hex+".wav"
    output = DATA/"raw_audio"/name
    output.parent.mkdir(parents=True,exist_ok=True)
    with sf.SoundFile(path) as f:
        f.seek(round(start*info.samplerate))
        wav = f.read(round((end-start)*info.samplerate),dtype="float32",always_2d=True)
    sf.write(output,wav,info.samplerate,subtype="PCM_24")
    from audit import audio_metrics
    q = audio_metrics(wav, info.samplerate)
    if (DATA/"recordings.json").exists():
        from pitch import pitch_summary
        q.update(pitch_summary(wav.mean(axis=1),info.samplerate))
        ref = json.loads((DATA/"pitch_report.json").read_text())[source]["reference_hz"]
        if ref and q.get("median_hz"):
            import math
            shift = 12*math.log2(q["median_hz"]/ref)
            q["prosody"] = ["low" if shift < -2 else "high" if shift > 2 else "middle"]
            if q["rise_st"] >= 3: q["prosody"].append("rise")
            if q["fall_st"] <= -3: q["prosody"].append("fall")
            if max(abs(shift),q["rise_st"],-q["fall_st"]) >= 7:
                q["prosody"].append("listen_pitch_jump")
    row = {"file_name":name,"audio_path":str(output),"source":source,"start":start,"end":end,
           "duration":len(wav)/info.samplerate,"text":text.strip(),"audio_sha256":digest(output),
           "sample_rate":info.samplerate,"channels":info.channels,"quality":q,
           "flags":["recut_requires_new_listening_review","speaker_embedding_missing"],
           "hard_errors":[],"review_status":"pending","replaces":replaces,"boundary_rationale":note}
    row["flags"].extend(q.get("prosody", []))
    if q["rms"] < .002 or q["clipped_fraction"] > .005:
        row["hard_errors"].append("silence_or_clipping")
    row["fingerprint"] = fingerprint(row)
    queue.append(row)
    write_json(DATA/"queue.json",queue)
    corrections_path = DATA/"corrections.json"
    corrections = json.loads(corrections_path.read_text()) if corrections_path.exists() else []
    corrections.append(row)
    write_json(corrections_path,corrections)
    # Replacement proposals never approve themselves. The original stays intact,
    # but is excluded from training until the replacement is reviewed.
    if replaces:
        decisions_path = DATA/"decisions.json"
        decisions = json.loads(decisions_path.read_text()) if decisions_path.exists() else {}
        decisions[replaces] = {"decision":"superseded","replacement":name,"note":note}
        write_json(decisions_path,decisions)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",required=True)
    ap.add_argument("--start",type=float,required=True)
    ap.add_argument("--end",type=float,required=True)
    ap.add_argument("--text",required=True)
    ap.add_argument("--replaces",default="")
    ap.add_argument("--note",required=True)
    args = ap.parse_args()
    print(recut(**vars(args)))
