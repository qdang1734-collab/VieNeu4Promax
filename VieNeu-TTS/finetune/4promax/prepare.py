"""Build newly encoded, reviewed, source-block-separated train/validation/test data."""
import argparse
import re
from common import recording_paths
import collections
import json
import math
import time
from pathlib import Path

from common import BASE, BASE_REVISION, DATA, DATA_VERSION, PROJECT, REPO, audio_path, base_path, digest, fingerprint, machine_screened, reviewed, write_json


def select_rows(queue, decisions, automatic=False):
    selected, pending = [], []
    validation_blocks,heldout_blocks={8},{9}
    if automatic:
        policy=json.loads((DATA/"screening_policy.json").read_text())
        validation_blocks=set(policy.get("validation_block_modulo",[8]))
        heldout_blocks=set(policy.get("heldout_block_modulo",[9]))
        if validation_blocks & heldout_blocks or not (validation_blocks|heldout_blocks)<=set(range(10)):
            raise ValueError("Invalid or overlapping source-block split policy")
    for row in queue:
        decision = decisions.get(row["file_name"])
        if not (machine_screened(row, decision) if automatic else reviewed(row, decision)):
            pending.append(row["file_name"])
            continue
        path = audio_path(row)
        if digest(path) != row["audio_sha256"]:
            raise ValueError("Reviewed audio changed: " + row["file_name"])
        # Ten-minute blocks are assigned before filtering; a 20-second guard on
        # either boundary excludes neighboring sentences from different splits.
        block = int(row["start"] // 600)
        if row["start"] < block*600+20 or row["end"] > (block+1)*600-20:
            continue
        split = "heldout" if block % 10 in heldout_blocks else "validation" if block % 10 in validation_blocks else "train"
        selected.append({**row, "text": decision["corrected_text"].strip(), "split": split,
                         "source_block": f"{row['source']}:{block}"})
    # Text duplicates cannot be used across splits. Exclude all copies until a
    # reviewer resolves them, rather than allowing a favorable validation score.
    audio_counts = collections.Counter(r["audio_sha256"] for r in selected)
    counts = collections.Counter(re.sub(r"[\W_]+", "", r["text"].casefold()) for r in selected)
    selected = [r for r in selected if (not (DATA/"recordings.json").exists() or audio_counts[r["audio_sha256"]]==1) and counts[re.sub(r"[\W_]+", "", r["text"].casefold())] == 1]
    for source in {r["source"] for r in selected}:
        group = sorted([r for r in selected if r["source"] == source], key=lambda r:r["start"])
        for a,b in zip(group, group[1:]):
            if a["end"] > b["start"]:
                raise ValueError("Overlapping approved intervals require boundary review")
    return selected, pending


def require_ready(selected):
    for split, minimum in (("train",100),("validation",20),("heldout",20)):
        rows = [r for r in selected if r["split"] == split]
        if len(rows) < minimum:
            raise ValueError(f"{split}: {len(rows)} approved usable rows; need >= {minimum}")
        if {r["source"] for r in rows} != set(recording_paths()):
            raise ValueError(f"{split}: need reviewed examples from each selected recording")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="Encode only when review gate passes")
    ap.add_argument("--automatic-approximate",action="store_true")
    args = ap.parse_args()
    queue = json.loads((DATA / "queue.json").read_text())
    decision_path = DATA / "decisions.json"
    decisions = json.loads(decision_path.read_text()) if decision_path.exists() else {}
    if args.automatic_approximate:
        if not DATA_VERSION or not (DATA/"screening_policy.json").exists():
            raise ValueError("Automatic approximate data requires a separate version and recorded user authorization")
    selected, pending = select_rows(queue, decisions,automatic=args.automatic_approximate)
    if args.automatic_approximate:
        policy=json.loads((DATA/"screening_policy.json").read_text())
        for split,expected in policy.get("frozen_evaluation_rows",{}).items():
            actual=[{k:r[k] for k in ("file_name","text","source","start","end","audio_sha256")}
                    for r in selected if r["split"]==split]
            if sorted(actual,key=lambda r:r["file_name"])!=sorted(expected,key=lambda r:r["file_name"]):
                raise ValueError("Frozen evaluation data changed: "+split)
    status = {"approved_usable":len(selected), "pending":len(pending),
              "splits":dict(collections.Counter(r["split"] for r in selected)), "ready":False}
    if (DATA/"recordings.json").exists():
        coverage = {}
        for source in recording_paths():
            coverage[source] = {}
            for split in ("train","validation","heldout"):
                group = [r for r in selected if r["source"]==source and r["split"]==split]
                coverage[source][split] = dict(collections.Counter(
                    tag for r in group for tag in r["quality"].get("prosody", ["pitch_uncertain"])))
        status["prosody_by_source"] = coverage
        status["missing_train_examples"] = {
            source: sorted(set(("high","low","rise","fall"))-set(counts["train"]))
            for source,counts in coverage.items()}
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
    import soundfile as sf
    import pyarrow as pa
    import pyarrow.parquet as pq
    from vieneu import Vieneu
    from text_pipeline import phones_for_text, spoken_form
    tts = Vieneu(mode="v3turbo", backend="onnx", precision="fp32",
                 backbone_repo=base_path(), onnx_dir=str(Path(base_path()) / "onnx_update"))
    encoder = tts.engine._ensure_speaker_encoder()
    output = []
    cache_dir=DATA/"encoded_rows"
    cache_dir.mkdir(exist_ok=True)
    encoding_identity={"base_revision":BASE_REVISION,
        "text_pipeline_sha256":digest(REPO/"finetune/4promax/text_pipeline.py"),
        "codec_encoder_sha256":digest(tts.engine._codec_enc_path),
        "speaker_encoder_sha256":digest(Path(base_path())/"speaker_encoder.onnx")}
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(base_path(),subfolder="update",trust_remote_code=True)
    for i,row in enumerate(selected):
        path = audio_path(row)
        wav,sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if not 1 <= len(wav)/sr <= 20:
            raise ValueError("Duration changed after audit")
        phones = phones_for_text(row["text"])
        if not phones:
            raise ValueError("Empty phonemes: " + row["file_name"])
        cache=cache_dir/(row["file_name"]+".json")
        identity={**encoding_identity,"fingerprint":fingerprint(row)}
        if cache.exists():
            values=json.loads(cache.read_text())
            if values["identity"] != identity or values["phones"] != phones:
                raise ValueError("Encoded row cache changed; select a new version")
            codes=np.asarray(values["codes"],np.int64)
            emb=np.asarray(values["speaker_embedding"],np.float32)
        else:
            codes = np.asarray(tts.engine._encode_ref_wav(wav,sr), dtype=np.int64)
            emb = np.asarray(encoder.embed(wav,sr), dtype=np.float32)
        if codes.ndim != 2 or codes.shape[1] != 16 or not codes.size or codes.min()<0 or codes.max()>=1024:
            raise ValueError("Invalid codec targets: " + row["file_name"])
        if emb.shape != (192,) or not np.isfinite(emb).all():
            raise ValueError("Invalid speaker embedding")
        if len(tokenizer.encode(phones,add_special_tokens=False))+3+len(codes)+1 > 1024:
            raise ValueError("Sequence budget exceeded; recut naturally in a new release, never truncate EOS")
        if not cache.exists():
            write_json(cache,{"identity":identity,"phones":phones,"codes":codes.tolist(),
                              "speaker_embedding":emb.tolist()})
        output.append({**row,"spoken_text":spoken_form(row["text"]),"phones":phones,"codes":codes.tolist(),"speaker_embedding":emb.tolist()})
        if (i+1)%20 == 0:
            print(f"encoded reviewed rows {i+1}/{len(selected)}",flush=True)
    last = collections.Counter(r["codes"][-1][0] for r in output)
    if last.most_common(1)[0][1]/len(output) > .5:
        raise ValueError("Suspicious shared final codec frame; investigate issue #198 before training")
    release = {"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
               "review_mode":"automatic_approximate" if args.automatic_approximate else "human_reviewed",
               "human_clip_review":not args.automatic_approximate,"data_version":DATA_VERSION,
               "base":BASE,"base_revision":BASE_REVISION,"queue_sha256":digest(DATA/"queue.json"),
               "decisions_sha256":digest(decision_path),"files":{},"counts":status["splits"],
               "text_pipeline_sha256":digest(REPO/"finetune/4promax/text_pipeline.py"),
               "encoding":encoding_identity,
               "emotion_train_clips":sum(r["split"]=="train" and bool(r.get("emotion_tokens")) for r in output),
               "split_hours":{s:sum(r["duration"] for r in output if r["split"]==s)/3600
                              for s in ("train","validation","heldout")},
               "split_policy":"600s source blocks; split assignment fixed in screening policy for automatic data; manual validation=8, heldout=9 modulo 10; 20s guards"}
    if args.automatic_approximate:
        release["screening_policy_sha256"] = digest(DATA/"screening_policy.json")
    for split in ("train","validation","heldout"):
        path = DATA / (split+".parquet")
        if path.exists():
            raise ValueError("Refusing to overwrite encoded dataset: " + str(path))
        pq.write_table(pa.Table.from_pylist([r for r in output if r["split"]==split]),path)
        release["files"][path.name] = digest(path)
    write_json(DATA/"approved_manifest.json", selected)
    if args.automatic_approximate:
        policy=json.loads((DATA/"screening_policy.json").read_text())
        if policy.get("conditioning") == "fixed_train_speaker_anchor":
            anchor_path=DATA/"speaker_anchor.json"
            parent_anchor=policy.get("frozen_parent_anchor")
            train_vectors=np.asarray([r["speaker_embedding"] for r in output if r["split"]=="train"],np.float32)
            train_vectors /= np.maximum(np.linalg.norm(train_vectors,axis=1,keepdims=True),1e-9)
            if parent_anchor:
                source=Path(parent_anchor["path"]).resolve()
                if not source.is_relative_to((PROJECT/"4promax/data_versions").resolve()) or digest(source)!=parent_anchor["sha256"]:
                    raise ValueError("Frozen parent speaker anchor changed")
                values=json.loads(source.read_text())
                if values.get("source_split")!="train": raise ValueError("Parent anchor must be TRAIN-only")
                write_json(anchor_path,values)
            else:
                anchor=np.median(train_vectors,axis=0); anchor /= np.linalg.norm(anchor)
                write_json(anchor_path,{"source_split":"train","rows":len(train_vectors),
                                       "method":"coordinate median of normalized training x-vectors, unit normalized",
                                       "speaker_embedding":anchor.tolist()})
            release["conditioning"]="fixed_train_speaker_anchor"
            release["files"][anchor_path.name]=digest(anchor_path)
    write_json(DATA/"release.json", release)


if __name__ == "__main__":
    main()
