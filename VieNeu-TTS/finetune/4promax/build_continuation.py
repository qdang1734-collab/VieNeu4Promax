"""Freeze old data plus rechecked new TRAIN clips, preserving evaluation and voice anchor."""
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from audit import audio_metrics
from common import DATA, DATA_VERSION, HOME, PROJECT, digest, fingerprint, write_json
from full_data import EMOTION
from full_review import rows, source_audio, validate_interval
from recover_data import accept


def main():
    repaired=DATA_VERSION=="repair-v3-train"
    if DATA_VERSION not in ("continue-v1","repair-v3-train"): raise ValueError("Use an isolated continuation version")
    if (DATA/"queue.json").exists(): raise ValueError("Continuation snapshot is already frozen")
    if repaired:
        screen=json.loads((HOME/"remaining_repair_status.json").read_text())
        if screen["stage"]!="repair_screening_complete" or screen["diagnostic_only"] or screen["items_done"]!=screen["items_total"]:
            raise ValueError("Repair screening is not complete")
    else:
        screen=json.loads((HOME/"screening_status.json").read_text())
        if screen["stage"]!="ready_for_listener_review" or screen["clips_done"]!=screen["clips_total"]:
            raise ValueError("Screening is not complete")
    parent_version="continue-v1" if repaired else "interim-v6"
    parent=HOME/"data_versions"/parent_version
    release=json.loads((parent/"release.json").read_text())
    for name,sha in release["files"].items():
        if digest(parent/name)!=sha: raise ValueError("Parent release changed")
    original=json.loads((parent/"approved_manifest.json").read_text())
    import pyarrow.parquet as pq
    immutable={}
    fields=("file_name","text","source","start","end","audio_sha256","split")
    for split in ("train","validation","heldout"):
        for batch in pq.ParquetFile(parent/(split+".parquet")).iter_batches(batch_size=20):
            for row in batch.to_pylist(): immutable[row["file_name"]]={k:row[k] for k in fields}
    if {r["file_name"]:{k:r[k] for k in fields} for r in original}!=immutable:
        raise ValueError("Parent manifest differs from frozen parquet")
    audit=json.loads((HOME/"data/audit.json").read_text())
    for source,info in audit["sources"].items():
        if digest(PROJECT/"raw"/source)!=info["sha256"]: raise ValueError("Source changed")
    folder=DATA/"raw_audio"; folder.mkdir(parents=True,exist_ok=True)
    selected=[]
    for old in original:
        src=Path(old["audio_path"]).resolve()
        if src.parent!=(parent/"raw_audio").resolve() or digest(src)!=old["audio_sha256"]:
            raise ValueError("Parent clip changed")
        dst=folder/old["file_name"]
        if not dst.exists(): shutil.copyfile(src,dst)
        if digest(dst)!=old["audio_sha256"]: raise ValueError("Snapshot collision")
        selected.append({**old,"audio_path":str(dst)})
    from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
    import onnxruntime as ort
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    encoder=OnnxSpeakerEncoder(str(PROJECT/"model/speaker_encoder.onnx"),sess_options=options)
    vectors=np.asarray(list(json.loads((HOME/"data/speaker_embeddings.json").read_text()).values()),np.float32)
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
    center=np.median(vectors,axis=0); center/=np.linalg.norm(center)
    seen={" ".join(r["text"].casefold().split()) for r in selected}
    pending_sha=digest(HOME/"data_versions/full-v6/pending_review.json")
    rejected=[]; additions=[]
    repair_path=HOME/"data_versions/repair-v3/recovered_candidates.json"
    incoming=json.loads(repair_path.read_text()) if repaired else rows()
    if repaired:
        if digest(repair_path)!=screen["candidate_manifest_sha256"] or len(incoming)!=screen["recovered_clips"]:
            raise ValueError("Completed repair candidate manifest changed")
        repair_policy=json.loads((repair_path.parent/"repair_policy.json").read_text())
        if repair_policy["parent_release_sha256"]!=digest(parent/"release.json") or repair_policy["pending_sha256"]!=pending_sha:
            raise ValueError("Repair provenance changed")
    for original_row in incoming:
        row={**original_row,"review_id":Path(original_row["file_name"]).stem} if repaired else original_row
        proposal_path=repair_path if repaired else HOME/"data_versions/full-v6/context_screening"/(row["review_id"]+".json")
        if not proposal_path.exists(): raise ValueError("Missing screening proposal")
        proposal={"pending_sha256":pending_sha,"category":"consensus_candidates","proposed_text":row["text"]} if repaired else json.loads(proposal_path.read_text())
        if proposal["pending_sha256"]!=pending_sha: raise ValueError("Proposal provenance changed")
        if proposal["category"]!="consensus_candidates": continue
        if int(row["start"]//600)%10 in (8,9):
            rejected.append({"id":row["review_id"],"reason":"frozen_evaluation_block"}); continue
        text=proposal["proposed_text"].strip(); key=" ".join(text.casefold().split())
        if not text or key in seen:
            rejected.append({"id":row["review_id"],"reason":"duplicate_text"}); continue
        try: validate_interval(row["source"],row["start"],row["end"],selected)
        except ValueError as error:
            rejected.append({"id":row["review_id"],"reason":str(error)}); continue
        wav,sr=source_audio(row["source"],row["start"],row["end"])
        if repaired:
            source_clip=Path(row["audio_path"]).resolve()
            if source_clip.parent!=(repair_path.parent/"raw_audio").resolve() or digest(source_clip)!=row["audio_sha256"]:
                raise ValueError("Repaired candidate audio changed")
            stored,stored_sr=sf.read(source_clip,dtype="float32")
            if stored_sr!=sr or abs(len(stored)-len(wav))>1:
                raise ValueError("Repaired candidate no longer matches source")
            length=min(len(stored),len(wav))
            if not np.allclose(stored[:length],wav[:length],atol=1.3e-7,rtol=0):
                raise ValueError("Repaired candidate shifted from source interval")
        quality=audio_metrics(wav,sr)
        if quality["rms"]<.002 or quality["clipped_fraction"]>.005 or quality["lead_s"]<.02 or quality["tail_s"]<.02:
            rejected.append({"id":row["review_id"],"reason":"audio_or_boundary_screen"}); continue
        embedding=np.asarray(encoder.embed(wav,sr),np.float32)
        similarity=float(embedding/np.linalg.norm(embedding)@center)
        investigation=None
        if similarity<audit["speaker_threshold"]:
            duration=audit["sources"][row["source"]]["duration"]
            context,_=source_audio(row["source"],max(0,row["start"]-4),min(duration,row["end"]+4))
            emb=np.asarray(encoder.embed(context,sr),np.float32)
            context_similarity=float(emb/np.linalg.norm(emb)@center)
            investigation={"clip_similarity":similarity,"context_similarity":context_similarity,
                "source_identity":"Same speaker confirmed by user; investigate rather than identity rejection"}
            if context_similarity<audit["speaker_threshold"]:
                rejected.append({"id":row["review_id"],"reason":"outlier_needs_listening","investigation":investigation}); continue
        name="next_"+row["review_id"]+".flac"; dst=folder/name
        if not dst.exists(): sf.write(dst,wav,sr,subtype="PCM_24")
        else:
            stored,stored_sr=sf.read(dst,dtype="float32")
            if stored_sr!=sr or stored.shape!=wav.shape or not np.allclose(stored,wav,atol=1.3e-7,rtol=0):
                raise ValueError("New clip collision")
        added={"file_name":name,"source":row["source"],"start":row["start"],"end":row["end"],
            "text":text,"duration":len(wav)/sr,"audio_path":str(dst),"audio_sha256":digest(dst),
            "sample_rate":sr,"channels":1,"quality":quality,"speaker_similarity":similarity,
            "speaker_investigation":investigation,"emotion_tokens":EMOTION.findall(text),"flags":[],"hard_errors":[],
            "human_clip_review":False,"screening_proposal_sha256":digest(proposal_path)}
        selected.append(added); additions.append(added); seen.add(key)
    report={"parent_clips":len(original),"new_train_clips":len(additions),
        "new_hours":sum(r["duration"] for r in additions)/3600,"excluded":rejected,
        "validation_and_heldout_frozen":True,"ready":len(additions)>=20,"human_clip_review":False}
    write_json(DATA/"continuation_data_report.json",report)
    if not report["ready"]: raise ValueError("Fewer than 20 new screened TRAIN clips; review before continuation")
    policy=json.loads((parent/"screening_policy.json").read_text())
    policy.update(user_authorization="User requested immediate continuation after parallel screening; retain prior training value",
        initialization="Warm-start "+parent_version+"-r32-acoustic best adapter, not fresh base training",
        additions="Only completed clip/context consensus plus repeated audio, boundary and speaker screening; no needs-listening clips",
        parent_release_sha256=digest(parent/"release.json"),new_training_clips=len(additions),
        frozen_parent_anchor={"path":str(parent/"speaker_anchor.json"),"sha256":digest(parent/"speaker_anchor.json")},
        frozen_evaluation_counts={k:release["counts"][k] for k in ("validation","heldout")},
        frozen_evaluation_rows={s:[{k:r[k] for k in ("file_name","text","source","start","end","audio_sha256")}
            for r in original if r["split"]==s] for s in ("validation","heldout")})
    write_json(DATA/"screening_policy.json",policy)
    write_json(DATA/"decisions.json",{r["file_name"]:accept(r) for r in selected})
    # Reuse codec targets only from hash-verified frozen parquet, not mutable caches.
    targets={r["file_name"]:r for r in selected}
    for split in ("train","validation","heldout"):
        for batch in pq.ParquetFile(parent/(split+".parquet")).iter_batches(batch_size=20):
            for old in batch.to_pylist():
                new=targets[old["file_name"]]
                write_json(DATA/"encoded_rows"/(new["file_name"]+".json"),
                    {"identity":{**release["encoding"],"fingerprint":fingerprint(new)},"phones":old["phones"],
                     "codes":old["codes"],"speaker_embedding":old["speaker_embedding"]})
    write_json(DATA/"queue.json",selected)
    print(json.dumps({k:v for k,v in report.items() if k!="excluded"},indent=2),flush=True)


if __name__=="__main__":
    main()
