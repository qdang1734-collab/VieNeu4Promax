"""Recover natural subclips from failed full-v4 clips; never relax its release gate."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from audit import audio_metrics
from common import DATA, DATA_VERSION, HOME, PROJECT, digest, fingerprint, write_json
from full_data import EMOTION, lexical_evidence, natural_spans, repair_in_context
from machine_data import PROMPT, tokens


PARENT=HOME/"data_versions/full-v4"


def consensus(expected, recognized, parent_words, check, legacy):
    failures=[]
    if not expected or expected != recognized: failures.append("parent_subclip_words_disagree")
    if not parent_words or min(w["probability"] for w in parent_words)<.20:
        failures.append("parent_word_uncertain")
    if check["mean_word_probability"]<.93 or check["min_word_probability"]<.20:
        failures.append("subclip_word_uncertain")
    if legacy["matching_fraction"]<.80:
        failures.append("legacy_disagreement")
    return failures


def accept(row):
    return {"fingerprint":fingerprint(row),"decision":"machine_accept",
        "review_mode":"automatic_approximate","human_clip_review":False,
        "speaker_source_confirmed_by_user":True,"asr_agreement_passed":True,
        "audio_screen_passed":True,"boundary_screen_passed":True,"corrected_text":row["text"]}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-clips",type=int,help="Diagnostic only; never releases data")
    args=ap.parse_args()
    if args.max_clips is not None and args.max_clips<1: raise ValueError("Positive max-clips required")
    if DATA_VERSION!="full-v6": raise ValueError("Recovery requires isolated full-v6")
    if (DATA/"release.json").exists(): raise ValueError("Release is frozen")
    DATA.mkdir(parents=True,exist_ok=True)
    parent_policy=PARENT/"screening_policy.json"
    policy={**json.loads(parent_policy.read_text()),"builder_revision":6,
        "parent_data_version":"full-v4","parent_policy_sha256":digest(parent_policy),
        "recovery":"Retain hash-verified v4 accepted clips; split failed clips at timed-word gaps with measured pauses; exact parent/subclip word consensus and new ASR mean>=.93/min>=.20; legacy matching>=.80",
        "limitations":["Automatic approximate labels, not human ground truth",
            "Parent and subclip ASR use the same recognizer with different audio views, not independent models",
            "Natural boundary and speaker/audio checks are screening signals, not listening approval"]}
    policy_path=DATA/"screening_policy.json"
    if policy_path.exists() and json.loads(policy_path.read_text())!=policy:
        raise ValueError("Recovery policy changed; select new version")
    write_json(policy_path,policy); policy_sha=digest(policy_path)
    audit=json.loads((HOME/"data/audit.json").read_text())
    for source,info in audit["sources"].items():
        if digest(PROJECT/"raw"/source)!=info["sha256"]: raise ValueError("Source changed")
    audio_dir=DATA/"raw_audio"; audio_dir.mkdir(exist_ok=True)
    cache_dir=DATA/"recovery_cache"; cache_dir.mkdir(exist_ok=True)
    selected=[]; decisions={}; pending=[]
    for block_path in sorted((PARENT/"processed_blocks").glob("*.json")):
        block=json.loads(block_path.read_text())
        if block["policy_sha256"]!=digest(parent_policy): raise ValueError("Parent policy changed")
        for old in block["accepted_rows"]:
            src=Path(old["audio_path"])
            if src.parent.resolve()!=(PARENT/"raw_audio").resolve() or digest(src)!=old["audio_sha256"]:
                raise ValueError("Parent audio changed")
            dst=audio_dir/old["file_name"]
            if not dst.exists(): shutil.copyfile(src,dst)
            if digest(dst)!=old["audio_sha256"]: raise ValueError("Recovery audio collision")
            row={**old,"audio_path":str(dst),"parent_data_version":"full-v4"}
            selected.append(row); decisions[row["file_name"]]=accept(row)
    old_pending=json.loads((PARENT/"pending_review.json").read_text())
    candidates=[r for r in old_pending if r.get("reasons")==["recut_asr_edges_or_words_need_listening"]]
    pending.extend(r for r in old_pending if r not in candidates)
    source_rows=json.loads((HOME/"data/queue.json").read_text())
    from faster_whisper import WhisperModel
    whisper=WhisperModel("large-v3",device="cuda",compute_type="int8_float16",cpu_threads=4,
        download_root=str(PROJECT/"models/asr"))

    def transcribe(wav,sr,path,audio_sha):
        if path.exists():
            value=json.loads(path.read_text())
            if value["audio_sha256"]!=audio_sha or value["policy_sha256"]!=policy_sha:
                raise ValueError("Recovery ASR cache changed")
            return value
        segments,_=whisper.transcribe(soxr.resample(wav,sr,16000),language="vi",beam_size=5,
            word_timestamps=True,condition_on_previous_text=False,vad_filter=False,initial_prompt=PROMPT)
        parts=list(segments)
        words=[{"word":w.word,"start":float(w.start),"end":float(w.end),
            "probability":float(w.probability),"logprob":float(p.avg_logprob),
            "no_speech_prob":float(p.no_speech_prob),"compression_ratio":float(p.compression_ratio)}
            for p in parts for w in (p.words or [])]
        value={"audio_sha256":audio_sha,"policy_sha256":policy_sha,"words":words,
            "text":" ".join(p.text.strip() for p in parts),
            "mean_word_probability":float(np.mean([w["probability"] for w in words])) if words else 0,
            "min_word_probability":min((w["probability"] for w in words),default=0)}
        write_json(path,value); return value

    started=time.monotonic(); recovered=0
    for index,parent in enumerate(candidates):
        if args.max_clips is not None and index>=args.max_clips: break
        done_path=cache_dir/(parent["file_name"]+"-done.json")
        if done_path.exists():
            done=json.loads(done_path.read_text())
            if done["policy_sha256"]!=policy_sha or done["parent_audio_sha256"]!=parent["audio_sha256"]:
                raise ValueError("Recovery completed cache changed")
            for row in done["accepted"]:
                if digest(row["audio_path"])!=row["audio_sha256"]: raise ValueError("Recovered audio changed")
        else:
            parent_path=Path(parent["audio_path"])
            if parent_path.parent.resolve()!=(PARENT/"raw_audio").resolve() or digest(parent_path)!=parent["audio_sha256"]:
                raise ValueError("Pending parent audio changed")
            wav,sr=sf.read(parent_path,dtype="float32")
            check=transcribe(wav,sr,cache_dir/(parent["file_name"]+"-parent.json"),parent["audio_sha256"])
            hop=round(sr*.01)
            env=np.sqrt(np.mean(wav[:len(wav)//hop*hop].reshape(-1,hop)**2,axis=1))
            words=check["words"]
            if any(not 0<=w["start"]<=w["end"]<=len(wav)/sr+.1 for w in words):
                raise ValueError("Invalid recovery word timestamps")
            spans,unresolved=natural_spans(words,env,len(wav)/sr)
            approved=[]; unresolved_rows=[]
            for subindex,span in enumerate(spans):
                start=parent["start"]+span["start"]; end=parent["start"]+span["end"]
                legacy_text=" ".join(r["text"] for r in source_rows if r["source"]==parent["source"]
                    and r["end"]>start-1 and r["start"]<end+1)
                expected_text,edits=repair_in_context(span["text"],legacy_text)
                clip=wav[round(span["start"]*sr):round(span["end"]*sr)]
                quality=audio_metrics(clip,sr)
                if not 1<=len(clip)/sr<=20 or quality["rms"]<.002 or quality["clipped_fraction"]>.005:
                    unresolved_rows.append({"start":start,"end":end,"reason":"recovery_audio_gate"}); continue
                name=Path(parent["file_name"]).stem+f"_repair{subindex:03d}.flac"
                path=audio_dir/name
                if not path.exists(): sf.write(path,clip,sr,subtype="PCM_24")
                else:
                    stored,stored_sr=sf.read(path,dtype="float32")
                    if stored_sr!=sr or stored.shape!=clip.shape or not np.allclose(stored,clip,atol=1.3e-7,rtol=0):
                        raise ValueError("Refusing to overwrite repaired audio")
                clip_sha=digest(path)
                fresh=transcribe(clip,sr,cache_dir/(name+"-clip.json"),clip_sha)
                text,new_edits=repair_in_context(fresh["text"],legacy_text)
                evidence=lexical_evidence(text,legacy_text)
                failures=consensus(tokens(expected_text),tokens(text),span["words"],fresh,evidence)
                if any(w["logprob"]<-.85 or w["no_speech_prob"]>.3 or w["compression_ratio"]>2.6 for w in span["words"]):
                    failures.append("parent_asr_segment_uncertain")
                if failures:
                    unresolved_rows.append({"start":start,"end":end,"text":text,"audio_path":str(path),
                        "reasons":failures,"source":parent["source"]}); continue
                # Shorter excerpts require a new speaker check; parent identity
                # screening cannot silently certify an arbitrarily short crop.
                from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
                if not hasattr(transcribe,"encoder"):
                    import onnxruntime as ort
                    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
                    transcribe.encoder=OnnxSpeakerEncoder(str(PROJECT/"model/speaker_encoder.onnx"),sess_options=options)
                    vectors=np.asarray(list(json.loads((HOME/"data/speaker_embeddings.json").read_text()).values()),np.float32)
                    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
                    transcribe.center=np.median(vectors,axis=0); transcribe.center/=np.linalg.norm(transcribe.center)
                embedding=np.asarray(transcribe.encoder.embed(clip,sr),np.float32)
                similarity=float(embedding/np.linalg.norm(embedding)@transcribe.center)
                investigation=None
                if similarity<audit["speaker_threshold"]:
                    parent_embedding=np.asarray(transcribe.encoder.embed(wav,sr),np.float32)
                    context_similarity=float(parent_embedding/np.linalg.norm(parent_embedding)@transcribe.center)
                    investigation={"clip_similarity":similarity,"parent_similarity":context_similarity,
                        "source_identity":"Same source speaker confirmed by user; investigate, not automatic identity rejection"}
                    if context_similarity<audit["speaker_threshold"]:
                        unresolved_rows.append({"start":start,"end":end,"source":parent["source"],
                            "reason":"unresolved_speaker_or_quality_outlier_listen","speaker_investigation":investigation}); continue
                row={**parent,"file_name":name,"audio_path":str(path),"audio_sha256":clip_sha,
                    "start":start,"end":end,"duration":len(clip)/sr,"text":text,"quality":quality,
                    "word_timing_evidence":span["words"],"speaker_similarity":similarity,
                    "speaker_investigation":investigation,"recut_asr_check":fresh,
                    "transcript_edits":edits+new_edits,"flags":[],"hard_errors":[],"emotion_tokens":EMOTION.findall(text),
                    "elongation_candidates":[],"human_clip_review":False,
                    "recovery_evidence":{"parent_file":parent["file_name"],"parent_audio_sha256":parent["audio_sha256"],
                        "parent_text":expected_text,"legacy_evidence":evidence,"exact_subclip_consensus":True}}
                row.pop("reasons",None); approved.append(row)
            done={"policy_sha256":policy_sha,"parent_audio_sha256":parent["audio_sha256"],
                "accepted":approved,"remaining":[{**parent,"recovery_unresolved":unresolved,
                    "recovery_failed_subclips":unresolved_rows,"recovered_intervals":[[r["start"],r["end"]] for r in approved]}]
                    if unresolved or unresolved_rows or not approved else []}
            write_json(done_path,done)
        selected.extend(done["accepted"]); recovered+=len(done["accepted"])
        for row in done["accepted"]: decisions[row["file_name"]]=accept(row)
        pending.extend(done["remaining"])
        progress={"stage":"targeted_transcript_recovery","data_version":DATA_VERSION,"run":"full-v6-r32-acoustic",
            "clips_done":index+1,"clips_total":len(candidates),"accepted_clips":len(selected),
            "recovered_clips":recovered,"usable_hours":sum(r["duration"] for r in selected)/3600,
            "review_mode":"automatic_approximate","updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        write_json(HOME/"pipeline_status.json",progress)
        if (index+1)%20==0: print(json.dumps({**progress,"elapsed_sec":time.monotonic()-started}),flush=True)
    report={"accepted_clips":len(selected),"recovered_clips":recovered,"usable_hours":sum(r["duration"] for r in selected)/3600,
        "pending_segments":len(pending),"sources":{s:{"hours":sum(r["duration"] for r in selected if r["source"]==s)/3600}
        for s in audit["sources"]},"human_clip_review":False,"review_mode":"automatic_approximate"}
    report["diagnostic_only"]=args.max_clips is not None
    report["ready_for_encoding"]=args.max_clips is None and report["usable_hours"]>=6 and all(v["hours"]>=audit["sources"][s]["clip_hours"]*.65 for s,v in report["sources"].items())
    write_json(DATA/"pending_review.json",pending); write_json(DATA/"recovery_report.json",report)
    write_json(DATA/"screened_candidates.json",selected)
    if report["ready_for_encoding"]:
        write_json(DATA/"queue.json",selected); write_json(DATA/"decisions.json",decisions)
        write_json(HOME/"pipeline_status.json",{"stage":"data_ready","data_version":DATA_VERSION,**report})
    else:
        write_json(HOME/"pipeline_status.json",{"stage":"recovery_diagnostic_complete" if args.max_clips else "needs_data_review","data_version":DATA_VERSION,**report})
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
