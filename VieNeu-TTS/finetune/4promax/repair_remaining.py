"""Recut untrained spans into shorter natural utterances with two-view ASR screening."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from audit import audio_metrics
from common import HOME, PROJECT, digest, write_json
from full_data import EMOTION, natural_spans, repair_in_context
from full_review import rows, source_audio, validate_interval
from machine_data import PROMPT, tokens

OUTPUT=HOME/"data_versions/repair-v3"


def unused_intervals(source,start,end,accepted):
    pieces=[]
    for block in range(int(start//600),int(end//600)+1):
        if block%10 in (8,9): continue
        lo=max(start,block*600+20); hi=min(end,(block+1)*600-20)
        if hi<=lo: continue
        cursor=lo
        for row in sorted((r for r in accepted if r["source"]==source and r["end"]>lo and r["start"]<hi),key=lambda r:r["start"]):
            if row["start"]>cursor and min(row["start"],hi)-cursor>=1:
                pieces.append((cursor,min(row["start"],hi)))
            cursor=max(cursor,row["end"])
        if hi-cursor>=1: pieces.append((cursor,hi))
    return pieces


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-items",type=int,help="Diagnostic only, never releases training data")
    args=ap.parse_args()
    if args.max_items is not None and args.max_items<1: raise ValueError("Positive max-items required")
    parent=HOME/"data_versions/continue-v1"
    release=json.loads((parent/"release.json").read_text())
    for name,sha in release["files"].items():
        if digest(parent/name)!=sha: raise ValueError("Parent release changed")
    import pyarrow.parquet as pq
    accepted=[]
    for split in ("train","validation","heldout"):
        for batch in pq.ParquetFile(parent/(split+".parquet")).iter_batches(batch_size=20):
            accepted.extend({k:r[k] for k in ("file_name","source","start","end","text")} for r in batch.to_pylist())
    pending=HOME/"data_versions/full-v6/pending_review.json"
    audit=json.loads((HOME/"data/audit.json").read_text())
    policy={"revision":2,"parent_release_sha256":digest(parent/"release.json"),"pending_sha256":digest(pending),
        "sources":{s:v["sha256"] for s,v in audit["sources"].items()},"max_clip_sec":10,
        "same_speaker_source_confirmed_by_user":True,"review_mode":"automatic_approximate","human_clip_review":False,
        "natural_sentence_min_sec":1,"context_boundary_extension_sec":3,
        "filters":"Fixed TRAIN blocks only, 20s split guards, no overlap with prior data; measured natural pauses; exact context/subclip words; both means>=.93 and minima>=.20; audio and speaker/context recheck",
        "limitations":["ASR is approximate, not ground truth","Same recognizer with different audio views",
            "Speaker/energy/boundary screening does not replace listening","No unreviewed word corrections or invented emotion labels"]}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    policy_path=OUTPUT/"repair_policy.json"
    if policy_path.exists() and json.loads(policy_path.read_text())!=policy: raise ValueError("Repair policy changed")
    write_json(policy_path,policy); policy_sha=digest(policy_path)
    for source,info in audit["sources"].items():
        if digest(PROJECT/"raw"/source)!=info["sha256"]: raise ValueError("Source changed")
    candidates=[]; skipped=[]
    for row in rows():
        proposal_path=HOME/"data_versions/full-v6/context_screening"/(row["review_id"]+".json")
        proposal=json.loads(proposal_path.read_text())
        if proposal["category"]=="consensus_candidates": continue
        intervals=unused_intervals(row["source"],row["start"],row["end"],accepted)
        if not intervals:
            skipped.append({"review_id":row["review_id"],"reason":"evaluation_guard_overlap_or_too_short"})
        for index,(start,end) in enumerate(intervals):
            if end-start>60:
                skipped.append({"review_id":row["review_id"],"reason":"long_span_requires_manual_natural_boundary"}); continue
            candidates.append({**row,"start":start,"end":end,"item_id":row["review_id"]+f"-{index}"})
    candidates.sort(key=lambda r:(not bool(EMOTION.search(r.get("text",r.get("parent_text","")))),r["end"]-r["start"],r["source"],r["start"]))
    unique={ (r["source"],r["start"],r["end"]):r for r in candidates }
    candidates=list(unique.values())
    write_json(OUTPUT/"skipped_intervals.json",skipped)
    from faster_whisper import WhisperModel
    from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
    import onnxruntime as ort
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    encoder=OnnxSpeakerEncoder(str(PROJECT/"model/speaker_encoder.onnx"),sess_options=options)
    vectors=np.asarray(list(json.loads((HOME/"data/speaker_embeddings.json").read_text()).values()),np.float32)
    vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
    center=np.median(vectors,axis=0); center/=np.linalg.norm(center)
    whisper=WhisperModel("large-v3",device="cuda",compute_type="int8_float16",cpu_threads=2,
        download_root=str(PROJECT/"models/asr"))
    legacy=json.loads((HOME/"data/queue.json").read_text())
    cache=OUTPUT/"cache"; cache.mkdir(exist_ok=True)
    audio_dir=OUTPUT/"raw_audio"; audio_dir.mkdir(exist_ok=True)

    def transcribe(wav,sr,path,identity):
        if path.exists():
            value=json.loads(path.read_text())
            if value["identity"]!=identity or value["policy_sha256"]!=policy_sha: raise ValueError("Repair cache changed")
            return value
        segments,_=whisper.transcribe(soxr.resample(wav,sr,16000),language="vi",beam_size=5,
            word_timestamps=True,condition_on_previous_text=False,vad_filter=False,initial_prompt=PROMPT)
        parts=list(segments)
        words=[{"word":w.word,"start":float(w.start),"end":float(w.end),"probability":float(w.probability),
                "logprob":float(p.avg_logprob),"no_speech_prob":float(p.no_speech_prob),"compression_ratio":float(p.compression_ratio)}
               for p in parts for w in (p.words or [])]
        value={"words":words,"identity":identity,"policy_sha256":policy_sha}
        write_json(path,value); return value

    selected=[]; unresolved=[]; processed=0; seen={" ".join(r["text"].casefold().split()) for r in accepted}
    for item in candidates:
        if args.max_items is not None and processed>=args.max_items: break
        done_path=cache/(item["item_id"]+"-done.json")
        if done_path.exists():
            done=json.loads(done_path.read_text())
            if done["policy_sha256"]!=policy_sha: raise ValueError("Repair completed cache changed")
            for row in done["accepted"]:
                if digest(row["audio_path"])!=row["audio_sha256"]: raise ValueError("Repaired audio changed")
        else:
            duration=audit["sources"][item["source"]]["duration"]
            start=max(0,item["start"]-3); end=min(duration,item["end"]+3)
            context,sr=source_audio(item["source"],start,end)
            identity={"source":item["source"],"start":start,"end":end,"source_sha256":policy["sources"][item["source"]]}
            result=transcribe(context,sr,cache/(item["item_id"]+"-context.json"),identity)
            words=result["words"]
            if any(not 0<=w["start"]<=w["end"]<=len(context)/sr+.1 for w in words): raise ValueError("Invalid word timing")
            hop=round(sr*.01); env=np.sqrt(np.mean(context[:len(context)//hop*hop].reshape(-1,hop)**2,axis=1))
            spans,leftovers=natural_spans(words,env,len(context)/sr,max_duration=10,min_sentence_duration=1)
            recovered=[]; failures=[]
            for index,span in enumerate(spans):
                # Match source_audio's sample rounding exactly, including
                # contexts that start at fractional native sample positions.
                lo=(round(start*sr)+round(span["start"]*sr))/sr
                hi=(round(start*sr)+round(span["end"]*sr))/sr
                if hi<=item["start"] or lo>=item["end"]: continue
                try: validate_interval(item["source"],lo,hi,accepted+selected+recovered)
                except ValueError as error:
                    failures.append({"start":lo,"end":hi,"reason":str(error)}); continue
                probabilities=[w["probability"] for w in span["words"]]
                if min(probabilities)<.20 or np.mean(probabilities)<.93 or any(w["logprob"]<-.85 or w["no_speech_prob"]>.3 or w["compression_ratio"]>2.6 for w in span["words"]):
                    failures.append({"start":lo,"end":hi,"text":span["text"],"reason":"uncertain_context_words"}); continue
                clip=context[round(span["start"]*sr):round(span["end"]*sr)]
                if not 1<=len(clip)/sr<=10: continue
                quality=audio_metrics(clip,sr)
                if quality["rms"]<.002 or quality["clipped_fraction"]>.005 or quality["lead_s"]<.02 or quality["tail_s"]<.02:
                    failures.append({"start":lo,"end":hi,"reason":"audio_or_boundary_needs_listening"}); continue
                evidence=" ".join(r["text"] for r in legacy if r["source"]==item["source"] and r["start"]<hi+1 and r["end"]>lo-1)
                expected,edits=repair_in_context(span["text"],evidence)
                fresh=transcribe(clip,sr,cache/(item["item_id"]+f"-aligned-sub{index}.json"),{**identity,"start":lo,"end":hi})
                recognized,new_edits=repair_in_context(" ".join(w["word"].strip() for w in fresh["words"]),evidence)
                probs=[w["probability"] for w in fresh["words"]]
                if not probs or min(probs)<.20 or np.mean(probs)<.93 or tokens(expected)!=tokens(recognized):
                    failures.append({"start":lo,"end":hi,"expected":expected,"recognized":recognized,"reason":"subclip_context_disagreement_or_uncertainty"}); continue
                key=" ".join(recognized.casefold().split())
                if key in seen or any(key==" ".join(r["text"].casefold().split()) for r in recovered): continue
                emb=np.asarray(encoder.embed(clip,sr),np.float32); similarity=float(emb/np.linalg.norm(emb)@center)
                investigation=None
                if similarity<audit["speaker_threshold"]:
                    emb=np.asarray(encoder.embed(context,sr),np.float32); context_similarity=float(emb/np.linalg.norm(emb)@center)
                    investigation={"clip_similarity":similarity,"context_similarity":context_similarity,"same_source_speaker_confirmed_by_user":True}
                    if context_similarity<audit["speaker_threshold"]:
                        failures.append({"start":lo,"end":hi,"reason":"speaker_outlier_needs_investigation","investigation":investigation}); continue
                name="repair_"+item["item_id"]+f"_{index}.flac"; path=audio_dir/name
                if not path.exists(): sf.write(path,clip,sr,subtype="PCM_24")
                else:
                    stored,stored_sr=sf.read(path,dtype="float32")
                    if stored_sr!=sr or stored.shape!=clip.shape or not np.allclose(stored,clip,atol=1.3e-7,rtol=0): raise ValueError("Repaired clip collision")
                recovered.append({"source":item["source"],"start":lo,"end":hi,"text":recognized,"duration":len(clip)/sr,
                    "file_name":name,"audio_path":str(path),"audio_sha256":digest(path),"sample_rate":sr,"channels":1,
                    "quality":quality,"speaker_similarity":similarity,"speaker_investigation":investigation,
                    "emotion_tokens":EMOTION.findall(recognized),"flags":[],"hard_errors":[],"human_clip_review":False,
                    "transcript_edits":edits+new_edits,"parent_review_id":item["review_id"],
                    "context_asr_evidence":span["words"],"recut_asr_evidence":fresh["words"]})
            done={"policy_sha256":policy_sha,"accepted":recovered,
                "pending":{"item":item,"unresolved_natural_boundaries":leftovers,"failures":failures}}
            write_json(done_path,done)
        selected.extend(done["accepted"]); unresolved.append(done["pending"])
        seen.update(" ".join(r["text"].casefold().split()) for r in done["accepted"])
        processed+=1
        progress={"stage":"repairing_untrained_short_utterances","data_version":"repair-v3",
            "items_done":processed,"items_total":len(candidates),"recovered_clips":len(selected),
            "recovered_hours":sum(r["duration"] for r in selected)/3600,"diagnostic_only":args.max_items is not None,
            "training_snapshot_unchanged":True,"updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        write_json(HOME/"remaining_repair_status.json",progress)
        if processed%20==0: print(json.dumps(progress),flush=True)
    write_json(OUTPUT/"recovered_candidates.json",selected); write_json(OUTPUT/"pending_review.json",unresolved)
    final={**progress,"stage":"diagnostic_complete" if args.max_items else "repair_screening_complete",
        "minimum_new_train_candidates_met":len(selected)>=20,"not_yet_a_training_release":True,
        "candidate_manifest_sha256":digest(OUTPUT/"recovered_candidates.json")}
    write_json(HOME/"remaining_repair_status.json",final); print(json.dumps(final),flush=True)


if __name__=="__main__":
    main()
