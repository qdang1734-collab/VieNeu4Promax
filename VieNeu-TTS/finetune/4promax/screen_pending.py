"""Concurrent ASR/audio screening proposals; never mutates a training snapshot."""
import json
import time

import numpy as np
import soxr

from audit import audio_metrics
from common import HOME, PROJECT, digest, write_json
from full_data import repair_in_context
from full_review import FOLDER, rows, source_audio, validate_interval
from machine_data import PROMPT, tokens


def main():
    from faster_whisper import WhisperModel
    model=WhisperModel("large-v3",device="cuda",compute_type="int8_float16",cpu_threads=2,
        download_root=str(PROJECT/"models/asr"))
    queue=rows(); existing=json.loads((FOLDER/"screened_candidates.json").read_text())
    evidence=json.loads((HOME/"data/queue.json").read_text())
    audit=json.loads((HOME/"data/audit.json").read_text())
    for name,info in audit["sources"].items():
        if digest(PROJECT/"raw"/name)!=info["sha256"]: raise ValueError("Source audio changed")
    output=FOLDER/"context_screening"; output.mkdir(exist_ok=True)
    counts={"consensus_candidates":0,"needs_listening":0,"excluded_interval":0}
    queue_sha=digest(FOLDER/"pending_review.json")
    for index,row in enumerate(queue):
        path=output/(row["review_id"]+".json")
        if path.exists():
            proposal=json.loads(path.read_text())
            if proposal["pending_sha256"]!=queue_sha: raise ValueError("Pending queue changed")
        else:
            proposal={"review_id":row["review_id"],"pending_sha256":queue_sha,
                "source":row["source"],"start":row["start"],"end":row["end"],
                "human_clip_review":False,"review_mode":"proposal_only_not_training_approval"}
            try: validate_interval(row["source"],row["start"],row["end"],existing)
            except ValueError as error:
                proposal.update(category="excluded_interval",warnings=[str(error)])
            else:
                wav,sr=source_audio(row["source"],row["start"],row["end"])
                context_start=max(0,row["start"]-1.5)
                context_end=min(audit["sources"][row["source"]]["duration"],row["end"]+1.5)
                context,_=source_audio(row["source"],context_start,context_end)
                legacy=" ".join(r["text"] for r in evidence if r["source"]==row["source"]
                    and r["start"]<row["end"]+1 and r["end"]>row["start"]-1)
                recognized=[]
                for audio,offset in [(wav,row["start"]),(context,context_start)]:
                    segments,_=model.transcribe(soxr.resample(audio,sr,16000),language="vi",beam_size=5,
                        word_timestamps=True,condition_on_previous_text=False,vad_filter=False,initial_prompt=PROMPT)
                    parts=list(segments)
                    words=[w for p in parts for w in (p.words or [])
                        if row["start"]<=(w.start+w.end)/2+offset<row["end"]]
                    text,edits=repair_in_context(" ".join(w.word.strip() for w in words),legacy)
                    recognized.append({"text":text,"edits":edits,
                        "mean_probability":float(np.mean([w.probability for w in words])) if words else 0,
                        "min_probability":float(min((w.probability for w in words),default=0)),
                        "low_confidence_words":[{"word":w.word,"probability":float(w.probability)}
                            for w in words if w.probability<.20]})
                quality=audio_metrics(wav,sr); warnings=[]
                if not tokens(recognized[0]["text"]) or tokens(recognized[0]["text"])!=tokens(recognized[1]["text"]):
                    warnings.append("clip_context_transcript_disagreement")
                if any(r["mean_probability"]<.93 or r["min_probability"]<.20 for r in recognized):
                    warnings.append("uncertain_words_listen")
                if quality["rms"]<.002 or quality["clipped_fraction"]>.005: warnings.append("audio_quality_listen")
                if quality["lead_s"]<.02 or quality["tail_s"]<.02: warnings.append("audio_boundary_listen")
                proposal.update(category="needs_listening" if warnings else "consensus_candidates",
                    proposed_text=recognized[0]["text"],clip_asr=recognized[0],context_asr=recognized[1],
                    quality=quality,warnings=warnings,
                    limitations="Same ASR model, different audio context; candidate still requires speaker/boundary/listening review before inclusion")
            write_json(path,proposal)
        counts[proposal["category"]]+=1
        progress={"stage":"parallel_context_screening","clips_done":index+1,"clips_total":len(queue),
            **counts,"training_snapshot_unchanged":True,
            "updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        write_json(HOME/"screening_status.json",progress)
        if (index+1)%20==0: print(json.dumps(progress),flush=True)
    write_json(HOME/"screening_status.json",{**progress,"stage":"ready_for_listener_review"})


if __name__=="__main__":
    main()
