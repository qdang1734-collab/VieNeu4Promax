"""Listener decisions for the full-corpus backlog, separate from machine releases."""
import hashlib
import json
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

from common import HOME, PROJECT, digest, fingerprint, write_json

FOLDER=HOME/"data_versions/full-v6"
LOCK=threading.Lock()


def identity(row):
    value=[row["source"],row["start"],row["end"],row.get("text","")]
    return hashlib.sha256(json.dumps(value,ensure_ascii=False).encode()).hexdigest()[:20]


def rows():
    path=FOLDER/"pending_review.json"
    if not path.exists(): return []
    values=[]
    for parent in json.loads(path.read_text()):
        children=parent.get("recovery_failed_subclips",[])
        for child in children:
            values.append({**child,"source":parent["source"],"parent_text":parent.get("text","")})
        for child in parent.get("recovery_unresolved",[]):
            values.append({**child,"source":parent["source"],"start":parent["start"]+child["start"],
                "end":parent["start"]+child["end"],"parent_text":parent.get("text","")})
        if not children and not parent.get("recovery_unresolved"):
            values.append(parent)
    unique={identity(r):{**r,"review_id":identity(r)} for r in values}
    return list(unique.values())


def decisions():
    path=FOLDER/"listener_reviews.json"
    return json.loads(path.read_text()) if path.exists() else {}


def choices(pending=True):
    done=decisions()
    values=[r for r in rows() if not pending or done.get(r["review_id"],{}).get("decision") not in ("approve","reject")]
    values.sort(key=lambda r:(r["end"]-r["start"]>20,"fixed_split_boundary_guard"==r.get("reason"),r["source"],r["start"]))
    labels=[(f"{r['source']} {r['start']:.2f}-{r['end']:.2f}s | {','.join(r.get('reasons',[r.get('reason','pending')]))}",r["review_id"]) for r in values[:200]]
    return gr.update(choices=labels,value=labels[0][1] if labels else None)


def source_audio(source,start,end):
    audit=json.loads((HOME/"data/audit.json").read_text())
    if source not in audit["sources"]: raise ValueError("Unknown source")
    path=PROJECT/"raw"/source
    info=sf.info(path)
    if not 0<=start<end<=info.duration: raise ValueError("Invalid source interval")
    with sf.SoundFile(path) as handle:
        handle.seek(round(start*info.samplerate))
        wav=handle.read(round((end-start)*info.samplerate),dtype="float32",always_2d=True).mean(axis=1)
    return wav,info.samplerate


def load(key):
    if not key: return None,None,"",{},0,0,False,False,False,False,"",""
    row=next(r for r in rows() if r["review_id"]==key)
    stored=decisions().get(key,{})
    target=HOME/"review_context/full-v6"; target.mkdir(parents=True,exist_ok=True)
    wav,sr=source_audio(row["source"],row["start"],row["end"])
    audio=target/(key+".wav"); sf.write(audio,wav,sr,subtype="PCM_24")
    source_duration=sf.info(PROJECT/"raw"/row["source"]).duration
    context_wav,sr=source_audio(row["source"],max(0,row["start"]-3),min(source_duration,row["end"]+3))
    context=target/(key+"-context.wav"); sf.write(context,context_wav,sr,subtype="PCM_24")
    details={"source":row["source"],"reasons":row.get("reasons",[row.get("reason","pending")]),
        "parent_asr":row.get("parent_text",row.get("text","")),
        "recut_asr":row.get("recut_asr_check",{}).get("canonical_text"),
        "decision":stored.get("decision","pending"),"human_review_required":True}
    proposal_path=FOLDER/"context_screening"/(key+".json")
    proposal=json.loads(proposal_path.read_text()) if proposal_path.exists() else {}
    details["context_screening"]=proposal
    return (str(audio),str(context),stored.get("corrected_text",proposal.get("proposed_text",row.get("text",""))),details,
        stored.get("row",row)["start"],stored.get("row",row)["end"],
        *[stored.get(k,False) for k in ("transcript_ok","speaker_ok","audio_ok","boundary_ok")],
        stored.get("reviewer",""),stored.get("note",""))


def validate_interval(source,start,end,accepted):
    if not 1<=end-start<=20: raise ValueError("Approval requires 1-20 seconds")
    block=int(start//600)
    if start<block*600+20 or end>(block+1)*600-20:
        raise ValueError("Interval intersects the fixed split guard")
    if any(r["source"]==source and r["start"]<end and r["end"]>start for r in accepted):
        raise ValueError("Interval overlaps an already accepted clip")


def save(key,start,end,text,transcript_ok,speaker_ok,audio_ok,boundary_ok,reviewer,note,decision):
    if (FOLDER/"release.json").exists(): raise gr.Error("Dataset release is frozen")
    if not key or not reviewer.strip() or not note.strip(): raise gr.Error("Reviewer and listening note required")
    original=next(r for r in rows() if r["review_id"]==key)
    start,end=float(start),float(end)
    if not original["start"]<=start<end<=original["end"]:
        raise gr.Error("Replacement must remain inside this pending interval")
    with LOCK:
        values=decisions()
        row={"source":original["source"],"start":start,"end":end,"text":text.strip(),"hard_errors":[]}
        if decision=="approve":
            if not text.strip() or not all((transcript_ok,speaker_ok,audio_ok,boundary_ok)):
                raise gr.Error("Approval requires exact text and all four listening checks")
            accepted=json.loads((FOLDER/"screened_candidates.json").read_text())
            accepted += [v["row"] for k,v in values.items() if k!=key and v["decision"]=="approve"]
            try: validate_interval(row["source"],start,end,accepted)
            except ValueError as error: raise gr.Error(str(error)) from error
            audit=json.loads((HOME/"data/audit.json").read_text())
            if digest(PROJECT/"raw"/row["source"])!=audit["sources"][row["source"]]["sha256"]:
                raise gr.Error("Source audio changed")
            wav,sr=source_audio(row["source"],start,end)
            name=identity(row)+".flac"; path=FOLDER/"listener_audio"/name
            path.parent.mkdir(exist_ok=True)
            if not path.exists(): sf.write(path,wav,sr,subtype="PCM_24")
            else:
                saved,saved_sr=sf.read(path,dtype="float32")
                if saved_sr!=sr or saved.shape!=wav.shape or not np.allclose(saved,wav,atol=1.3e-7,rtol=0):
                    raise gr.Error("Existing listener audio changed")
            row.update(file_name=name,audio_path=str(path),audio_sha256=digest(path),duration=len(wav)/sr,
                sample_rate=sr,channels=1)
        values[key]={"row":row,"fingerprint":fingerprint(row),"decision":decision,
            "corrected_text":text.strip(),"transcript_ok":transcript_ok,"speaker_ok":speaker_ok,
            "audio_ok":audio_ok,"boundary_ok":boundary_ok,"reviewer":reviewer.strip(),"note":note.strip(),
            "pending_review_sha256":digest(FOLDER/"pending_review.json")}
        write_json(FOLDER/"listener_reviews.json",values)
    return "Saved listener decision: "+decision
