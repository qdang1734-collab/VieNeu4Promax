"""Reproducible tone regression experiment; ASR warnings never replace listening."""
import json
import re
import time
import uuid
from pathlib import Path

import soundfile as sf
import soxr

from common import HOME, digest, write_json
from inference import synthesize
from machine_data import tokens


def latest():
    marker=HOME/"ua_regression_latest.json"
    if not marker.exists(): return None,None
    path=Path(json.loads(marker.read_text())["comparison"]).resolve()
    if not path.is_relative_to((HOME/"evaluation").resolve()): raise ValueError("Invalid comparison path")
    return path,json.loads(path.read_text())


def choices():
    import gradio as gr
    _,record=latest()
    labels={"current":"Trước khi sửa chống lặp","repeat_soft":"Chống lặp nhẹ",
        "repeat_soft_stable":"Chống lặp nhẹ + ít ngẫu nhiên"}
    values=[(labels[v["id"]],v["id"]) for v in record["variants"]] if record else []
    return gr.update(choices=values,value=values[0][1] if values else None)


def load_variant(key):
    _,record=latest()
    if not record or not key: return None,None,{}
    row=next(v for v in record["variants"] if v["id"]==key)
    return row["audio"],row["audio"],{"model":record["run"],"text":record["text"],
        "temperature":row["temperature"],"penalty":row["penalty"],
        "asr_warning_only":row.get("asr_warning_only"),"human_review":record["human_review"]}


def save_rating(key,correct,note,reviewer):
    import gradio as gr
    if not key or not note.strip() or not reviewer.strip():
        raise gr.Error("Chọn bản nghe và nhập người nghe, ghi chú.")
    path,record=latest()
    if record is None: raise gr.Error("Chưa có bản đối chứng.")
    if key not in {v["id"] for v in record["variants"]}: raise gr.Error("Bản đối chứng không hợp lệ.")
    record.setdefault("listener_ratings",{})[key]={"both_ua_correct":bool(correct),
        "note":note.strip(),"reviewer":reviewer.strip(),"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    write_json(path,record)
    return "Đã lưu nhận xét phát âm cho bản đối chứng."


def main():
    active=json.loads((HOME/"active_model.json").read_text())
    text="Ủa? Ủa… chuyện gì vừa xảy ra vậy? Tôi đã trở về nhà, và có rất nhiều điều muốn kể với bạn."
    folder=HOME/"evaluation"/("ua-regression-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6])
    folder.mkdir()
    result={"text":text,"seed":42,"model":active["model"],"run":active["run"],
        "reported_issue":"User hears second ủa as ùa on new model; legacy A was correct",
        "human_review":"pending","variants":[]}
    configs=[("current",.55,1.3),("repeat_soft",.55,1.05),("repeat_soft_stable",.35,1.05)]
    for name,temp,penalty in configs:
        output,meta=synthesize(text,active["model"],seed=42,temperature=temp,penalty=penalty,pitch_checks=True,repeat_policy="off")
        result["variants"].append({"id":name,"audio":output,"metadata":meta,
            "audio_sha256":digest(output),"temperature":temp,"penalty":penalty})
        write_json(folder/"comparison.json",result)
    from faster_whisper import WhisperModel
    from common import PROJECT
    asr=WhisperModel("large-v3",device="cuda",compute_type="int8_float16",cpu_threads=2,
        download_root=str(PROJECT/"models/asr"))
    for variant in result["variants"]:
        wav,sr=sf.read(variant["audio"],dtype="float32")
        segments,_=asr.transcribe(soxr.resample(wav,sr,16000),language="vi",beam_size=5,
            condition_on_previous_text=False,vad_filter=False)
        recognized=" ".join(s.text.strip() for s in segments)
        variant["asr_warning_only"]={"text":recognized,"ua_count":sum(w=="ủa" for w in tokens(recognized)),
            "ua_wrong_tone_count":sum(w=="ùa" for w in tokens(recognized)),"not_listening_approval":True}
    write_json(folder/"comparison.json",result)
    write_json(HOME/"ua_regression_latest.json",{"comparison":str(folder/"comparison.json")})
    manifest=json.loads((HOME/"data_versions/interim-v6/approved_manifest.json").read_text())
    candidates=[r for r in manifest if r["split"]=="train" and re.search(r"(?<!\w)ủa(?!\w)",r["text"],re.I)]
    write_json(HOME/"ua_training_review.json",{"reason":"Sparse ủa training coverage; listen before focused continuation",
        "human_review":"pending","clips":candidates,"evaluation_text_is_not_training_label":True})
    print(json.dumps({"comparison":str(folder/"comparison.json"),"variants":result["variants"],
        "train_ua_clips":len(candidates)},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
