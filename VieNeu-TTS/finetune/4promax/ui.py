"""Independent Gradio review and A/B UI; no model is loaded on service startup."""
import json
import random
import subprocess
import sys
import threading
import time
import uuid

try:
    import gradio as gr
except ImportError:
    gr = None  # type: ignore[assignment]

try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]

from common import recording_paths, DATA, HOME, PROJECT, REPO, audio_path, digest, fingerprint, write_json

LOCK = threading.Lock()
DEFAULT_SHARE = False
STANDARD_FILTER_TAGS = (
    "all",
    "english",
    "foreign_name",
    "low",
    "high",
    "emphasis",
    "pitch_uncertain",
    "speaker_uncertain",
)


def _gr_update(**kwargs):
    if gr is not None:
        return gr.update(**kwargs)
    return {"__type__": "update", **kwargs}


def _gr_error(message):
    if gr is not None:
        return gr.Error(message)
    return ValueError(message)


def _row_tags(row):
    tags = []
    for key in ("flags", "tags", "prosody_tags", "suggested_tags"):
        for item in row.get(key) or []:
            if item not in tags:
                tags.append(item)
    quality = row.get("quality") or {}
    if isinstance(quality, dict):
        for item in quality.get("prosody") or []:
            if item not in tags:
                tags.append(item)
    return tags


def launch_kwargs(server_name="127.0.0.1", server_port=18081, share=False, allow_public_share=False):
    """Build local-only Gradio launch options; public share links are blocked by default."""
    if share and not allow_public_share:
        raise ValueError(
            "Gradio share=True is disabled by default for privacy/security. "
            "Use local binding (127.0.0.1) or colab_review.py inside notebooks."
        )
    return {
        "server_name": server_name,
        "server_port": server_port,
        "share": bool(share),
        "allowed_paths": [
            str(DATA / "raw_audio"),
            str(PROJECT / "dataset/raw_audio"),
            str(HOME / "review_context"),
            str(HOME / "evaluation"),
        ],
        "show_error": False,
    }


def queue():
    return json.loads((DATA/"queue.json").read_text())


def decisions():
    path = DATA/"decisions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def choices(flag="all", pending=True):
    done = decisions()
    rows = [r for r in queue() if (flag == "all" or flag in _row_tags(r))
            and (not pending or done.get(r["file_name"],{}).get("decision") not in ("approve","reject","superseded"))]
    rows.sort(key=lambda r:("speaker_outlier_investigate" not in _row_tags(r) and "speaker_uncertain" not in _row_tags(r),
                            not bool(r.get("hard_errors")),r["source"],r["start"]))
    values = [(f"{r['file_name']} | {r['duration']:.2f}s",r["file_name"]) for r in rows[:200]]
    return _gr_update(choices=values,value=values[0][1] if values else None)


def _write_context_slice(source, start, end, out_path):
    """Extract a bounded context slice with soundfile -> audio_diagnostics/ffmpeg fallback."""
    if sf is not None:
        try:
            source_info = sf.info(source)
            c_start = max(0.0, float(start))
            c_end = min(float(source_info.duration), float(end))
            with sf.SoundFile(source) as f:
                f.seek(round(c_start * source_info.samplerate))
                wav = f.read(max(1, round((c_end - c_start) * source_info.samplerate)), dtype="float32", always_2d=True)
            sf.write(out_path, wav, source_info.samplerate, subtype="PCM_24")
            return
        except Exception:
            pass
    from audio_diagnostics import read_audio_segment, write_wav_pcm
    wav, sr = read_audio_segment(source, max(0.0, float(start)), float(end), mono=True)
    write_wav_pcm(out_path, wav, sr, subtype="PCM_16")


def load_clip(name):
    if not name:
        return None,None,"",{},"",0,0,False,False,False,False,"",""
    row = next(r for r in queue() if r["file_name"]==name)
    decision = decisions().get(name,{})
    display_text = decision.get("corrected_text", row.get("display_text", row["text"]))
    spoken_preview = row.get("spoken_text")
    phones_preview = row.get("phones")
    try:
        from text_pipeline import spoken_form
        spoken_preview = spoken_form(display_text)
    except Exception:
        pass
    info = {"source":row["source"],"start":row.get("original_start",row["start"]),
            "end":row.get("original_end",row["end"]),"flags":row.get("flags",[]),
            "tags":_row_tags(row),"suggested_tags":row.get("suggested_tags",[]),
            "tags_require_review":row.get("tags_require_review",True),
            "hard_errors":row.get("hard_errors",[]),
            "speaker_similarity":row.get("speaker_similarity"),
            "speaker_cluster_id":row.get("speaker_cluster_id"),
            "quality":row.get("quality"),"diagnostics":row.get("diagnostics"),
            "display_text":display_text,"spoken_text":spoken_preview,"phones_preview":phones_preview,
            "decision":decision.get("decision","pending")}
    source = recording_paths()[row["source"]]
    context_dir = HOME/"review_context"
    context_dir.mkdir(exist_ok=True)
    context = context_dir/(name+".wav")
    _write_context_slice(source, max(0.0, row["start"] - 3.0), row["end"] + 3.0, context)
    return (str(audio_path(row)),str(context),display_text,info,
            row["source"],row["start"],row["end"],decision.get("transcript_ok",False),
            decision.get("speaker_ok",False),decision.get("audio_ok",False),decision.get("boundary_ok",False),
            decision.get("reviewer",""),decision.get("note",""))


def save_review(name,text,transcript_ok,speaker_ok,audio_ok,boundary_ok,reviewer,note,decision):
    if (DATA/"release.json").exists():
        raise _gr_error("Dataset release is frozen. Create a new dataset version before editing reviews.")
    if not name or not reviewer.strip() or not note.strip():
        raise _gr_error("Clip, reviewer and investigation note are required.")
    row = next(r for r in queue() if r["file_name"]==name)
    if decision=="approve" and (not all((transcript_ok,speaker_ok,audio_ok,boundary_ok)) or not text.strip() or row["hard_errors"]):
        raise _gr_error("Approval requires all four checks, exact transcript and no hard errors.")
    if digest(audio_path(row)) != row["audio_sha256"]:
        raise _gr_error("Audio changed since audit. Audit again before reviewing.")
    with LOCK:
        values = decisions()
        values[name] = {"fingerprint":fingerprint(row),"corrected_text":text.strip(),"decision":decision,
                        "transcript_ok":transcript_ok,"speaker_ok":speaker_ok,"audio_ok":audio_ok,
                        "boundary_ok":boundary_ok,"reviewer":reviewer.strip(),"note":note.strip(),
                        "reviewed_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
        write_json(DATA/"decisions.json",values)
    return f"Saved {decision}: {name}"


def propose_recut(name,source,start,end,text,note):
    if (DATA/"release.json").exists():
        raise _gr_error("Dataset release is frozen")
    from recut import recut
    with LOCK:
        new = recut(source,float(start),float(end),text,name,note)
    return f"Proposed {new}; listen and review the new clip before approval.",choices("all",True)


def status():
    from prepare import select_rows, require_ready
    selected,pending = select_rows(queue(),decisions())
    try:
        require_ready(selected)
        gate = "Review gate passed; encoded release and VRAM pilot still required."
    except ValueError as e:
        gate = "Training blocked: "+str(e)
    active = HOME/"active_model.json"
    model = json.loads(active.read_text()) if active.exists() else None
    pipeline_path = HOME/"pipeline_status.json"
    pipeline = json.loads(pipeline_path.read_text()) if pipeline_path.exists() else None
    if pipeline and pipeline.get("stage") not in ("failed","idle"):
        gate = "4Promax pipeline: " + pipeline["stage"] + "; transcript review mode: automatic approximate"
    version = (pipeline or {}).get("data_version") or (model or {}).get("data_version")
    release = None
    if version:
        folder = (HOME/"data_versions"/version).resolve()
        if folder.is_relative_to((HOME/"data_versions").resolve()) and (folder/"release.json").exists():
            values = json.loads((folder/"release.json").read_text())
            release = {"data_version":version,"counts":values["counts"],
                       "review_mode":values["review_mode"],"human_clip_review":values["human_clip_review"]}
    screening_path=HOME/"screening_status.json"
    screening=json.loads(screening_path.read_text()) if screening_path.exists() else None
    return {"approved_usable":len(selected),"pending":len(pending),"gate":gate,"parallel_screening":screening,
            "human_review_counts":{"accepted":len(selected),"pending":len(pending)},
            "training_release":release,"pipeline":pipeline,
            "model":model or "No trained 4Promax model yet", "legacy_service":"voice-ui :18080"}


def generate(text,seed,temp,penalty,max_chars,pause,model,asr,repeat_policy="preserve"):
    from inference import validate_text
    try: validate_text(text)
    except ValueError as error: raise gr.Error(str(error)) from error
    # A child process releases all GPU state after each output. The old service
    # remains running, and training never starts as a side effect of the UI.
    config = HOME/"requests"/(uuid.uuid4().hex+".json")
    write_json(config,{"text":text,"model":model,"seed":int(seed),"temperature":float(temp),
                       "penalty":float(penalty),"max_chars":int(max_chars),"pause":float(pause),"asr":asr,
                       "repeat_policy":repeat_policy})
    result = subprocess.run([sys.executable,str(REPO/"finetune/4promax/run_request.py"),str(config)],
                            text=True,capture_output=True)
    log = config.with_suffix(".log")
    log.write_text(result.stdout+"\n"+result.stderr,encoding="utf-8")
    if result.returncode:
        raise gr.Error("Không sinh được audio. Chi tiết lỗi: "+str(log))
    return json.loads(result.stdout.strip().splitlines()[-1])


def baseline(text,seed,temp,penalty,max_chars,pause,asr):
    output,meta = generate(text,seed,temp,penalty,max_chars,pause,str(PROJECT/"model"),asr)
    return output,output,meta


def reading_status():
    active_path=HOME/"active_model.json"
    active=json.loads(active_path.read_text()) if active_path.exists() else {}
    pipeline_path=HOME/"pipeline_status.json"
    pipeline=json.loads(pipeline_path.read_text()) if pipeline_path.exists() else {}
    ready=bool(active.get("supervised") and active.get("inference_smoke_passed")
               and active.get("run")==pipeline.get("run"))
    if ready:
        message="Bản đọc thử: "+active["run"]+" | Đã huấn luyện và kiểm tra sinh âm thanh"
    else:
        stages={"training":"đang huấn luyện","encoding":"đang mã hóa audio",
                "merging":"đang ghép adapter và kiểm tra sinh âm thanh"}
        message="Bản mới: "+stages.get(pipeline.get("stage"),"chưa sẵn sàng")
    return message,_gr_update(interactive=ready)


def read_4promax(text,seed,temp,penalty,max_chars,pause,asr,preserve_repeats=True):
    if not text.strip(): raise gr.Error("Bạn chưa nhập văn bản.")
    active=json.loads((HOME/"active_model.json").read_text())
    pipeline=json.loads((HOME/"pipeline_status.json").read_text())
    if not (active.get("supervised") and active.get("inference_smoke_passed")
            and active.get("run")==pipeline.get("run")):
        raise gr.Error("Bản mới chưa hoàn tất huấn luyện và kiểm tra sinh âm thanh.")
    output,meta=generate(text,seed,temp,penalty,max_chars,pause,active["model"],asr,
        repeat_policy="preserve" if preserve_repeats else "off")
    return output,output,meta


def ab(text,seed,temp,penalty,max_chars,pause,asr):
    active = HOME/"active_model.json"
    if not active.exists():
        raise gr.Error("No supervised 4Promax model has passed inference yet.")
    config = json.loads(active.read_text())
    if not config.get("supervised") or not config.get("inference_smoke_passed"):
        raise gr.Error("Model has not passed supervised packaging/inference checks")
    old = generate(text,seed,temp,penalty,max_chars,pause,str(PROJECT/"model"),asr)
    new = generate(text,seed,temp,penalty,max_chars,pause,config["model"],asr)
    pairs = [("legacy",old),("4promax",new)]
    random.SystemRandom().shuffle(pairs)
    pair_id = uuid.uuid4().hex
    path = HOME/"evaluation"/("pair-"+pair_id+".json")
    write_json(path,{"text":text,"A":{"variant":pairs[0][0],"audio":pairs[0][1][0],"generation":pairs[0][1][1]},
                     "B":{"variant":pairs[1][0],"audio":pairs[1][1][0],"generation":pairs[1][1][1]},
                     "human_review":"pending"})
    return pairs[0][1][0],pairs[1][1][0],pairs[0][1][0],pairs[1][1][0],pair_id


def rating(pair_id,preference,similarity_a,similarity_b,natural_a,natural_b,issues,reviewer):
    if not pair_id or not reviewer.strip():
        raise gr.Error("Generate an A/B pair and enter reviewer name first")
    path = HOME/"evaluation"/("pair-"+pair_id+".json")
    record = json.loads(path.read_text())
    record["human_review"] = {"preference":preference,"speaker_similarity_A":similarity_a,
                              "speaker_similarity_B":similarity_b,"naturalness_A":natural_a,
                              "naturalness_B":natural_b,"notes":issues,"reviewer":reviewer,
                              "utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    write_json(path,record)
    return "Saved evaluation: "+pair_id


def create_ui():
    if gr is None:
        raise ImportError("gradio is required for Gradio UI; use colab_review.py in Colab notebooks.")
    rows = queue()
    flags = list(STANDARD_FILTER_TAGS) + sorted({f for r in rows for f in _row_tags(r) if f not in STANDARD_FILTER_TAGS})
    suite = json.loads((REPO/"finetune/4promax/evaluation.json").read_text())
    with gr.Blocks(title="VieNeu 4Promax") as demo:
        gr.Markdown("# VieNeu 4Promax")
        with gr.Tab("Đọc thử"):
            read_model=gr.Textbox(label="Trạng thái model mới",interactive=False)
            read_text=gr.Textbox(label="Văn bản cần đọc",lines=8,
                value="Ủa? Ủa… chuyện gì vừa xảy ra vậy? Tôi đã trở về nhà, và có rất nhiều điều muốn kể với bạn.")
            with gr.Row():
                read_seed=gr.Number(value=42,precision=0,label="Hạt giống ngẫu nhiên")
                read_temp=gr.Slider(0,1.2,value=.55,step=.05,label="Độ ngẫu nhiên")
                read_penalty=gr.Slider(1,1.8,value=1.3,step=.05,label="Chống lặp")
                read_chars=gr.Slider(100,300,value=200,step=20,label="Độ dài đoạn (ký tự)")
                read_pause=gr.Slider(.05,.6,value=.28,step=.05,label="Nghỉ giữa câu (giây)")
            read_asr=gr.Checkbox(label="Kiểm tra cảnh báo bằng ASR")
            read_keep_repeats=gr.Checkbox(value=True,label="Giữ tiếng cảm thán lặp có chủ đích")
            read_button=gr.Button("Đọc bằng 4Promax mới",variant="primary",interactive=False)
            read_audio=gr.Audio(label="Giọng 4Promax",type="filepath")
            with gr.Row():
                read_download=gr.File(label="Tải WAV")
                read_meta=gr.File(label="Thông số lần đọc")
            read_button.click(read_4promax,[read_text,read_seed,read_temp,read_penalty,read_chars,read_pause,read_asr,read_keep_repeats],
                [read_audio,read_download,read_meta],api_name="read_4promax")
            timer=gr.Timer(15)
            timer.tick(reading_status,outputs=[read_model,read_button],queue=False,api_name=False)
        current = gr.JSON(label="Dữ liệu / Model / Tiến độ")
        refresh = gr.Button("Cập nhật trạng thái")
        refresh.click(status,outputs=current)
        with gr.Tab("Kiểm định dữ liệu gốc"):
            with gr.Row():
                flag = gr.Dropdown(flags,value="all",label="Loại cảnh báo")
                pending = gr.Checkbox(value=True,label="Chỉ hiện đoạn chưa duyệt")
                reload = gr.Button("Tiếp theo / Cập nhật")
            clip = gr.Dropdown(label="Đoạn audio",choices=[],filterable=True)
            with gr.Row():
                audio = gr.Audio(label="Audio đoạn",type="filepath")
                context = gr.Audio(label="Ngữ cảnh bản thu gốc",type="filepath")
            info = gr.JSON(label="Thông tin kiểm định")
            transcript = gr.Textbox(label="Transcript chính xác, gồm dấu câu",lines=4)
            with gr.Row():
                transcript_ok = gr.Checkbox(label="Đã xác nhận transcript")
                speaker_ok = gr.Checkbox(label="Đã xác nhận cùng người nói")
                audio_ok = gr.Checkbox(label="Audio sạch, không nhạc / vang")
                boundary_ok = gr.Checkbox(label="Ranh giới câu / ý tự nhiên")
            reviewer = gr.Textbox(label="Người duyệt")
            note = gr.Textbox(label="Ghi chú nghe và điều tra cảnh báo",lines=3)
            decision = gr.Radio([("Chờ duyệt","pending"),("Chấp nhận","approve"),("Loại","reject")],value="pending",label="Quyết định")
            save = gr.Button("Lưu kiểm định",variant="primary")
            message = gr.Textbox(label="Kết quả lưu",interactive=False)
            save.click(save_review,[clip,transcript,transcript_ok,speaker_ok,audio_ok,boundary_ok,reviewer,note,decision],message)
            with gr.Accordion("Sửa ranh giới cắt",open=False):
                source = gr.Dropdown(list(recording_paths()),label="Nguồn thu")
                with gr.Row():
                    start = gr.Number(label="Bắt đầu trong nguồn (giây)")
                    end = gr.Number(label="Kết thúc trong nguồn (giây)")
                recut_button = gr.Button("Tạo đoạn cắt thay thế")
                recut_button.click(propose_recut,[clip,source,start,end,transcript,note],[message,clip])
            clip.change(load_clip,clip,[audio,context,transcript,info,source,start,end,transcript_ok,speaker_ok,audio_ok,boundary_ok,reviewer,note])
            for event in (reload.click,flag.change,pending.change):
                event(choices,[flag,pending],clip)
        with gr.Tab("Sửa transcript bổ sung"):
            import full_review
            full_pending=gr.Checkbox(value=True,label="Chỉ hiện đoạn chưa duyệt")
            full_refresh=gr.Button("Tiếp theo / Cập nhật")
            full_clip=gr.Dropdown(label="Đoạn full-v6 cần sửa",filterable=True)
            with gr.Row():
                full_audio=gr.Audio(label="Audio đoạn",type="filepath")
                full_context=gr.Audio(label="Ngữ cảnh bản thu gốc",type="filepath")
            full_info=gr.JSON(label="Bất đồng ASR / bằng chứng kiểm định")
            full_text=gr.Textbox(label="Transcript chính xác, gồm dấu câu",lines=5)
            with gr.Row():
                full_start=gr.Number(label="Bắt đầu trong nguồn (giây)")
                full_end=gr.Number(label="Kết thúc trong nguồn (giây)")
            with gr.Row():
                full_checks=[gr.Checkbox(label=label) for label in
                    ["Đã xác nhận transcript","Đã xác nhận cùng người nói","Đã xác nhận audio sạch","Đã xác nhận ranh giới tự nhiên"]]
            full_listener=gr.Textbox(label="Người duyệt")
            full_note=gr.Textbox(label="Ghi chú nghe / sửa",lines=3)
            full_decision=gr.Radio([("Chờ duyệt","pending"),("Chấp nhận","approve"),("Loại","reject")],value="pending",label="Quyết định")
            full_save=gr.Button("Lưu kiểm định bổ sung",variant="primary")
            full_message=gr.Textbox(label="Kết quả lưu",interactive=False)
            full_refresh.click(full_review.choices,full_pending,full_clip,api_name="full_choices")
            full_pending.change(full_review.choices,full_pending,full_clip,api_name=False)
            full_clip.change(full_review.load,full_clip,
                [full_audio,full_context,full_text,full_info,full_start,full_end,*full_checks,full_listener,full_note],api_name="full_load")
            full_save.click(full_review.save,[full_clip,full_start,full_end,full_text,*full_checks,full_listener,full_note,full_decision],
                full_message,api_name="full_save")
        with gr.Tab("Kiểm tra lỗi ủa"):
            import ua_regression
            ua_variant=gr.Dropdown(label="Bản đối chứng",filterable=False)
            ua_refresh=gr.Button("Cập nhật bản đối chứng")
            ua_audio=gr.Audio(label="Hai tiếng ủa",type="filepath")
            ua_download=gr.File(label="Tải WAV đối chứng")
            ua_info=gr.JSON(label="Model / cấu hình / cảnh báo ASR")
            ua_correct=gr.Checkbox(label="Cả hai tiếng đều đúng thanh hỏi, không thành ùa")
            ua_note=gr.Textbox(label="Nhận xét thanh điệu, độ rõ và ngữ điệu",lines=3)
            ua_reviewer=gr.Textbox(label="Người nghe")
            ua_save=gr.Button("Lưu nhận xét")
            ua_message=gr.Textbox(label="Kết quả lưu",interactive=False)
            ua_refresh.click(ua_regression.choices,outputs=ua_variant,api_name="ua_choices")
            ua_variant.change(ua_regression.load_variant,ua_variant,[ua_audio,ua_download,ua_info],api_name="ua_load")
            ua_save.click(ua_regression.save_rating,[ua_variant,ua_correct,ua_note,ua_reviewer],ua_message,api_name="ua_rating")
        with gr.Tab("So sánh A/B"):
            case = gr.Dropdown([(s["id"],s["id"]) for s in suite],label="Câu đánh giá",value=suite[0]["id"])
            text = gr.Textbox(label="Văn bản",lines=8,value=suite[0]["text"])
            case.change(lambda key:next(s["text"] for s in suite if s["id"]==key),case,text)
            with gr.Row():
                seed = gr.Number(value=42,precision=0,label="Hạt giống ngẫu nhiên")
                temp = gr.Slider(0,1.2,value=.55,step=.05,label="Độ ngẫu nhiên")
                penalty = gr.Slider(1,1.8,value=1.3,step=.05,label="Chống lặp")
                max_chars = gr.Slider(100,300,value=200,step=20,label="Độ dài đoạn (ký tự)")
                pause = gr.Slider(.05,.6,value=.28,step=.05,label="Nghỉ giữa câu (giây)")
            asr = gr.Checkbox(label="Kiểm tra cảnh báo bằng ASR (CPU)")
            with gr.Row():
                old_button = gr.Button("Đọc bằng bản cũ")
                compare = gr.Button("Tạo cặp A/B",variant="primary")
            old_audio = gr.Audio(label="Giọng bản cũ",type="filepath")
            old_download = gr.File(label="Tải WAV bản cũ")
            old_meta = gr.File(label="Thông số lần đọc")
            old_button.click(baseline,[text,seed,temp,penalty,max_chars,pause,asr],[old_audio,old_download,old_meta])
            with gr.Row():
                a = gr.Audio(label="A",type="filepath")
                b = gr.Audio(label="B",type="filepath")
            with gr.Row():
                download_a = gr.File(label="Tải WAV A")
                download_b = gr.File(label="Tải WAV B")
            pair = gr.State("")
            compare.click(ab,[text,seed,temp,penalty,max_chars,pause,asr],[a,b,download_a,download_b,pair])
            preference = gr.Radio([("A","A"),("B","B"),("Ngang nhau","tie")],label="Bản nghe tốt hơn",value="tie")
            with gr.Row():
                sim_a = gr.Slider(1,5,value=3,step=1,label="Độ giống giọng A")
                sim_b = gr.Slider(1,5,value=3,step=1,label="Độ giống giọng B")
                nat_a = gr.Slider(1,5,value=3,step=1,label="Độ tự nhiên A")
                nat_b = gr.Slider(1,5,value=3,step=1,label="Độ tự nhiên B")
            issues = gr.Textbox(label="Hụt âm / lặp / tiếng thừa / âm cuối / nối câu",lines=3)
            listener = gr.Textbox(label="Người nghe")
            save_rating = gr.Button("Lưu đánh giá A/B")
            rating_result = gr.Textbox(label="Kết quả đánh giá",interactive=False)
            save_rating.click(rating,[pair,preference,sim_a,sim_b,nat_a,nat_b,issues,listener],rating_result)
        demo.load(status,outputs=current)
        demo.load(choices,outputs=clip)
        demo.load(full_review.choices,outputs=full_clip,api_name=False)
        demo.load(reading_status,outputs=[read_model,read_button],api_name="reading_status")
        demo.load(ua_regression.choices,outputs=ua_variant,api_name=False)
    return demo


if __name__ == "__main__":
    create_ui().queue(default_concurrency_limit=1,max_size=8).launch(**launch_kwargs(share=DEFAULT_SHARE))
