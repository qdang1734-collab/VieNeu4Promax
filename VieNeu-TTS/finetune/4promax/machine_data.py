"""Domain transcript repair and conservative ASR cross-check, with honest machine provenance."""
import collections
import csv
import json
import re
import time

import numpy as np
import soundfile as sf
import soxr

from common import DATA, DATA_VERSION, HOME, PROJECT, digest, fingerprint, write_json

ALIASES = {
    "Nanohoshi":"Nanahoshi", "Rudyus":"Rudeus", "Rudius":"Rudeus", "Rudeous":"Rudeus",
    "Rudi":"Rudy", "Roxi":"Roxy", "Roxie":"Roxy", "Sylphie":"Sylphy",
    "Nortus":"Notos", "Milis":"Millis", "Saurus":"Sauros", "Prejudice":"Perugius",
}
PHRASES = {"tư tốn":"từ tốn", "giặt rũ":"giặt giũ", "kể sâu lược":"kể sơ lược",
           "mái tóc hơi dối":"mái tóc hơi rối"}
PROMPT = ("Thất Nghiệp Chuyển Sinh, Mushoku Tensei. Rudeus Greyrat, Rudy, Sylphy, Sylphiette, "
          "Roxy Migurdia, Eris, Orsted, Hitogami, Perugius, Nanahoshi, Aisha, Norn, Paul, Zenith, "
          "Lilia, Ruijerd, Zanoba, Cliff, Elinalise, Ariel, Luke Notos Greyrat, Ghislaine, Darius, "
          "Philemon, Asura, Ranoa, Sauros, Laplace, Atofe, Tristina, Auber, Reida.")


def repair(text):
    changes = []
    for before,after in {**ALIASES,**PHRASES}.items():
        pattern = re.compile(r"(?<!\w)"+re.escape(before)+r"(?!\w)",re.IGNORECASE if before in PHRASES else 0)
        updated,count = pattern.subn(after,text)
        if count:
            changes.append({"before":before,"after":after,"count":count})
            text = updated
    return text.strip(),changes


def tokens(text):
    return re.findall(r"\w+",repair(text)[0].casefold())


def candidate(row):
    q = row["quality"]
    block = int(row["start"]//600)
    return (not row["hard_errors"] and 3 <= row["duration"] <= 12
            and row.get("confidence",0) >= .90 and "unfinished_sentence" not in row["flags"]
            and "long_silence" not in row["flags"] and q["lead_s"] >= .02 and q["tail_s"] >= .04
            and row["start"] >= block*600+20 and row["end"] <= (block+1)*600-20)


def main():
    if not DATA_VERSION:
        raise ValueError("Set VIENEU_4PROMAX_DATA_VERSION for isolated approximate dataset")
    if (DATA/"release.json").exists():
        raise ValueError("Dataset release is frozen")
    DATA.mkdir(parents=True,exist_ok=True)
    original = json.loads((HOME/"data/queue.json").read_text())
    repaired = []
    for row in original:
        text,edits = repair(row["text"])
        repaired.append({**row,"original_asr_text":row["text"],"proposed_text":text,"transcript_edits":edits})
    write_json(DATA/"corrected_transcripts.json",repaired)
    policy = {"mode":"automatic_approximate","human_clip_review":False,
              "user_authorization":"Sửa transcript cho tương đối theo Thất Nghiệp Chuyển Sinh, sau khi sửa bắt đầu huấn luyện",
              "same_speaker_source_confirmed_by_user":True,"aliases":ALIASES,"phrases":PHRASES,
              "validation_block_modulo":[7,8],"heldout_block_modulo":[6,9],
              "name_sources":["https://mushokutensei.jp/character/","https://sevenseasentertainment.com/series/mushoku-tensei-jobless-reincarnation-light-novel/"],
              "limitations":["ASR agreement is not ground truth","Music/reverb not proven absent by energy statistics",
                              "Low speaker similarity is investigated with source context; not an identity rejection rule"],
              "filters":{"min_duration":3,"max_duration":12,"min_original_asr_confidence":.90,
                         "min_lead_quiet_sec":.02,"min_tail_quiet_sec":.04,"min_asr_agreement":.90,
                         "source_block_sec":600,"block_edge_guard_sec":20}}
    write_json(DATA/"screening_policy.json",policy)
    planned = [r for r in repaired if candidate(r)]
    print(f"repaired {len(repaired)} transcripts; {len(planned)} conservative candidates",flush=True)
    from faster_whisper import WhisperModel
    from difflib import SequenceMatcher
    whisper = WhisperModel("large-v3",device="cuda",compute_type="int8_float16",cpu_threads=4,
                           download_root=str(PROJECT/"models/asr"))
    cache_dir = DATA/"asr_checks"
    cache_dir.mkdir(exist_ok=True)
    decisions,selected,excluded = {},[],[]
    center = None
    speaker_encoder = None
    embeddings = json.loads((HOME/"data/speaker_embeddings.json").read_text())
    vectors = np.asarray(list(embeddings.values()),np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
    center = np.median(vectors,axis=0); center /= np.linalg.norm(center)
    for index,row in enumerate(planned):
        name = row["file_name"]
        path = PROJECT/"dataset/raw_audio"/name
        if digest(path) != row["audio_sha256"]:
            raise ValueError("Audio changed after audit: "+name)
        cached = cache_dir/(name+".json")
        if cached.exists():
            check = json.loads(cached.read_text())
        else:
            wav,sr = sf.read(path,dtype="float32")
            if wav.ndim==2: wav=wav.mean(axis=1)
            audio = soxr.resample(wav,sr,16000) if sr!=16000 else wav
            segments,_ = whisper.transcribe(audio,language="vi",beam_size=5,word_timestamps=True,
                                           condition_on_previous_text=False,vad_filter=False,initial_prompt=PROMPT)
            parts = list(segments)
            words = [w for part in parts for w in (part.words or [])]
            check = {"text":" ".join(p.text.strip() for p in parts),
                     "mean_word_probability":float(np.mean([w.probability for w in words])) if words else 0.,
                     "min_logprob":min((p.avg_logprob for p in parts),default=-10.),
                     "max_no_speech_prob":max((p.no_speech_prob for p in parts),default=1.),
                     "max_compression_ratio":max((p.compression_ratio for p in parts),default=10.),
                     "words":[{"word":w.word,"start":w.start,"end":w.end,"probability":w.probability} for w in words],
                     "audio_sha256":row["audio_sha256"]}
            write_json(cached,check)
        if check["audio_sha256"] != row["audio_sha256"]:
            raise ValueError("ASR cache does not match audited audio")
        fresh,_ = repair(check["text"])
        old_words,new_words = tokens(row["proposed_text"]),tokens(fresh)
        agreement = SequenceMatcher(None,old_words,new_words,autojunk=False).ratio()
        reasons = []
        if agreement < .90: reasons.append("asr_disagreement")
        if old_words[:2] != new_words[:2] or old_words[-3:] != new_words[-3:]:
            reasons.append("edge_words_disagree")
        if check["mean_word_probability"] < .90 or check["min_logprob"] < -.65 or check["max_no_speech_prob"]>.25 or check["max_compression_ratio"]>2.4:
            reasons.append("fresh_asr_uncertain")
        investigation = None
        if "speaker_outlier_investigate" in row["flags"]:
            if speaker_encoder is None:
                from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
                import onnxruntime as ort
                options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
                speaker_encoder=OnnxSpeakerEncoder(str(PROJECT/"model/speaker_encoder.onnx"),sess_options=options)
            with sf.SoundFile(PROJECT/"raw"/row["source"]) as source:
                start=max(0,row["start"]-4); end=min(len(source)/source.samplerate,row["end"]+4)
                source.seek(round(start*source.samplerate))
                context=source.read(round((end-start)*source.samplerate),dtype="float32",always_2d=True).mean(axis=1)
                emb=speaker_encoder.embed(context,source.samplerate)
            similarity=float(emb/np.linalg.norm(emb)@center)
            investigation={"clip_similarity":row.get("speaker_similarity"),"context_similarity":similarity,
                           "source_identity":"same narrator confirmed by user; context diagnostic"}
            if similarity < .75:
                reasons.append("speaker_context_requires_listening")
        row["fresh_asr_check"] = {**check,"canonical_text":fresh,"agreement":agreement}
        row["speaker_investigation"] = investigation
        # Use fresh words only with strong confidence and minimal lexical change.
        # Never invent prose to make the story more plausible.
        final_text = fresh if agreement>=.96 and check["mean_word_probability"]>=.94 else row["proposed_text"]
        row["fingerprint"] = fingerprint(row)
        if reasons:
            excluded.append({"file_name":name,"reasons":reasons,"agreement":agreement})
        else:
            selected.append(row)
            decisions[name]={"decision":"machine_accept","review_mode":"automatic_approximate",
                             "fingerprint":fingerprint(row),"corrected_text":final_text,
                             "speaker_source_confirmed_by_user":True,"asr_agreement_passed":True,
                             "audio_screen_passed":True,"boundary_screen_passed":True,
                             "asr_agreement":agreement,"human_clip_review":False}
        if (index+1)%10==0 or index+1==len(planned):
            print(f"checked {index+1}/{len(planned)}; accepted {len(selected)}",flush=True)
            write_json(HOME/"pipeline_status.json",{"stage":"checking_transcripts","checked":index+1,
                       "total":len(planned),"accepted":len(selected),"data_version":DATA_VERSION})
    # Resolve source padding overlaps conservatively before encoding.
    kept=[]
    for source in sorted({r["source"] for r in selected}):
        previous_end=-1
        for row in sorted((r for r in selected if r["source"]==source),key=lambda r:r["start"]):
            if row["start"] < previous_end:
                excluded.append({"file_name":row["file_name"],"reasons":["overlapping_candidate_interval"]})
                decisions.pop(row["file_name"],None)
                continue
            kept.append(row); previous_end=row["end"]
    write_json(DATA/"queue.json",kept)
    write_json(DATA/"decisions.json",decisions)
    write_json(DATA/"excluded_candidates.json",excluded)
    report={"transcripts_considered":len(repaired),"transcripts_edited":sum(bool(r["transcript_edits"]) for r in repaired),
            "candidate_clips":len(planned),"accepted_clips":len(kept),"hours":sum(r["duration"] for r in kept)/3600,
            "sources":dict(collections.Counter(r["source"] for r in kept)),
            "excluded_reasons":dict(collections.Counter(reason for r in excluded for reason in r["reasons"])),
            "review_mode":"automatic_approximate","human_clip_review":False}
    write_json(DATA/"correction_report.json",report)
    with (DATA/"transcript_changes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f); writer.writerow(["file_name","original","corrected","edits"])
        for row in repaired:
            if row["transcript_edits"]:
                writer.writerow([row["file_name"],row["original_asr_text"],row["proposed_text"],json.dumps(row["transcript_edits"],ensure_ascii=False)])
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
