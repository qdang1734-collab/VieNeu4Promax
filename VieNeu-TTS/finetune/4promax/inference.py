"""Auditable long-text inference using VieNeu's sentence/clause normalization and engine."""
import argparse
import os
import gc
import json
import time
import uuid

import numpy as np
import soundfile as sf

from common import HOME, PROJECT, digest, write_json

MAX_TEXT_CHARS=50000


def validate_text(text):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("Bạn chưa nhập văn bản cần đọc.")
    if len(text)>MAX_TEXT_CHARS:
        raise ValueError(f"Văn bản có {len(text):,} ký tự, vượt giới hạn {MAX_TEXT_CHARS:,} ký tự mỗi lần đọc.")


def split_text(text,max_chars):
    from vieneu_utils.phonemize_text import _normalized_sentences_by_para
    from vieneu_utils.core_utils import pack_sentences_into_chunks, _classify_gap
    chunks,gaps = [],[]
    for sentences in _normalized_sentences_by_para(text,skip_normalize=True):
        parts = pack_sentences_into_chunks(sentences,max_chars=max_chars)
        if chunks and parts: gaps.append("para")
        for i,part in enumerate(parts):
            if i: gaps.append(_classify_gap(parts[i-1]))
            chunks.append(part)
    # Preserve the source text and every punctuation mark in the chunk plan.
    # The codec's phonemizer may normalize punctuation, recorded separately.
    if " ".join(text.split()) != " ".join(" ".join(chunks).split()):
        raise ValueError("SDK splitter altered source text; review this input before generation")
    return chunks,gaps


def join_chunks(wavs, gaps, sr, sentence_pause):
    parts = []
    for i,wav in enumerate(wavs):
        x = np.asarray(wav,dtype=np.float32).copy()
        # Keep all speech samples. Soften only already quiet margins, never
        # overlap spoken syllables or time-stretch a voiced sentence ending.
        n = min(int(.003*sr),len(x)//2)
        if n and np.max(np.abs(x[:n])) < .01:
            x[:n] *= np.linspace(0,1,n,dtype=np.float32)
        if n and np.max(np.abs(x[-n:])) < .01:
            x[-n:] *= np.linspace(1,0,n,dtype=np.float32)
        if i:
            gap = gaps[i-1] if i-1 < len(gaps) else "sentence"
            pause = {"para":sentence_pause+.14,"sentence":sentence_pause,"minor":.08}.get(gap,sentence_pause)
            from vieneu_utils.core_utils import pause_pad_samples
            if gap == "para" and os.getenv("V4_PARAGRAPH_MS"):
                ms = int(os.environ["V4_PARAGRAPH_MS"])
                if not 0 <= ms <= 1500:
                    raise ValueError("V4_PARAGRAPH_MS outside 0..1500")
                pause = ms / 1000
            count = pause_pad_samples(wavs[i-1],x,sr,pause)
            if count: parts.append(np.zeros(count,np.float32))
        parts.append(x)
    return np.concatenate(parts) if parts else np.array([],np.float32)


def waveform_warnings(wav,sr,text,max_frames):
    from audit import audio_metrics
    q = audio_metrics(wav,sr)
    warnings = []
    if q["rms"] < .002: warnings.append("near_silent")
    if q["clipped_fraction"] > .005: warnings.append("clipping")
    if len(wav)/sr >= max_frames/12.5-.08: warnings.append("global_frame_cap_possible_truncation")
    if q["edge_end_rms"] > max(.01,q["rms"]*.3): warnings.append("active_tail_listen_for_truncation")
    if q["lead_s"] > .7 or q["tail_s"] > .9: warnings.append("long_edge_silence")
    rate = len(text.split())/max(len(wav)/sr,.01)
    if rate > 10 or rate < 1: warnings.append("unusual_duration_listen_for_omission_or_repetition")
    return q,warnings


def asr_signals(expected,recognized):
    import re
    from collections import Counter
    from difflib import SequenceMatcher
    tokens = lambda s:re.findall(r"\w+",s.casefold())
    reference,hypothesis = tokens(expected),tokens(recognized)
    alignment = SequenceMatcher(None,reference,hypothesis,autojunk=False)
    warnings = []
    if alignment.ratio() < .85: warnings.append("asr_mismatch_listen")
    if reference[-3:] != hypothesis[-3:]: warnings.append("asr_final_words_mismatch_listen")
    if any(op in ("insert","delete") for op,*_ in alignment.get_opcodes()):
        warnings.append("asr_possible_omission_or_extra_words_listen")
    triples = lambda words:Counter(tuple(words[i:i+3]) for i in range(len(words)-2))
    expected_triples = triples(reference)
    if any(count>1 and count>expected_triples[ngram] for ngram,count in triples(hypothesis).items()):
        warnings.append("asr_possible_repetition_listen")
    return {"similarity":alignment.ratio(),"alignment":alignment.get_opcodes(),"warnings":warnings}


def effective_repetition_penalty(text,penalty,policy):
    if policy not in ("preserve","off"):
        raise ValueError("Unknown intentional repetition policy")
    import re
    repeated=bool(re.search(r"(?<!\w)(ủa|ơ|ồ|ôi|hả|à|ừ)\W+\1(?!\w)",text,re.I))
    return min(penalty,1.05) if policy=="preserve" and repeated else penalty


def synthesize(text,model,seed=42,temperature=.55,penalty=1.3,max_chars=200,pause=.28,asr=False,
               chunk_seed_mode="shared",pitch_checks=True,repeat_policy="preserve",codec_path=None):
    validate_text(text)
    if chunk_seed_mode not in ("shared","vary"):
        raise ValueError("Unknown chunk seed mode")
    effective_repetition_penalty(text,penalty,repeat_policy)
    import torch
    from vieneu import Vieneu
    model = str(model)
    legacy = model == str(PROJECT/"model")
    if not legacy:
        from pathlib import Path
        path = Path(model).resolve()
        if not path.is_relative_to((HOME/"runs").resolve()) or path.name != "merged":
            raise ValueError("4Promax model must belong to an isolated training run")
        package = path.parent/"package.json"
        if not package.exists() or not json.loads(package.read_text()).get("supervised"):
            raise ValueError("No supervised model provenance")
    folder = HOME/"evaluation"/(time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    chunks,gaps = split_text(text,max_chars)
    if not chunks: raise ValueError("No speakable chunks")
    torch.manual_seed(seed)
    codec_options = {"moss_tokenizer":str(codec_path)} if codec_path is not None else {}
    tts = Vieneu(mode="v3turbo",backbone_repo=model,backend="pytorch",device="cuda",max_batch_size=1,
                 **codec_options)
    sampling = {"temperature":temperature,"repetition_penalty":penalty,"top_k":25,"top_p":.95,
                "max_new_frames":450,"repetition_window":64}
    voice = "GiongRieng" if legacy else "VieNeu4Promax"
    speaker,codes = tts._resolve_ref(voice,None,False,False)
    wavs,results = [],[]
    try:
        for i,chunk in enumerate(chunks):
            torch.manual_seed(seed if chunk_seed_mode=="shared" else seed+i)
            from text_pipeline import phones_for_text, spoken_form
            from vieneu_utils.core_utils import max_expected_frames
            phones = phones_for_text(chunk)
            cap = min(sampling["max_new_frames"],max_expected_frames(phones))
            request = {"phonemes":phones,"speaker_emb":speaker,"ref_codes":codes,"use_ref_codes":False}
            options = {**sampling,"max_new_frames":cap}
            options["repetition_penalty"]=effective_repetition_penalty(chunk,penalty,repeat_policy)
            if tts._fused_available():
                wav = tts._get_batch_engine().generate_batch([request],**options)[0]
            else:
                wav = tts.engine.infer(**request,**options)
            if not len(wav) or not np.isfinite(wav).all():
                raise ValueError("Invalid generated waveform")
            path = folder/f"chunk-{i:04d}.wav"
            sf.write(path,wav,tts.sample_rate,subtype="PCM_24")
            q,warnings = waveform_warnings(wav,tts.sample_rate,chunk,sampling["max_new_frames"])
            if len(wav)/tts.sample_rate >= cap/12.5-.08:
                warnings.append("phoneme_frame_cap_possible_truncation")
            results.append({"index":i,"text":chunk,"spoken_text":spoken_form(chunk),"file":str(path),"quality":q,"warnings":warnings,
                            "duration":len(wav)/tts.sample_rate,"effective_frame_cap":cap,"phones":phones,
                            "effective_repetition_penalty":options["repetition_penalty"]})
            if pitch_checks:
                from pitch import pitch_summary
                results[-1]["pitch"]=pitch_summary(wav,tts.sample_rate)
            wavs.append(wav)
        joined = join_chunks(wavs,gaps,tts.sample_rate,pause)
        output = folder/"output.wav"
        sf.write(output,joined,tts.sample_rate,subtype="PCM_24")
    finally:
        del tts
        gc.collect(); torch.cuda.empty_cache()
    from pitch import mark_pitch_drift
    pitch_report=mark_pitch_drift(results)
    if asr:
        from faster_whisper import WhisperModel
        import soxr
        transcriber = WhisperModel("large-v3",device="cpu",compute_type="int8",cpu_threads=4,
                                  download_root=str(PROJECT/"models/asr"))
        for row in results:
            wav,sr = sf.read(row["file"],dtype="float32")
            mono = wav.mean(axis=1) if wav.ndim==2 else wav
            asr_audio = soxr.resample(mono,sr,16000) if sr != 16000 else mono
            segments,_ = transcriber.transcribe(asr_audio,language="vi",beam_size=5,
                                                condition_on_previous_text=False,vad_filter=True)
            recognized = " ".join(s.text for s in segments).strip()
            # Preserve Vietnamese letters and numbers; never map unrelated
            # lexical differences to zero as the legacy evaluation did.
            row["asr_text"] = recognized
            signals = asr_signals(row["text"],recognized)
            row["asr_token_similarity_warning_only"] = signals["similarity"]
            row["asr_alignment_warning_only"] = signals["alignment"]
            row["warnings"].extend(signals["warnings"])
    manifest = {"original_text":text,"model":model,"variant":"legacy" if legacy else "4promax",
                "model_sha256":digest(__import__("pathlib").Path(model)/"update/model.safetensors"),
                "seed":seed,"sampling":sampling,"max_chars":max_chars,"sentence_pause":pause,
                "chunks":results,"gaps":gaps,"output":str(output),"human_review":"pending",
                "asr_is_warning_only":True,"ending_stretch":False,"pipeline_revision":5,
                "intentional_repetition_policy":repeat_policy,
                "chunk_seed_mode":chunk_seed_mode,"pitch_checks":pitch_report,
                "speaker_anchor_fixed_for_document":True,
                "source_punctuation_preserved":True,
                "phoneme_punctuation_policy":"SDK punc_norm=False for ordinary text; SDK cue mapping for nonverbal cues"}
    write_json(folder/"generation.json",manifest)
    return str(output),str(folder/"generation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",default=str(PROJECT/"model"))
    ap.add_argument("--text",required=True)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--asr",action="store_true")
    ap.add_argument("--chunk-seed-mode",choices=["shared","vary"],default="shared")
    ap.add_argument("--repeat-policy",choices=["preserve","off"],default="preserve")
    args = ap.parse_args()
    print(json.dumps(synthesize(**vars(args)),ensure_ascii=False))
