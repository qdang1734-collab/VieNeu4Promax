"""Re-transcribe both complete recordings and recut at measured natural pauses."""
import argparse
import collections
import csv
import json
import math
import re
import time
from difflib import SequenceMatcher

import numpy as np
import soundfile as sf
import soxr

from audit import audio_metrics
from common import DATA, DATA_VERSION, HOME, PROJECT, digest, fingerprint, write_json
from machine_data import ALIASES, PHRASES, PROMPT, repair, tokens

EMOTION = re.compile(r"(?<!\w)(ủa|ơ|ồ|ôi|hả|chà|trời ơi|thật sao|a{3,}|á{3,}|à{3,})(?!\w)", re.I)
CONTEXT_NAMES = {"Roxy":["Roshi","Rosie","Rosi"],"Sylphy":["Siphi","Sifu","Siphe"],
                 "Orsted":["Osteep"],"Perugius":["Perichus"],"Nanahoshi":["Nanaoshi"],
                 "Zenith":["Janice"],"Norn":["Non"],"Ariel":["Arend"]}
SENTENCE = re.compile(r"[.!?…][\"”’')]*$")
CLAUSE = re.compile(r"[.!?…,;:][\"”’')]*$")


def repair_in_context(text,legacy_text):
    text,edits=repair(text)
    context=repair(legacy_text)[0]
    for canonical,variants in CONTEXT_NAMES.items():
        if not re.search(r"(?<!\w)"+re.escape(canonical)+r"(?!\w)",context,re.I):
            continue
        for variant in variants:
            text,count=re.subn(r"(?<!\w)"+re.escape(variant)+r"(?!\w)",canonical,text)
            if count: edits.append({"before":variant,"after":canonical,"count":count,"evidence":"canonical name in time-local legacy transcript"})
    return text,edits


def quiet_point(env, hop_sec, lower, upper, threshold,min_quiet_sec=.02):
    """Require a quiet run, not one low-energy sample inside a spoken syllable."""
    lo = max(0, math.ceil(lower / hop_sec))
    hi = min(len(env), math.floor(upper / hop_sec))
    if hi - lo < 2:
        return None
    runs = []
    start = None
    for i in range(lo, hi + 1):
        quiet = i < hi and env[i] < threshold
        if quiet and start is None:
            start = i
        if not quiet and start is not None:
            if i - start >= max(2,math.ceil(min_quiet_sec/hop_sec)):
                runs.append(((start + i) * .5 * hop_sec, i - start))
            start = None
    if not runs:
        return None
    middle = (lower + upper) / 2
    return min(runs, key=lambda p: (abs(p[0] - middle), -p[1]))[0]


def asr_windows(duration, window_sec=60, padding_sec=2):
    for start in range(0, math.ceil(duration), window_sec):
        end = min(start + window_sec, duration)
        yield start, end, max(0, start-padding_sec), min(duration, end+padding_sec)


def recut_acceptance(expected, recognized, check, evidence):
    agreement = SequenceMatcher(None, expected, recognized, autojunk=False).ratio()
    direct = bool(expected and recognized and agreement >= .90
                  and expected[:2] == recognized[:2] and expected[-2:] == recognized[-2:])
    legacy_consensus = (agreement >= .90 and check["mean_word_probability"] >= .93
                        and evidence["matching_fraction"] >= .90
                        and evidence["first_word_matches"] and evidence["last_word_matches"])
    # A wrong legacy transcript must not veto exact, unusually confident new
    # consensus. This remains machine evidence, never a human review decision.
    exact_new_consensus = bool(bool(expected) and expected == recognized
                           and check["mean_word_probability"] >= .97
                           and check["min_word_probability"] >= .50)
    failures = []
    if not (direct or legacy_consensus): failures.append("recut_edge_or_content_disagreement")
    if evidence["matching_fraction"] < .80 and not exact_new_consensus:
        failures.append("legacy_disagreement_requires_review")
    if check["mean_word_probability"] < .90: failures.append("recut_mean_probability_low")
    if check["min_word_probability"] < .20: failures.append("recut_word_probability_low")
    return not failures, agreement, failures, exact_new_consensus


def natural_spans(words, env, duration, hop_sec=.01,max_duration=20,min_sentence_duration=3):
    if not 1<=max_duration<=20: raise ValueError("Natural clip duration must be 1-20 seconds")
    if not words:
        return [], []
    threshold = min(.02, max(.004, float(np.quantile(env, .95)) * .04))
    boundaries = {}
    first = quiet_point(env, hop_sec, max(0, words[0]["start"] - .35),
                        min(duration, words[0]["start"] + .04), threshold)
    if first is not None:
        boundaries[0] = first
    for i in range(1, len(words)):
        left, right = words[i-1], words[i]
        gap = right["start"] - left["end"]
        clause=bool(CLAUSE.search(left["word"].strip()))
        # Never search inside either adjacent word to manufacture a pause.
        lower = left["end"]
        upper = right["start"]
        if upper <= lower:
            continue
        point = quiet_point(env, hop_sec, max(0, lower), min(duration, upper), threshold,
                            min_quiet_sec=.02 if clause else .10)
        if point is not None:
            boundaries[i] = point
    last = quiet_point(env, hop_sec, max(0, words[-1]["end"] - .04),
                       min(duration, words[-1]["end"] + .4), threshold)
    if last is not None:
        boundaries[len(words)] = last
    spans, pending = [], []
    i = 0
    while i < len(words):
        if i not in boundaries:
            j = next((k for k in sorted(boundaries) if k > i), len(words))
            pending.append({"start":words[i]["start"],"end":words[j-1]["end"],
                            "reason":"unresolved_natural_start","text":" ".join(w["word"].strip() for w in words[i:j])})
            i = j
            continue
        start = boundaries[i]
        choices = [j for j in sorted(boundaries) if j > i and 1 <= boundaries[j] - start <= max_duration
                   and words[j-1]["end"] <= boundaries[j] + .18]
        sentence = [j for j in choices if SENTENCE.search(words[j-1]["word"].strip())]
        preferred = [j for j in sentence if boundaries[j] - start >= min_sentence_duration]
        if preferred:
            j = preferred[0]
        elif sentence:
            j = sentence[0]
        elif choices:
            j = choices[-1]
        else:
            j = next((k for k in sorted(boundaries) if k > i), len(words))
            pending.append({"start":start,"end":words[j-1]["end"],
                            "reason":"requires_natural_recut_or_duration_review",
                            "text":" ".join(w["word"].strip() for w in words[i:j])})
            i = j
            continue
        spans.append({"start":start,"end":boundaries[j],"words":words[i:j],
                      "text":" ".join(w["word"].strip() for w in words[i:j])})
        i = j
    return spans, pending


def lexical_evidence(text, legacy_text):
    reference, previous = tokens(text), tokens(legacy_text)
    alignment = SequenceMatcher(None, reference, previous, autojunk=False)
    blocks = alignment.get_matching_blocks()
    return {"matching_fraction":sum(b.size for b in blocks)/max(1,len(reference)),
            "first_word_matches":any(b.a == 0 and b.size for b in blocks),
            "last_word_matches":any(b.a + b.size == len(reference) and b.size for b in blocks)}


def record_progress(block_reports,selected,pending,total_blocks):
    write_json(DATA/"block_progress.json",block_reports)
    write_json(HOME/"pipeline_status.json",{"stage":"full_transcript_repair","data_version":DATA_VERSION,
        "run":DATA_VERSION+"-r32-acoustic","blocks_done":len(block_reports),"blocks_total":total_blocks,
        "accepted_clips":len(selected),"usable_hours":sum(r["duration"] for r in selected)/3600,
        "pending_segments":len(pending),"emotion_clips":sum(bool(r["emotion_tokens"]) for r in selected),
        "review_mode":"automatic_approximate",
        "updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
    write_json(DATA/"emotion_progress.json",{"human_listening_pending":True,
        "clips":[{"file_name":r["file_name"],"audio_path":r["audio_path"],"text":r["text"],
                  "source":r["source"],"start":r["start"],"end":r["end"],
                  "tokens":r["emotion_tokens"],"elongation_candidates":r.get("elongation_candidates",[])}
                 for r in selected if r["emotion_tokens"] or r.get("elongation_candidates")]})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-blocks",type=int,help="Diagnostic only; never releases a partial corpus")
    args = ap.parse_args()
    if not DATA_VERSION or DATA_VERSION == "auto-v1":
        raise ValueError("Select a NEW full-corpus dataset version")
    if (DATA/"release.json").exists():
        raise ValueError("Release is frozen")
    audit = json.loads((HOME/"data/audit.json").read_text())
    original = json.loads((HOME/"data/queue.json").read_text())
    policy = {"mode":"automatic_approximate","human_clip_review":False,"builder_revision":5,
              "user_authorization":"Train toàn bộ hai bản thu khoảng 8 giờ; cần thiết sửa transcript hết",
              "same_speaker_source_confirmed_by_user":True,"aliases":ALIASES,"phrases":PHRASES,
              "time_local_context_name_variants":CONTEXT_NAMES,
              "validation_block_modulo":[8],"heldout_block_modulo":[9],
              "initialization":"pinned official VieNeu base, not the pilot adapter",
              "conditioning":"fixed_train_speaker_anchor",
              "source_block_sec":600,"block_edge_guard_sec":20,"duration_sec":[1,20],
              "asr":{"model":"large-v3","beam_size":5,"language":"vi","word_timestamps":True,
                     "condition_on_previous_text":False,"prompt":PROMPT,"vad_filter":True,
                     "window_sec":60,"context_padding_sec":2,"ownership":"word midpoint in non-overlapping 60s cores"},
              "filters":{"source_mean_word_probability":.80,"recut_mean_word_probability":.90,
                         "recut_min_word_probability":.20,
                         "legacy_matching_fraction":.80,"max_clipped_fraction":.005,
                         "min_usable_corpus_hours":6.0,"recut_asr_agreement":.90,
                         "recut_first_and_final_words_must_match":True,
                         "quiet_threshold":"min(.02,max(.004,p95 RMS*.04)); search only between adjacent word end/start; punctuation needs >=20ms quiet, other boundaries >=100ms pause; recut ASR verifies edges",
                         "legacy_override":"Only exact source/recut token consensus with recut mean>=.97 and minimum>=.50; not human ground truth",
                         "consensus":"Source plus recut ASR agree >=.90 with matching edge words, or high-confidence recut matches time-local legacy evidence >=.90"},
              "limitations":["Machine transcript corrections are approximate, not human ground truth",
                  "Pauses and ASR punctuation indicate candidate sentence/clause boundaries, not proof",
                  "Energy and speaker embeddings cannot prove absence of music/reverb or identity",
                  "New full run has a fixed 80/10/10 temporal split independent of pilot model selection"]}
    DATA.mkdir(parents=True,exist_ok=True)
    policy_path = DATA/"screening_policy.json"
    if policy_path.exists() and json.loads(policy_path.read_text()) != policy:
        raise ValueError("Full screening policy changed; use a new version")
    write_json(policy_path,policy)
    policy_sha = digest(policy_path)
    for source, info in audit["sources"].items():
        if digest(PROJECT/"raw"/source) != info["sha256"]:
            raise ValueError("Source changed since initial audit: " + source)
    embeddings = json.loads((HOME/"data/speaker_embeddings.json").read_text())
    vectors = np.asarray(list(embeddings.values()),np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
    center = np.median(vectors,axis=0); center /= np.linalg.norm(center)
    from vieneu._v3_turbo_engine.speaker.onnx_extractor import OnnxSpeakerEncoder
    import onnxruntime as ort
    options = ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    encoder = OnnxSpeakerEncoder(str(PROJECT/"model/speaker_encoder.onnx"),sess_options=options)
    from faster_whisper import WhisperModel
    whisper = WhisperModel("large-v3",device="cuda",compute_type="int8_float16",cpu_threads=4,
                           download_root=str(PROJECT/"models/asr"))
    cache_dir = DATA/"source_asr"; cache_dir.mkdir(exist_ok=True)
    recut_cache = DATA/"recut_asr"; recut_cache.mkdir(exist_ok=True)
    block_cache_dir=DATA/"processed_blocks"; block_cache_dir.mkdir(exist_ok=True)
    audio_dir = DATA/"raw_audio"; audio_dir.mkdir(exist_ok=True)
    total_blocks = sum(math.ceil(v["duration"]/600) for v in audit["sources"].values())
    selected,decisions,pending,corrections,block_reports = [],{},[],[],[]
    processed = 0
    for source_index,(source,info) in enumerate(sorted(audit["sources"].items())):
        legacy = [r for r in original if r["source"] == source]
        for block in range(math.ceil(info["duration"]/600)):
            if args.max_blocks is not None and processed >= args.max_blocks:
                break
            block_cache=block_cache_dir/f"source-{source_index}-block-{block:04d}.json"
            if block_cache.exists():
                completed=json.loads(block_cache.read_text())
                if completed["policy_sha256"] != policy_sha or completed["source_sha256"] != info["sha256"]:
                    raise ValueError("Completed block cache provenance changed")
                for row in completed["accepted_rows"]:
                    path=audio_dir/row["file_name"]
                    if str(path) != row["audio_path"] or digest(path) != row["audio_sha256"]:
                        raise ValueError("Completed block audio changed")
                selected.extend(completed["accepted_rows"])
                decisions.update(completed["decisions"])
                pending.extend(completed["pending"])
                corrections.extend(completed["corrections"])
                block_reports.append(completed["report"]); processed += 1
                record_progress(block_reports,selected,pending,total_blocks)
                print("resumed "+str(block_cache),flush=True)
                continue
            block_started=time.monotonic()
            pending_before,corrections_before=len(pending),len(corrections)
            lower,upper = block*600,min((block+1)*600,info["duration"])
            usable_lower,usable_upper=lower+20,min((block+1)*600-20,info["duration"])
            if upper <= lower:
                continue
            with sf.SoundFile(PROJECT/"raw"/source) as handle:
                sr = handle.samplerate; handle.seek(round(lower*sr))
                wav = handle.read(round((upper-lower)*sr),dtype="float32",always_2d=True).mean(axis=1)
            hop = round(sr*.01)
            env = np.sqrt(np.mean(wav[:len(wav)//hop*hop].reshape(-1,hop)**2,axis=1))
            cache = cache_dir/f"source-{source_index}-block-{block:04d}.json"
            if not cache.exists():
                previous_dir=HOME/"data_versions/full-v3"
                previous_cache=previous_dir/"source_asr"/cache.name
                previous_policy=previous_dir/"screening_policy.json"
                if previous_cache.exists() and previous_policy.exists():
                    old_policy=json.loads(previous_policy.read_text())
                    old_check=json.loads(previous_cache.read_text())
                    if old_policy["asr"] == policy["asr"] and old_check["policy_sha256"] == digest(previous_policy) and old_check["source_sha256"] == info["sha256"] and old_check["start"] == lower and old_check["end"] == upper:
                        write_json(cache,{**old_check,"policy_sha256":policy_sha,
                                          "reused_source_asr_from":str(previous_cache)})
            if cache.exists():
                check = json.loads(cache.read_text())
                if check["policy_sha256"] != policy_sha or check["source_sha256"] != info["sha256"]:
                    raise ValueError("ASR cache provenance changed")
            else:
                start_time=time.monotonic()
                owned_words, saved_segments = [], []
                for core_start,core_end,read_start,read_end in asr_windows(len(wav)/sr):
                    window_cache=cache_dir/(cache.stem+f"-window-{int(core_start):04d}.json")
                    if window_cache.exists():
                        window=json.loads(window_cache.read_text())
                        if window["policy_sha256"] != policy_sha or window["source_sha256"] != info["sha256"]:
                            raise ValueError("Window ASR cache provenance changed")
                    else:
                        chunk=wav[round(read_start*sr):round(read_end*sr)]
                        segments,_=whisper.transcribe(soxr.resample(chunk,sr,16000),
                            language="vi",beam_size=5,word_timestamps=True,condition_on_previous_text=False,
                            vad_filter=True,vad_parameters={"min_speech_duration_ms":100,
                                "min_silence_duration_ms":200,"speech_pad_ms":200},initial_prompt=PROMPT)
                        parts=list(segments)
                        window={"policy_sha256":policy_sha,"source_sha256":info["sha256"],
                            "core_start":core_start,"core_end":core_end,
                            "words":[{"word":w.word,"start":float(w.start)+read_start,
                                "end":float(w.end)+read_start,"probability":float(w.probability),
                                "logprob":float(p.avg_logprob),"no_speech_prob":float(p.no_speech_prob),
                                "compression_ratio":float(p.compression_ratio)}
                                for p in parts for w in (p.words or [])
                                if core_start <= (w.start+w.end)/2+read_start < core_end],
                            "segments":[{"text":p.text,"start":p.start+read_start,"end":p.end+read_start}
                                for p in parts]}
                        write_json(window_cache,window)
                    owned_words.extend(window["words"]); saved_segments.extend(window["segments"])
                check={"source":source,"start":lower,"end":upper,"source_sha256":info["sha256"],
                       "policy_sha256":policy_sha,"asr_wall_sec":time.monotonic()-start_time,
                       "words":sorted(owned_words,key=lambda w:w["start"]),"segments":saved_segments}
                write_json(cache,check)
            words=check["words"]
            if any(not 0 <= w["start"] <= w["end"] <= len(wav)/sr+.1 for w in words):
                raise ValueError("Invalid ASR source timestamps")
            if any(a["start"] > b["start"] for a,b in zip(words,words[1:])):
                raise ValueError("ASR words are not ordered")
            spans,unresolved=natural_spans(words,env,len(wav)/sr)
            pending.extend({**p,"source":source,"start":p["start"]+lower,"end":p["end"]+lower}
                           for p in unresolved)
            for old in legacy:
                midpoint=(old["start"]+old["end"])/2
                if lower <= midpoint < upper:
                    overlaps=[w for w in words if old["start"]-.1 <= (w["start"]+w["end"])/2+lower <= old["end"]+.1]
                    proposed,edits=repair_in_context(" ".join(w["word"].strip() for w in overlaps),old["text"])
                    corrections.append({"file_name":old["file_name"],"source":source,
                        "start":old["start"],"end":old["end"],"original":old["text"],
                        "fresh_asr_proposal":proposed,"alias_edits":edits,
                        "needs_original_boundary_review":True,"human_clip_review":False})
            accepted_before=len(selected)
            for index,span in enumerate(spans):
                start,end=lower+span["start"],lower+span["end"]
                evidence_rows=[r for r in legacy if r["end"] > start-1.0 and r["start"] < end+1.0]
                legacy_text=" ".join(r["text"] for r in evidence_rows)
                text,edits=repair_in_context(span["text"],legacy_text)
                if start < usable_lower or end > usable_upper:
                    pending.append({"source":source,"start":start,"end":end,"text":text,
                                    "reason":"fixed_split_boundary_guard"})
                    continue
                probabilities=[w["probability"] for w in span["words"]]
                evidence=lexical_evidence(text,legacy_text)
                reasons=[]
                if not text or not tokens(text): reasons.append("empty_transcript")
                if np.mean(probabilities) < .80:
                    reasons.append("uncertain_words_need_listening")
                if min(w["logprob"] for w in span["words"]) < -.85 or max(w["no_speech_prob"] for w in span["words"]) > .3 or max(w["compression_ratio"] for w in span["words"]) > 2.6:
                    reasons.append("asr_segment_uncertain")
                clip=wav[round(span["start"]*sr):round(span["end"]*sr)]
                quality=audio_metrics(clip,sr)
                if quality["rms"] < .002 or quality["clipped_fraction"] > .005:
                    reasons.append("silence_or_clipping")
                emb=np.asarray(encoder.embed(clip,sr),np.float32)
                similarity=float(emb/np.linalg.norm(emb)@center)
                investigation=None
                if similarity < audit["speaker_threshold"]:
                    context=wav[max(0,round((span["start"]-4)*sr)):min(len(wav),round((span["end"]+4)*sr))]
                    context_emb=np.asarray(encoder.embed(context,sr),np.float32)
                    context_similarity=float(context_emb/np.linalg.norm(context_emb)@center)
                    investigation={"clip_similarity":similarity,"context_similarity":context_similarity,
                                   "source_identity":"Same speaker confirmed by user; no automatic identity rejection"}
                    if context_similarity < audit["speaker_threshold"]:
                        reasons.append("unresolved_speaker_or_quality_outlier_listen")
                diagnostic={"source":source,"start":start,"end":end,"text":text,
                    "asr_evidence":evidence,"mean_word_probability":float(np.mean(probabilities)),
                    "speaker_investigation":investigation,"quality":quality,
                    "emotion_tokens":EMOTION.findall(text),"human_clip_review":False}
                if reasons:
                    pending.append({**diagnostic,"reasons":reasons}); continue
                name=f"full_s{source_index}_b{block:04d}_c{index:04d}.flac"
                path=audio_dir/name
                if not path.exists(): sf.write(path,clip,sr,subtype="PCM_24")
                else:
                    stored,stored_sr=sf.read(path,dtype="float32")
                    if stored_sr != sr or stored.shape != clip.shape or not np.allclose(stored,clip,atol=1.3e-7,rtol=0):
                        raise ValueError("Refusing to overwrite a changed full-corpus clip")
                row={**diagnostic,"file_name":name,"audio_path":str(path),"text":text,
                     "audio_sha256":digest(path),"duration":len(clip)/sr,"sample_rate":sr,"channels":1,
                     "speaker_similarity":similarity,"flags":[],"hard_errors":[],"transcript_edits":edits,
                     "word_timing_evidence":span["words"],"legacy_evidence_files":[r["file_name"] for r in evidence_rows]}
                recut_path=recut_cache/(name+".json")
                if recut_path.exists():
                    recut_check=json.loads(recut_path.read_text())
                    if recut_check["audio_sha256"] != row["audio_sha256"] or recut_check["policy_sha256"] != policy_sha:
                        raise ValueError("Recut ASR cache changed")
                else:
                    segments,_=whisper.transcribe(soxr.resample(clip,sr,16000),language="vi",beam_size=5,
                        word_timestamps=True,condition_on_previous_text=False,vad_filter=False,initial_prompt=PROMPT)
                    parts=list(segments)
                    recut_words=[w for part in parts for w in (part.words or [])]
                    recut_check={"text":repair(" ".join(p.text.strip() for p in parts))[0],
                        "mean_word_probability":float(np.mean([w.probability for w in recut_words])) if recut_words else 0,
                        "min_word_probability":min((w.probability for w in recut_words),default=0),
                        "audio_sha256":row["audio_sha256"],"policy_sha256":policy_sha,
                        "words":[{"word":w.word,"start":w.start,"end":w.end,"probability":w.probability}
                                 for w in recut_words]}
                    write_json(recut_path,recut_check)
                recut_text,recut_edits=repair_in_context(recut_check["text"],legacy_text)
                expected,recognized=tokens(text),tokens(recut_text)
                recut_evidence=lexical_evidence(recut_text,legacy_text)
                accepted,agreement,failures,exact_consensus=recut_acceptance(expected,recognized,recut_check,recut_evidence)
                row["recut_asr_check"]={**recut_check,"canonical_text":recut_text,"agreement":agreement,
                                        "legacy_evidence":recut_evidence,"exact_high_confidence_consensus":exact_consensus}
                if not accepted:
                    pending.append({**row,"reasons":["recut_asr_edges_or_words_need_listening"],"recut_failure_details":failures})
                    continue
                # Keep the short-clip ASR punctuation and words only after a second
                # transcript agrees; leave unresolved differences in the review queue.
                row["source_asr_text"]=text
                row["text"]=text=recut_text
                row["transcript_edits"] += recut_edits
                row["emotion_tokens"]=EMOTION.findall(text)
                row["elongation_candidates"]=[{"word":w["word"],"duration_sec":w["end"]-w["start"]}
                    for w in span["words"] if w["end"]-w["start"]>=.45 and re.fullmatch(r"[aàáảãạăâeèéẻẽẹêiìíỉĩịoòóỏõọôơuùúủũụư]+[.!?…]*",w["word"].strip(),re.I)]
                selected.append(row)
                decisions[name]={"fingerprint":fingerprint(row),"decision":"machine_accept",
                    "review_mode":"automatic_approximate","human_clip_review":False,
                    "speaker_source_confirmed_by_user":True,"asr_agreement_passed":True,
                    "audio_screen_passed":True,"boundary_screen_passed":True,"corrected_text":text}
            processed += 1
            block_report={"source":source,"block":block,"start":lower,"end":upper,
                "asr_words":len(words),"candidate_spans":len(spans),"accepted":len(selected)-accepted_before,
                "unresolved_boundaries":len(unresolved),"asr_wall_sec":check["asr_wall_sec"],
                "block_wall_sec":time.monotonic()-block_started}
            block_reports.append(block_report)
            new_rows=selected[accepted_before:]
            write_json(block_cache,{"source_sha256":info["sha256"],"policy_sha256":policy_sha,
                "report":block_report,"accepted_rows":new_rows,
                "decisions":{r["file_name"]:decisions[r["file_name"]] for r in new_rows},
                "pending":pending[pending_before:],"corrections":corrections[corrections_before:]})
            record_progress(block_reports,selected,pending,total_blocks)
            print(json.dumps(block_report),flush=True)
        if args.max_blocks is not None and processed >= args.max_blocks: break
    covered={r["file_name"] for r in corrections}
    for old in original:
        if old["file_name"] not in covered:
            proposed,edits=repair(old["text"])
            corrections.append({"file_name":old["file_name"],"source":old["source"],"start":old["start"],
                "end":old["end"],"original":old["text"],"fresh_asr_proposal":None,
                "alias_only_proposal":proposed,"alias_edits":edits,
                "reason":"split_guard_or_unprocessed_block","human_clip_review":False})
    write_json(DATA/"corrected_transcripts.json",corrections)
    write_json(DATA/"pending_review.json",pending)
    emotion_rows=[r for r in selected if r["emotion_tokens"] or r.get("elongation_candidates")]
    write_json(DATA/"emotion_review.json",{"human_listening_pending":True,
        "clips":[{"file_name":r["file_name"],"audio_path":r["audio_path"],"text":r["text"],
                  "source":r["source"],"start":r["start"],"end":r["end"],
                  "tokens":r["emotion_tokens"],"elongation_candidates":r.get("elongation_candidates",[])}
                 for r in emotion_rows],
        "limitations":"Word timestamps alone do not prove a sustained vowel; listen to the original audio. No invented AAA labels."})
    report={"review_mode":"automatic_approximate","human_clip_review":False,"blocks_done":processed,
            "blocks_total":total_blocks,"original_transcripts_accounted_for":len(corrections),
            "accepted_clips":len(selected),"usable_hours":sum(r["duration"] for r in selected)/3600,
            "sources":{s:{"clips":sum(r["source"]==s for r in selected),
                "hours":sum(r["duration"] for r in selected if r["source"]==s)/3600} for s in audit["sources"]},
            "pending_segments":len(pending),"emotion_clips":sum(bool(r["emotion_tokens"]) for r in selected),
            "emotion_tokens":dict(collections.Counter(t.casefold() for r in selected for t in r["emotion_tokens"])),
            "emotion_word_durations_sec":[{"text":r["text"],"file_name":r["file_name"],
                "durations":[w["end"]-w["start"] for w in r["word_timing_evidence"] if EMOTION.search(w["word"])]}
                for r in selected if r["emotion_tokens"]],"ready_for_encoding":False}
    with (DATA/"transcript_changes.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.writer(handle); writer.writerow(["file_name","original","fresh_proposal","needs_listening"])
        for row in corrections: writer.writerow([row["file_name"],row["original"],row.get("fresh_asr_proposal") or row.get("alias_only_proposal"),True])
    if args.max_blocks is None:
        if processed != total_blocks: raise ValueError("Not all source blocks were processed")
        report["ready_for_encoding"] = report["usable_hours"] >= 6 and all(v["hours"] >= audit["sources"][s]["clip_hours"]*.65 for s,v in report["sources"].items())
        if report["ready_for_encoding"]:
            write_json(DATA/"queue.json",selected); write_json(DATA/"decisions.json",decisions)
    write_json(DATA/"correction_report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k != "emotion_word_durations_sec"},ensure_ascii=False,indent=2),flush=True)
    if args.max_blocks is None and not report["ready_for_encoding"]:
        raise ValueError("Full-corpus coverage gate closed; inspect pending_review.json, never train a small fallback")


if __name__ == "__main__":
    main()
