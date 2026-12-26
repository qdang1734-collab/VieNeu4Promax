"""Auditable long-text inference with meaning-based chunking, silence-aware joining,
4-stage pronunciation logging, and V4 legacy A/B comparison mode."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional when only split_text/join_chunks are used
    sf = None

from common import HOME, PROJECT, digest, write_json

MAX_TEXT_CHARS = 50000
VALID_PROFILES = ("v5_natural", "v4_legacy")

# Split paragraphs while keeping newline separators so we can distinguish single
# newlines, standard paragraph breaks (\n\n), and scene breaks (\n\n\n+).
_PARA_SPLIT_RE = re.compile(r"(\r?\n(?:\s*\r?\n)*)")
_SCENE_SEP_RE = re.compile(r"^\s*(?:\*{3,}|-{3,}|={3,}|~{3,})\s*$")


@dataclass(frozen=True)
class PauseConfig:
    """Configurable pause durations (seconds) by punctuation and transition type."""

    profile: str = "v5_natural"
    minor: float = 0.10
    sentence: float = 0.28
    sentence_question: float = 0.31
    sentence_exclamation: float = 0.31
    sentence_ellipsis: float = 0.34
    para: float = 0.29            # Light paragraph / thought transition (260-320 ms vs legacy 420 ms)
    speaker_change: float = 0.48  # Longer pause for dialogue speaker turn change
    scene_break: float = 0.65
    level_consistency: bool = True
    max_level_nudge_db: float = 2.5
    edge_soften_s: float = 0.004
    edge_quiet_threshold: float = 0.015

    def pause_for_gap(self, gap: str) -> float:
        mapping = {
            "minor": self.minor,
            "sentence": self.sentence,
            "sentence_question": self.sentence_question,
            "sentence_exclamation": self.sentence_exclamation,
            "sentence_ellipsis": self.sentence_ellipsis,
            "para": self.para,
            "thought_shift": self.para,
            "speaker_change": self.speaker_change,
            "scene_break": self.scene_break,
        }
        pause = float(mapping.get(gap, self.sentence))
        if gap in ("para", "thought_shift", "speaker_change") and os.getenv("V4_PARAGRAPH_MS"):
            ms = int(os.environ["V4_PARAGRAPH_MS"])
            if not 0 <= ms <= 1500:
                raise ValueError("V4_PARAGRAPH_MS outside 0..1500")
            pause = ms / 1000.0
        return max(0.0, pause)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_pause_config(
    profile: str = "v5_natural",
    sentence_pause: float = 0.28,
    overrides: Optional[Union[PauseConfig, Mapping[str, Any]]] = None,
) -> PauseConfig:
    """Resolve pause & join configuration for ``v4_legacy`` or ``v5_natural``."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {VALID_PROFILES}")
    if isinstance(overrides, PauseConfig):
        return overrides

    sp = float(sentence_pause)
    if not (math.isfinite(sp) and 0.0 <= sp <= 2.0):
        raise ValueError(f"Invalid sentence_pause: {sentence_pause!r}")

    if profile == "v4_legacy":
        base = dict(
            profile="v4_legacy",
            minor=0.08,
            sentence=sp,
            sentence_question=sp,
            sentence_exclamation=sp,
            sentence_ellipsis=sp,
            para=round(sp + 0.14, 4),          # 0.42s (420 ms) when sentence_pause=0.28
            speaker_change=round(sp + 0.14, 4),
            scene_break=round(sp + 0.14, 4),
            level_consistency=False,
            max_level_nudge_db=0.0,
            edge_soften_s=0.003,
            edge_quiet_threshold=0.010,
        )
    else:
        base = dict(
            profile="v5_natural",
            minor=0.10,
            sentence=sp,
            sentence_question=round(sp + 0.03, 4),
            sentence_exclamation=round(sp + 0.03, 4),
            sentence_ellipsis=round(sp + 0.06, 4),
            para=0.29,                         # Light thought shift: 260-320 ms target (Gop_y_V4.txt)
            speaker_change=0.48,               # Keep longer pause on speaker change
            scene_break=0.65,
            level_consistency=True,
            max_level_nudge_db=2.5,
            edge_soften_s=0.004,
            edge_quiet_threshold=0.015,
        )

    if overrides:
        for key, val in overrides.items():
            if key not in base:
                raise ValueError(f"Unknown pause_config key: {key!r}")
            if key in ("profile", "level_consistency"):
                base[key] = val
            else:
                fval = float(val)
                if not (math.isfinite(fval) and 0.0 <= fval <= 5.0):
                    raise ValueError(f"Invalid pause_config[{key!r}]={val!r}")
                base[key] = fval
    return PauseConfig(**base)


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Bạn chưa nhập văn bản cần đọc.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            f"Văn bản có {len(text):,} ký tự, vượt giới hạn {MAX_TEXT_CHARS:,} ký tự mỗi lần đọc."
        )


def _split_paragraphs_with_breaks(text: str) -> List[Tuple[str, int]]:
    """Return list of ``(paragraph_text, blank_lines_before)`` preserving all words."""
    stripped = text.strip()
    if not stripped:
        return []
    tokens = _PARA_SPLIT_RE.split(stripped)
    out: List[Tuple[str, int]] = []
    pending_blanks = 0
    for tok in tokens:
        if not tok:
            continue
        if _PARA_SPLIT_RE.fullmatch(tok):
            nl_count = tok.count("\n")
            pending_blanks = max(0, nl_count - 1)
            continue
        para = tok.strip()
        if not para:
            continue
        out.append((para, pending_blanks))
        pending_blanks = 0
    return out


def split_text(
    text: str,
    max_chars: int,
    *,
    profile: str = "v5_natural",
    dict_path: Optional[Union[str, Path]] = None,
    protected_phrases: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Split text into speakable chunks with gap transition labels.

    - ``v4_legacy``: exact legacy splitting and ``para``/``sentence``/``minor`` gaps.
    - ``v5_natural``: meaning-based splitting protecting person names, multi-word
      English phrases, and breath/clause groups, plus richer transition gaps
      (``para`` for light thought shift, ``speaker_change``, ``scene_break``,
      ``sentence_question``, ``sentence_exclamation``, ``sentence_ellipsis``,
      ``sentence``, ``minor``).
    - Always enforces exact word/punctuation preservation against the input text.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {VALID_PROFILES}")

    from vieneu_utils.phonemize_text import _normalized_sentences_by_para
    from vieneu_utils.core_utils import (
        pack_sentences_into_chunks,
        _classify_gap,
        classify_gap_detailed,
    )

    chunks: List[str] = []
    gaps: List[str] = []

    if profile == "v4_legacy":
        for sentences in _normalized_sentences_by_para(text, skip_normalize=True):
            parts = pack_sentences_into_chunks(sentences, max_chars=max_chars)
            if chunks and parts:
                gaps.append("para")
            for i, part in enumerate(parts):
                if i:
                    gaps.append(_classify_gap(parts[i - 1]))
                chunks.append(part)
    else:
        phrases: List[str] = []
        try:
            from text_pipeline import protected_phrases as dict_protected_phrases

            phrases.extend(dict_protected_phrases(dict_path=dict_path))
        except Exception:
            pass
        if protected_phrases:
            phrases.extend(str(p) for p in protected_phrases if str(p).strip())

        for para_text, blank_lines in _split_paragraphs_with_breaks(text):
            sent_groups = _normalized_sentences_by_para(para_text, skip_normalize=True)
            sentences = [s for grp in sent_groups for s in grp]
            parts = pack_sentences_into_chunks(
                sentences,
                max_chars=max_chars,
                protected_phrases=phrases,
                protect_names=True,
            )
            if not parts:
                continue
            if chunks:
                is_scene = blank_lines >= 2 or bool(_SCENE_SEP_RE.match(chunks[-1]))
                gap_type = classify_gap_detailed(
                    chunks[-1],
                    parts[0],
                    is_para=True,
                    blank_lines=2 if is_scene else blank_lines,
                )
                gaps.append(gap_type)
            for i, part in enumerate(parts):
                if i:
                    gaps.append(
                        classify_gap_detailed(parts[i - 1], part, is_para=False)
                    )
                chunks.append(part)

    # Preserve the source text and every punctuation mark in the chunk plan.
    if " ".join(text.split()) != " ".join(" ".join(chunks).split()):
        raise ValueError(
            "SDK splitter altered source text; review this input before generation"
        )
    return chunks, gaps


def _active_speech_rms(wav: np.ndarray, sr: int) -> Optional[float]:
    """Measure active-speech RMS ignoring silent edges/pauses (never peak normalization)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = max(1, int(round(sr * 0.01)))
    n = len(x) // hop
    if n == 0:
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        return rms if rms > 0.002 else None
    frames = x[: n * hop].reshape(n, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_env = float(np.max(env))
    if peak_env < 0.003:
        return None
    thresh = max(0.002, peak_env * (10.0 ** (-25.0 / 20.0)))
    active = env[env > thresh]
    if active.size == 0:
        return None
    return float(np.median(active))


def join_chunks(
    wavs: Sequence[np.ndarray],
    gaps: Sequence[str],
    sr: int,
    sentence_pause: float,
    *,
    profile: str = "v5_natural",
    pause_config: Optional[Union[PauseConfig, Mapping[str, Any]]] = None,
    level_consistency: Optional[bool] = None,
    return_diagnostics: bool = False,
):
    """Join chunk waveforms with silence-aware pause padding and tail preservation.

    - Measures EXISTING leading/trailing silence via ``pause_pad_samples`` so we
      NEVER double-pad silence.
    - Preserves utterance endings and final consonants (never trims voiced tails;
      only softens already-quiet margins).
    - Optional gentle bounded active-speech level consistency (max +/-2.5 dB damped
      nudge toward document median active RMS; never per-chunk peak normalization).
    - NEVER globally speeds up or time-stretches audio (``speed_factor = 1.0``).
    """
    from vieneu_utils.core_utils import measure_join_silence, pause_pad_samples

    cfg = resolve_pause_config(
        profile=profile,
        sentence_pause=sentence_pause,
        overrides=pause_config,
    )
    do_level = cfg.level_consistency if level_consistency is None else bool(level_consistency)

    diagnostics: Dict[str, Any] = {
        "profile": cfg.profile,
        "pause_config": cfg.to_dict(),
        "chunk_count": len(wavs),
        "boundaries": [],
        "chunk_gain_db": [],
        "level_consistency_applied": False,
        "peak_normalization_applied": False,
        "time_stretch_applied": False,
        "speed_factor": 1.0,
        "tail_trimmed": False,
    }

    if not wavs:
        empty = np.array([], dtype=np.float32)
        return (empty, diagnostics) if return_diagnostics else empty

    arrays = [np.asarray(w, dtype=np.float32).reshape(-1).copy() for w in wavs]

    # Gentle bounded active-speech level consistency (never per-chunk peak normalization)
    gains_db = [0.0] * len(arrays)
    if do_level and len(arrays) >= 2 and cfg.max_level_nudge_db > 0:
        active_levels = [_active_speech_rms(a, sr) for a in arrays]
        valid_levels = [lvl for lvl in active_levels if lvl is not None and lvl > 0]
        if len(valid_levels) >= 2:
            ref_rms = float(np.median(valid_levels))
            for i, (arr, lvl) in enumerate(zip(arrays, active_levels)):
                if lvl is None or lvl <= 0:
                    continue
                delta_db = 20.0 * math.log10(ref_rms / lvl)
                # Damped 50% nudge bounded to +/- max_level_nudge_db to preserve natural dynamics
                nudge_db = float(np.clip(delta_db * 0.5, -cfg.max_level_nudge_db, cfg.max_level_nudge_db))
                peak = float(np.max(np.abs(arr))) if arr.size else 0.0
                if peak > 1e-6:
                    max_safe_db = 20.0 * math.log10(0.98 / peak)
                    nudge_db = min(nudge_db, max_safe_db)
                if abs(nudge_db) >= 0.05:
                    arrays[i] = (arr * (10.0 ** (nudge_db / 20.0))).astype(np.float32)
                    gains_db[i] = round(nudge_db, 3)
            diagnostics["level_consistency_applied"] = any(abs(g) > 0 for g in gains_db)
    diagnostics["chunk_gain_db"] = gains_db

    parts: List[np.ndarray] = []
    processed_chunks: List[np.ndarray] = []
    use_cosine = cfg.profile != "v4_legacy"

    for i, x in enumerate(arrays):
        # Keep all speech samples. Soften ONLY already-quiet margins so active
        # utterance endings / final consonants are NEVER clipped or attenuated.
        n = min(int(cfg.edge_soften_s * sr), len(x) // 2)
        if n > 0:
            if use_cosine:
                ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))).astype(np.float32)
            else:
                ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            if float(np.max(np.abs(x[:n]))) < cfg.edge_quiet_threshold:
                x[:n] *= ramp
            if float(np.max(np.abs(x[-n:]))) < cfg.edge_quiet_threshold:
                x[-n:] *= ramp[::-1]

        if i > 0:
            gap = gaps[i - 1] if i - 1 < len(gaps) else "sentence"
            target_pause = cfg.pause_for_gap(gap)
            prev_wav = processed_chunks[-1]
            pad_samples = pause_pad_samples(prev_wav, x, sr, target_pause)
            if pad_samples > 0:
                parts.append(np.zeros(pad_samples, dtype=np.float32))
            measured = measure_join_silence(prev_wav, x, sr, pad_samples=pad_samples)
            diagnostics["boundaries"].append(
                {
                    "between_chunks": [i - 1, i],
                    "gap_type": gap,
                    "target_pause_s": round(target_pause, 4),
                    **{k: round(v, 4) for k, v in measured.items()},
                }
            )

        processed_chunks.append(x)
        parts.append(x)

    joined = np.concatenate(parts) if parts else np.array([], dtype=np.float32)
    if return_diagnostics:
        return joined, diagnostics
    return joined


def waveform_warnings(wav, sr, text, max_frames):
    from audit import audio_metrics

    q = audio_metrics(wav, sr)
    warnings = []
    if q["rms"] < 0.002:
        warnings.append("near_silent")
    if q["clipped_fraction"] > 0.005:
        warnings.append("clipping")
    if len(wav) / sr >= max_frames / 12.5 - 0.08:
        warnings.append("global_frame_cap_possible_truncation")
    if q["edge_end_rms"] > max(0.01, q["rms"] * 0.3):
        warnings.append("active_tail_listen_for_truncation")
    if q["lead_s"] > 0.7 or q["tail_s"] > 0.9:
        warnings.append("long_edge_silence")
    rate = len(text.split()) / max(len(wav) / sr, 0.01)
    if rate > 10 or rate < 1:
        warnings.append("unusual_duration_listen_for_omission_or_repetition")
    return q, warnings


def asr_signals(expected, recognized):
    from collections import Counter
    from difflib import SequenceMatcher

    tokens = lambda s: re.findall(r"\w+", s.casefold())
    reference, hypothesis = tokens(expected), tokens(recognized)
    alignment = SequenceMatcher(None, reference, hypothesis, autojunk=False)
    warnings = []
    if alignment.ratio() < 0.85:
        warnings.append("asr_mismatch_listen")
    if reference[-3:] != hypothesis[-3:]:
        warnings.append("asr_final_words_mismatch_listen")
    if any(op in ("insert", "delete") for op, *_ in alignment.get_opcodes()):
        warnings.append("asr_possible_omission_or_extra_words_listen")
    triples = lambda words: Counter(
        tuple(words[i : i + 3]) for i in range(len(words) - 2)
    )
    expected_triples = triples(reference)
    if any(
        count > 1 and count > expected_triples[ngram]
        for ngram, count in triples(hypothesis).items()
    ):
        warnings.append("asr_possible_repetition_listen")
    return {
        "similarity": alignment.ratio(),
        "alignment": alignment.get_opcodes(),
        "warnings": warnings,
    }


def effective_repetition_penalty(text, penalty, policy):
    if policy not in ("preserve", "off"):
        raise ValueError("Unknown intentional repetition policy")
    repeated = bool(
        re.search(r"(?<!\w)(ủa|ơ|ồ|ôi|hả|à|ừ)\W+\1(?!\w)", text, re.I)
    )
    return min(penalty, 1.05) if policy == "preserve" and repeated else penalty


def _resolve_runtime_device_dtype(device: str, dtype: str) -> Tuple[str, str, str]:
    """Resolve runtime device, backend, and dtype safely (T4/Pascal/CPU aware)."""
    import torch

    cuda_ok = torch.cuda.is_available()
    dev = str(device or "auto").lower()
    if dev == "auto":
        dev = "cuda" if cuda_ok else "cpu"
    elif dev.startswith("cuda") and not cuda_ok:
        raise ValueError("Requested CUDA device for inference, but CUDA is unavailable")

    backend = "pytorch" if dev.startswith("cuda") else "auto"
    dt = str(dtype or "auto").lower()
    if dt == "auto":
        if dev.startswith("cuda"):
            # Never rely on emulated BF16 on T4 (CC 7.5) or Pascal (CC 6.1)
            try:
                native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                major, _ = torch.cuda.get_device_capability(0)
                native_bf16 = major >= 8
            dt = "bf16" if native_bf16 else "fp16"
        else:
            dt = "fp32"
    elif dt == "bf16" and dev.startswith("cuda"):
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            major, _ = torch.cuda.get_device_capability(0)
            native_bf16 = major >= 8
        if not native_bf16:
            raise ValueError(
                "Explicit dtype='bf16' requested on GPU without native BF16 support; "
                "use dtype='auto' or dtype='fp16' on T4."
            )
    return dev, backend, dt


def synthesize(
    text,
    model,
    seed=42,
    temperature=0.55,
    penalty=1.3,
    max_chars=200,
    pause=0.28,
    asr=False,
    chunk_seed_mode="shared",
    pitch_checks=True,
    repeat_policy="preserve",
    codec_path=None,
    profile="v5_natural",
    pronunciation_dict=None,
    pause_config=None,
    device="auto",
    dtype="auto",
):
    validate_text(text)
    if chunk_seed_mode not in ("shared", "vary"):
        raise ValueError("Unknown chunk seed mode")
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {VALID_PROFILES}")
    effective_repetition_penalty(text, penalty, repeat_policy)
    resolved_pause_cfg = resolve_pause_config(
        profile=profile, sentence_pause=pause, overrides=pause_config
    )

    import torch
    if sf is None:
        raise ImportError("soundfile is required for synthesize() WAV I/O")
    from vieneu import Vieneu
    from text_pipeline import prepare_text_stages, pronunciation_dict_info

    resolved_device, resolved_backend, resolved_dtype = _resolve_runtime_device_dtype(
        device, dtype
    )

    model = str(model)
    legacy = model == str(PROJECT / "model")
    if not legacy:
        path = Path(model).resolve()
        if not path.is_relative_to((HOME / "runs").resolve()) or path.name != "merged":
            raise ValueError("4Promax model must belong to an isolated training run")
        package = path.parent / "package.json"
        if not package.exists() or not json.loads(package.read_text()).get("supervised"):
            raise ValueError("No supervised model provenance")

    folder = HOME / "evaluation" / (
        time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    )
    folder.mkdir(parents=True)
    phones_log_path = folder / "phones_pre_infer.jsonl"

    chunks, gaps = split_text(
        text,
        max_chars,
        profile=profile,
        dict_path=pronunciation_dict,
    )
    if not chunks:
        raise ValueError("No speakable chunks")

    dict_meta = pronunciation_dict_info(
        pronunciation_dict, use_default=(profile != "v4_legacy")
    )

    torch.manual_seed(seed)
    if codec_path is None:
        local_codec = PROJECT / "assets/codec"
        weights = local_codec / "model-00001-of-00001.safetensors"
        if weights.is_file() and weights.stat().st_size > 1024:
            codec_path = local_codec
    codec_options = {"moss_tokenizer": str(codec_path)} if codec_path is not None else {}
    tts = Vieneu(
        mode="v3turbo",
        backbone_repo=model,
        backend=resolved_backend,
        device=resolved_device,
        dtype=resolved_dtype,
        max_batch_size=1,
        **codec_options,
    )
    sampling = {
        "temperature": temperature,
        "repetition_penalty": penalty,
        "top_k": 25,
        "top_p": 0.95,
        "max_new_frames": 450,
        "repetition_window": 64,
    }
    voice = "GiongRieng" if legacy else "VieNeu4Promax"
    speaker, codes = tts._resolve_ref(voice, None, False, False)
    wavs, results = [], []
    join_diagnostics: Dict[str, Any] = {}
    try:
        for i, chunk in enumerate(chunks):
            torch.manual_seed(seed if chunk_seed_mode == "shared" else seed + i)
            from vieneu_utils.core_utils import max_expected_frames

            # 4-stage pipeline + log phones_for_text BEFORE calling inference
            stages = prepare_text_stages(
                chunk,
                dict_path=pronunciation_dict,
                profile=profile,
                require_phonemes=True,
                log_path=phones_log_path,
                chunk_index=i,
            )
            phones = stages["phones_for_text"]
            cap = min(sampling["max_new_frames"], max_expected_frames(phones))
            request = {
                "phonemes": phones,
                "speaker_emb": speaker,
                "ref_codes": codes,
                "use_ref_codes": False,
            }
            options = {**sampling, "max_new_frames": cap}
            options["repetition_penalty"] = effective_repetition_penalty(
                chunk, penalty, repeat_policy
            )
            if tts._fused_available():
                wav = tts._get_batch_engine().generate_batch([request], **options)[0]
            else:
                wav = tts.engine.infer(**request, **options)
            if not len(wav) or not np.isfinite(wav).all():
                raise ValueError("Invalid generated waveform")
            path = folder / f"chunk-{i:04d}.wav"
            sf.write(path, wav, tts.sample_rate, subtype="PCM_24")
            q, warnings = waveform_warnings(
                wav, tts.sample_rate, chunk, sampling["max_new_frames"]
            )
            if len(wav) / tts.sample_rate >= cap / 12.5 - 0.08:
                warnings.append("phoneme_frame_cap_possible_truncation")
            results.append(
                {
                    "index": i,
                    "text": chunk,
                    "display_text": stages["display_text"],
                    "spoken_text": stages["spoken_text"],
                    "normalized_text": stages["normalized_text"],
                    "phones": phones,
                    "phones_for_text": phones,
                    "applied_pronunciation_rules": stages["applied_rules"],
                    "unapproved_pronunciation_matches": stages["unapproved_matches"],
                    "file": str(path),
                    "quality": q,
                    "warnings": warnings,
                    "duration": len(wav) / tts.sample_rate,
                    "effective_frame_cap": cap,
                    "effective_repetition_penalty": options["repetition_penalty"],
                }
            )
            if pitch_checks:
                from pitch import pitch_summary

                results[-1]["pitch"] = pitch_summary(
                    wav, tts.sample_rate, text=chunk
                )
            wavs.append(wav)

        joined, join_diagnostics = join_chunks(
            wavs,
            gaps,
            tts.sample_rate,
            pause,
            profile=profile,
            pause_config=resolved_pause_cfg,
            return_diagnostics=True,
        )
        output = folder / "output.wav"
        sf.write(output, joined, tts.sample_rate, subtype="PCM_24")
    finally:
        del tts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    from pitch import mark_pitch_drift

    pitch_report = mark_pitch_drift(results)
    if asr:
        from faster_whisper import WhisperModel
        import soxr

        transcriber = WhisperModel(
            "large-v3",
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            download_root=str(PROJECT / "models/asr"),
        )
        for row in results:
            wav, sr = sf.read(row["file"], dtype="float32")
            mono = wav.mean(axis=1) if wav.ndim == 2 else wav
            asr_audio = soxr.resample(mono, sr, 16000) if sr != 16000 else mono
            segments, _ = transcriber.transcribe(
                asr_audio,
                language="vi",
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=True,
            )
            recognized = " ".join(s.text for s in segments).strip()
            row["asr_text"] = recognized
            signals = asr_signals(row["text"], recognized)
            row["asr_token_similarity_warning_only"] = signals["similarity"]
            row["asr_alignment_warning_only"] = signals["alignment"]
            row["warnings"].extend(signals["warnings"])

    manifest = {
        "original_text": text,
        "display_text": text,
        "model": model,
        "variant": "legacy" if legacy else "4promax",
        "profile": profile,
        "device": resolved_device,
        "backend": resolved_backend,
        "dtype": resolved_dtype,
        "model_sha256": digest(Path(model) / "update/model.safetensors"),
        "seed": seed,
        "sampling": sampling,
        "max_chars": max_chars,
        "sentence_pause": pause,
        "pause_config": resolved_pause_cfg.to_dict(),
        "pronunciation_dict": dict_meta,
        "pronunciation_dict_fingerprint": dict_meta["fingerprint"],
        "pronunciation_dict_version": dict_meta["version"],
        "phones_pre_infer_log": str(phones_log_path),
        "chunks": results,
        "gaps": gaps,
        "join_diagnostics": join_diagnostics,
        "output": str(output),
        "human_review": "pending",
        "asr_is_warning_only": True,
        "ending_stretch": False,
        "time_stretch_applied": False,
        "speed_factor": 1.0,
        "pipeline_revision": 6,
        "intentional_repetition_policy": repeat_policy,
        "chunk_seed_mode": chunk_seed_mode,
        "pitch_checks": pitch_report,
        "speaker_anchor_fixed_for_document": True,
        "source_punctuation_preserved": True,
        "phoneme_punctuation_policy": "SDK punc_norm=False for ordinary text; SDK cue mapping for nonverbal cues",
    }
    write_json(folder / "generation.json", manifest)
    return str(output), str(folder / "generation.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(PROJECT / "model"))
    ap.add_argument("--text", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--asr", action="store_true")
    ap.add_argument("--chunk-seed-mode", choices=["shared", "vary"], default="shared")
    ap.add_argument("--repeat-policy", choices=["preserve", "off"], default="preserve")
    ap.add_argument("--profile", choices=list(VALID_PROFILES), default="v5_natural")
    ap.add_argument("--pronunciation-dict", default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    ap.add_argument("--sentence-pause", type=float, default=0.28)
    ap.add_argument("--thought-pause", type=float, default=None)
    ap.add_argument("--speaker-pause", type=float, default=None)
    ap.add_argument("--minor-pause", type=float, default=None)
    args = ap.parse_args()
    pause_overrides: Dict[str, Any] = {}
    if args.thought_pause is not None:
        pause_overrides["para"] = args.thought_pause
    if args.speaker_pause is not None:
        pause_overrides["speaker_change"] = args.speaker_pause
    if args.minor_pause is not None:
        pause_overrides["minor"] = args.minor_pause
    print(
        json.dumps(
            synthesize(
                text=args.text,
                model=args.model,
                seed=args.seed,
                pause=args.sentence_pause,
                asr=args.asr,
                chunk_seed_mode=args.chunk_seed_mode,
                repeat_policy=args.repeat_policy,
                profile=args.profile,
                pronunciation_dict=args.pronunciation_dict,
                pause_config=pause_overrides or None,
                device=args.device,
                dtype=args.dtype,
            ),
            ensure_ascii=False,
        )
    )
