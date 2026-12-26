"""GPU-aware local ASR backend (Faster Whisper) and external timestamped JSONL loader.

Design guarantees (Section 12):
- Supports `--asr-device auto|cpu|cuda` and `--asr-compute-type auto|int8|float16|int8_float16`.
- Prefers Faster Whisper when locally installed (`cpu` -> `int8`, T4 -> `float16` or `int8_float16`).
- Checks CTranslate2, CUDA, and cuDNN compatibility before GPU initialization.
- NEVER auto-downloads models; requires a local `--asr-model-dir` with `local_files_only=True`.
- In `auto` mode: logs and reports clearly whenever falling back to CPU.
- In `cuda` mode: FAILS LOUDLY on any CUDA/CTranslate2/cuDNN incompatibility (NO silent CPU fallback).
- Explicitly releases ASR model and GPU VRAM (`release_asr_model`) before training.
- Supports ingesting external timestamped transcript JSONL files directly.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.util
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from audio_diagnostics import resample_mono

logger = logging.getLogger("4promax.asr_engine")

VALID_ASR_DEVICES = ("auto", "cpu", "cuda")
VALID_ASR_COMPUTE_TYPES = ("auto", "int8", "float16", "int8_float16")


@dataclass
class AsrRuntimePlan:
    requested_device: str
    requested_compute_type: str
    resolved_device: str
    resolved_compute_type: str
    backend: str
    fallback_to_cpu: bool
    fallback_reason: Optional[str]
    cuda_device_count: int
    gpu_name: Optional[str]
    compute_capability: Optional[Tuple[int, int]]
    cudnn_available: Optional[bool]
    ctranslate2_supported_types: List[str]
    model_dir: Optional[str]
    local_files_only: bool = True

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        if self.compute_capability is not None:
            d["compute_capability"] = list(self.compute_capability)
        return d


def _probe_cudnn_available() -> Tuple[bool, str]:
    """Best-effort local cuDNN probe without touching network or modifying env."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            ver = torch.backends.cudnn.version()
            if ver:
                return True, f"torch.backends.cudnn version={ver}"
    except Exception:
        pass
    # Fallback library probe for Linux (Colab) and Windows
    candidates = (
        "libcudnn_ops.so.9",
        "libcudnn_ops_infer.so.8",
        "libcudnn.so.9",
        "libcudnn.so.8",
        "cudnn_ops64_9.dll",
        "cudnn_ops_infer64_8.dll",
        "cudnn64_9.dll",
        "cudnn64_8.dll",
    )
    for lib in candidates:
        try:
            ctypes.CDLL(lib)
            return True, f"loaded {lib}"
        except OSError:
            continue
    return False, "cuDNN runtime library not found"


def probe_asr_environment(
    *,
    ctranslate2_mod: Optional[Any] = None,
    torch_mod: Optional[Any] = None,
    faster_whisper_available: Optional[bool] = None,
    cudnn_probe: Optional[Callable[[], Tuple[bool, str]]] = None,
) -> Dict[str, object]:
    """Inspect Faster Whisper, CTranslate2, CUDA, GPU compute capability, and cuDNN."""
    fw_avail = (
        bool(faster_whisper_available)
        if faster_whisper_available is not None
        else importlib.util.find_spec("faster_whisper") is not None
    )

    ct2 = ctranslate2_mod
    if ct2 is None:
        try:
            import ctranslate2 as ct2  # type: ignore
        except Exception:
            ct2 = None

    th = torch_mod
    if th is None:
        try:
            import torch as th  # type: ignore
        except Exception:
            th = None

    cuda_count = 0
    ct2_cuda_types: List[str] = []
    ct2_cpu_types: List[str] = []
    ct2_version: Optional[str] = None
    if ct2 is not None:
        ct2_version = getattr(ct2, "__version__", "unknown")
        try:
            cuda_count = int(ct2.get_cuda_device_count())
        except Exception:
            cuda_count = 0
        try:
            ct2_cpu_types = sorted(str(x) for x in ct2.get_supported_compute_types("cpu"))
        except Exception:
            ct2_cpu_types = []
        if cuda_count > 0:
            try:
                ct2_cuda_types = sorted(str(x) for x in ct2.get_supported_compute_types("cuda"))
            except Exception:
                ct2_cuda_types = []

    gpu_name: Optional[str] = None
    cc: Optional[Tuple[int, int]] = None
    torch_cuda = False
    if th is not None:
        try:
            torch_cuda = bool(th.cuda.is_available())
            if torch_cuda:
                gpu_name = str(th.cuda.get_device_name(0))
                cap = th.cuda.get_device_capability(0)
                cc = (int(cap[0]), int(cap[1]))
                if cuda_count == 0 and ct2 is None:
                    cuda_count = int(th.cuda.device_count())
        except Exception:
            torch_cuda = False

    cudnn_fn = cudnn_probe or _probe_cudnn_available
    cudnn_ok, cudnn_detail = cudnn_fn() if (cuda_count > 0 or torch_cuda) else (False, "no CUDA device")

    return {
        "faster_whisper_installed": fw_avail,
        "ctranslate2_installed": ct2 is not None,
        "ctranslate2_version": ct2_version,
        "ctranslate2_cuda_device_count": cuda_count,
        "ctranslate2_cuda_compute_types": ct2_cuda_types,
        "ctranslate2_cpu_compute_types": ct2_cpu_types,
        "torch_cuda_available": torch_cuda,
        "gpu_name": gpu_name,
        "compute_capability": list(cc) if cc is not None else None,
        "cudnn_available": cudnn_ok,
        "cudnn_detail": cudnn_detail,
    }


def resolve_asr_runtime(
    device: str = "auto",
    compute_type: str = "auto",
    model_dir: Optional[Path] = None,
    *,
    env: Optional[Dict[str, object]] = None,
    require_model_dir: bool = False,
) -> AsrRuntimePlan:
    """Resolve ASR device & compute_type safely.

    - `cuda` + missing CUDA/CTranslate2-CUDA/cuDNN -> raises RuntimeError (NO silent fallback).
    - `auto` + missing CUDA/CTranslate2-CUDA/cuDNN -> falls back to CPU/int8 with clear warning.
    - Never permits downloading remote models (`local_files_only=True`).
    """
    if device not in VALID_ASR_DEVICES:
        raise ValueError(f"Invalid --asr-device {device!r}; expected one of {VALID_ASR_DEVICES}")
    if compute_type not in VALID_ASR_COMPUTE_TYPES:
        raise ValueError(f"Invalid --asr-compute-type {compute_type!r}; expected one of {VALID_ASR_COMPUTE_TYPES}")

    if model_dir is not None:
        mpath = Path(model_dir)
        if not mpath.exists():
            raise FileNotFoundError(
                f"Local ASR model directory does not exist: {mpath}. Auto-downloading ASR models is disabled."
            )
        model_dir_str: Optional[str] = str(mpath.resolve())
    else:
        if require_model_dir:
            raise ValueError("--asr-model-dir is required for local Faster Whisper ASR (auto-download is disabled).")
        model_dir_str = None

    info = env if env is not None else probe_asr_environment()
    cuda_count = int(info.get("ctranslate2_cuda_device_count") or 0)
    ct2_installed = bool(info.get("ctranslate2_installed"))
    fw_installed = bool(info.get("faster_whisper_installed"))
    cudnn_ok = bool(info.get("cudnn_available"))
    ct2_cuda_types = list(info.get("ctranslate2_cuda_compute_types") or [])
    ct2_cpu_types = list(info.get("ctranslate2_cpu_compute_types") or [])
    gpu_name = info.get("gpu_name")
    cc_raw = info.get("compute_capability")
    cc: Optional[Tuple[int, int]] = (int(cc_raw[0]), int(cc_raw[1])) if cc_raw else None

    def _cuda_blocker() -> Optional[str]:
        reasons = []
        if not fw_installed:
            reasons.append("faster_whisper is not installed")
        if not ct2_installed:
            reasons.append("ctranslate2 is not installed")
        if cuda_count <= 0:
            reasons.append("CTranslate2 detected 0 CUDA devices")
        if not cudnn_ok:
            reasons.append(f"cuDNN unavailable ({info.get('cudnn_detail', 'not found')})")
        return "; ".join(reasons) if reasons else None

    def _pick_cuda_compute_type() -> str:
        if compute_type != "auto":
            if ct2_cuda_types and compute_type not in ct2_cuda_types:
                raise RuntimeError(
                    f"Requested CUDA compute_type={compute_type!r} is unsupported by CTranslate2 on this GPU "
                    f"(supported: {ct2_cuda_types})."
                )
            return compute_type
        # Colab T4 is CC 7.5 -> prefer float16 (or int8_float16 if float16 unavailable)
        preferred = ["float16", "int8_float16", "int8", "float32"]
        if cc is not None and cc < (7, 0):
            preferred = ["int8_float16", "int8", "float32", "float16"]
        if ct2_cuda_types:
            for cand in preferred:
                if cand in ct2_cuda_types:
                    return cand
            return ct2_cuda_types[0]
        return "float16"

    def _pick_cpu_compute_type() -> str:
        if compute_type == "auto":
            if ct2_cpu_types and "int8" not in ct2_cpu_types:
                return ct2_cpu_types[0]
            return "int8"
        if compute_type in ("float16", "int8_float16"):
            if device == "cpu":
                raise RuntimeError(
                    f"Requested --asr-compute-type {compute_type!r} is not supported on CPU; use 'int8' or 'auto'."
                )
            return "int8"
        return compute_type

    if device == "cuda":
        blocker = _cuda_blocker()
        if blocker:
            raise RuntimeError(
                f"Explicit --asr-device cuda failed (no silent CPU fallback): {blocker}."
            )
        resolved_ct = _pick_cuda_compute_type()
        return AsrRuntimePlan(
            requested_device=device,
            requested_compute_type=compute_type,
            resolved_device="cuda",
            resolved_compute_type=resolved_ct,
            backend="faster_whisper",
            fallback_to_cpu=False,
            fallback_reason=None,
            cuda_device_count=cuda_count,
            gpu_name=str(gpu_name) if gpu_name else None,
            compute_capability=cc,
            cudnn_available=cudnn_ok,
            ctranslate2_supported_types=ct2_cuda_types,
            model_dir=model_dir_str,
            local_files_only=True,
        )

    if device == "cpu":
        resolved_ct = _pick_cpu_compute_type()
        return AsrRuntimePlan(
            requested_device=device,
            requested_compute_type=compute_type,
            resolved_device="cpu",
            resolved_compute_type=resolved_ct,
            backend="faster_whisper" if fw_installed else "unavailable",
            fallback_to_cpu=False,
            fallback_reason=None,
            cuda_device_count=cuda_count,
            gpu_name=str(gpu_name) if gpu_name else None,
            compute_capability=cc,
            cudnn_available=cudnn_ok,
            ctranslate2_supported_types=ct2_cpu_types,
            model_dir=model_dir_str,
            local_files_only=True,
        )

    # device == "auto"
    blocker = _cuda_blocker()
    if not blocker:
        resolved_ct = _pick_cuda_compute_type()
        return AsrRuntimePlan(
            requested_device=device,
            requested_compute_type=compute_type,
            resolved_device="cuda",
            resolved_compute_type=resolved_ct,
            backend="faster_whisper",
            fallback_to_cpu=False,
            fallback_reason=None,
            cuda_device_count=cuda_count,
            gpu_name=str(gpu_name) if gpu_name else None,
            compute_capability=cc,
            cudnn_available=cudnn_ok,
            ctranslate2_supported_types=ct2_cuda_types,
            model_dir=model_dir_str,
            local_files_only=True,
        )

    resolved_ct = _pick_cpu_compute_type()
    logger.warning(
        "ASR auto mode falling back to CPU (compute_type=%s) because CUDA is unavailable: %s",
        resolved_ct,
        blocker,
    )
    return AsrRuntimePlan(
        requested_device=device,
        requested_compute_type=compute_type,
        resolved_device="cpu",
        resolved_compute_type=resolved_ct,
        backend="faster_whisper" if fw_installed else "unavailable",
        fallback_to_cpu=True,
        fallback_reason=blocker,
        cuda_device_count=cuda_count,
        gpu_name=str(gpu_name) if gpu_name else None,
        compute_capability=cc,
        cudnn_available=cudnn_ok,
        ctranslate2_supported_types=ct2_cpu_types,
        model_dir=model_dir_str,
        local_files_only=True,
    )


class LocalFasterWhisperASR:
    """Wrapper around Faster Whisper enforcing local_files_only and explicit memory release."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        cpu_threads: int = 4,
        model_factory: Optional[Callable[..., Any]] = None,
        env: Optional[Dict[str, object]] = None,
    ):
        self.plan = resolve_asr_runtime(
            device=device,
            compute_type=compute_type,
            model_dir=model_dir,
            env=env,
            require_model_dir=True,
        )
        if model_factory is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore
            except Exception as exc:
                raise RuntimeError(
                    "faster_whisper is not installed locally. Install it explicitly in your runtime or use --transcripts JSONL."
                ) from exc
            model_factory = WhisperModel

        try:
            self.model = model_factory(
                str(self.plan.model_dir),
                local_files_only=True,
                device=self.plan.resolved_device,
                compute_type=self.plan.resolved_compute_type,
                cpu_threads=int(cpu_threads),
            )
        except Exception as exc:
            if self.plan.requested_device == "cuda":
                raise RuntimeError(
                    f"Failed to initialize Faster Whisper on CUDA ({self.plan.resolved_compute_type}); "
                    f"refusing silent CPU fallback: {exc}"
                ) from exc
            if self.plan.requested_device == "auto" and self.plan.resolved_device == "cuda":
                logger.warning("CUDA WhisperModel init failed (%s); falling back to CPU int8.", exc)
                self.plan.resolved_device = "cpu"
                self.plan.resolved_compute_type = "int8"
                self.plan.fallback_to_cpu = True
                self.plan.fallback_reason = f"CUDA init error: {exc}"
                self.model = model_factory(
                    str(self.plan.model_dir),
                    local_files_only=True,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=int(cpu_threads),
                )
            else:
                raise

    def transcribe_chunk(
        self,
        wav_mono: np.ndarray,
        sr: int,
        *,
        offset_sec: float = 0.0,
        language: str = "vi",
        word_timestamps: bool = True,
    ) -> List[Dict[str, object]]:
        """Transcribe one bounded audio chunk and return absolute-timestamped segment dicts."""
        if self.model is None:
            raise RuntimeError("ASR model has already been released.")
        audio_16k = resample_mono(wav_mono, sr, 16000)
        try:
            segments_iter, _ = self.model.transcribe(
                audio_16k,
                language=language,
                condition_on_previous_text=False,
                word_timestamps=word_timestamps,
            )
        except TypeError:
            segments_iter, _ = self.model.transcribe(
                audio_16k,
                language=language,
                condition_on_previous_text=False,
            )

        results: List[Dict[str, object]] = []
        for seg in segments_iter:
            start = float(getattr(seg, "start", seg["start"] if isinstance(seg, dict) else 0.0)) + float(offset_sec)
            end = float(getattr(seg, "end", seg["end"] if isinstance(seg, dict) else 0.0)) + float(offset_sec)
            text = str(getattr(seg, "text", seg["text"] if isinstance(seg, dict) else "")).strip()
            raw_words = getattr(seg, "words", seg.get("words") if isinstance(seg, dict) else None) or []
            words = []
            for w in raw_words:
                words.append(
                    {
                        "word": str(getattr(w, "word", w["word"] if isinstance(w, dict) else "")),
                        "start": float(getattr(w, "start", w["start"] if isinstance(w, dict) else 0.0)) + float(offset_sec),
                        "end": float(getattr(w, "end", w["end"] if isinstance(w, dict) else 0.0)) + float(offset_sec),
                        "probability": float(getattr(w, "probability", w.get("probability", 1.0) if isinstance(w, dict) else 1.0)),
                    }
                )
            results.append(
                {
                    "start": start,
                    "end": end,
                    "text": text,
                    "words": words,
                    "avg_logprob": getattr(seg, "avg_logprob", seg.get("avg_logprob") if isinstance(seg, dict) else None),
                    "no_speech_prob": getattr(seg, "no_speech_prob", seg.get("no_speech_prob") if isinstance(seg, dict) else None),
                }
            )
        return results

    def release(self) -> Dict[str, object]:
        """Explicitly drop ASR model reference and reclaim CPU/CUDA memory before training."""
        info = release_asr_model(self.model)
        self.model = None
        return info


def release_asr_model(model: Any) -> Dict[str, object]:
    """Release an ASR model reference and reclaim GPU VRAM (CUDA cache) cleanly."""
    cuda_cleared = False
    if model is not None:
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "unload_model"):
            try:
                inner.unload_model()
            except Exception:
                pass
        if hasattr(model, "unload_model"):
            try:
                model.unload_model()
            except Exception:
                pass
    del model
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            cuda_cleared = True
    except Exception:
        pass
    return {"released": True, "cuda_cache_cleared": cuda_cleared}


def load_external_transcripts(
    transcripts_path: Path,
    source_path: Path,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Load external timestamped JSONL transcript segments for a source file.

    Accepts either:
    - a directory containing `<source.stem>.jsonl` or `<source.name>.jsonl`, OR
    - a direct `.jsonl` file (optionally filtering by `source` field if present).

    Returns `(valid_segments, rejected_rows)` with explicit rejection reasons.
    """
    tpath = Path(transcripts_path)
    spath = Path(source_path)
    if tpath.is_dir():
        cand_stem = tpath / f"{spath.stem}.jsonl"
        cand_name = tpath / f"{spath.name}.jsonl"
        if cand_stem.is_file():
            jsonl_file = cand_stem
        elif cand_name.is_file():
            jsonl_file = cand_name
        else:
            raise FileNotFoundError(
                f"No timestamped JSONL found for {spath.name} in {tpath} (expected {cand_stem.name} or {cand_name.name})"
            )
    elif tpath.is_file():
        jsonl_file = tpath
    else:
        raise FileNotFoundError(f"Transcript path not found: {tpath}")

    segments: List[Dict[str, object]] = []
    rejected: List[Dict[str, object]] = []
    for line_no, raw_line in enumerate(jsonl_file.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            rejected.append(
                {
                    "source": spath.name,
                    "line_no": line_no,
                    "raw": raw_line[:200],
                    "rejection_reasons": [f"malformed_json:{exc.msg}"],
                }
            )
            continue
        if not isinstance(row, dict):
            rejected.append(
                {
                    "source": spath.name,
                    "line_no": line_no,
                    "rejection_reasons": ["non_object_jsonl_row"],
                }
            )
            continue
        row_source = row.get("source")
        if row_source and str(row_source) not in (spath.name, spath.stem):
            continue
        if "start" not in row or "end" not in row or "text" not in row:
            rejected.append(
                {
                    "source": spath.name,
                    "line_no": line_no,
                    "row": row,
                    "rejection_reasons": ["missing_required_timestamp_or_text_fields"],
                }
            )
            continue
        try:
            start = float(row["start"])
            end = float(row["end"])
        except (TypeError, ValueError):
            rejected.append(
                {
                    "source": spath.name,
                    "line_no": line_no,
                    "row": row,
                    "rejection_reasons": ["non_numeric_timestamps"],
                }
            )
            continue
        text = str(row["text"]).strip()
        if not text:
            rejected.append(
                {
                    "source": spath.name,
                    "line_no": line_no,
                    "original_start": start,
                    "original_end": end,
                    "rejection_reasons": ["empty_transcript"],
                }
            )
            continue
        segments.append(
            {
                "start": start,
                "end": end,
                "text": text,
                "words": row.get("words") or [],
                "confidence": row.get("confidence"),
                "avg_logprob": row.get("avg_logprob"),
                "no_speech_prob": row.get("no_speech_prob"),
            }
        )
    return segments, rejected


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe GPU/CPU ASR compatibility for Faster Whisper.")
    ap.add_argument("--asr-device", choices=VALID_ASR_DEVICES, default="auto")
    ap.add_argument("--asr-compute-type", choices=VALID_ASR_COMPUTE_TYPES, default="auto")
    ap.add_argument("--asr-model-dir", type=Path, default=None)
    args = ap.parse_args()

    env = probe_asr_environment()
    plan = resolve_asr_runtime(
        device=args.asr_device,
        compute_type=args.asr_compute_type,
        model_dir=args.asr_model_dir,
        env=env,
        require_model_dir=False,
    )
    print(json.dumps({"environment": env, "plan": plan.to_dict()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
