"""Shared helpers for VieNeu LoRA fine-tuning: path safety, precision resolution,
FP16 overflow guards, atomic verified checkpoints, resume validation, and Drive backup.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

PINNED_BASE_REPO = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
PINNED_BASE_REVISION = "61b85e3d937fbbacb387714180e8182823512523"
CHECKPOINT_FORMAT_VERSION = 2

REQUIRED_TRAINING_STATE_KEYS = (
    "optimizer",
    "scheduler",
    "grad_scaler",
    "global_step",
    "successful_update_steps",
    "epoch",
    "sample_index_in_epoch",
    "sampler_state",
    "best_val_loss",
    "early_stopping",
    "python_rng",
    "numpy_rng",
    "torch_rng",
    "cuda_rng",
    "precision",
    "dataset_fingerprint",
    "base_model_revision",
    "train_config",
    "pronunciation_dict_fingerprint",
    "pronunciation_dict_version",
)


class NonFiniteLossError(ValueError):
    """Raised when training or validation loss/metrics become NaN or Inf."""


class NonFiniteGradientError(ValueError):
    """Raised when non-finite or abnormal gradients occur without GradScaler recovery."""


class ConsecutiveOverflowError(RuntimeError):
    """Raised when FP16 gradient overflows hit the configured consecutive limit."""


class CheckpointError(ValueError):
    """Raised when a checkpoint is missing, incomplete, or fails integrity checks."""


class ResumeMismatchError(ValueError):
    """Raised when resuming with mismatched dataset, precision, base revision, or dict."""


def safe_path(p: str | os.PathLike, base: str | os.PathLike | None = None) -> Path:
    """Resolve ``p`` (relative to ``base``, default: the working directory) and refuse
    anything that escapes ``base``. The scripts run all their reads/writes through this,
    so a stray CLI argument can only touch files under the folder you launched them from."""
    root = os.path.realpath(str(base) if base else os.getcwd())
    full = os.path.realpath(os.path.join(root, os.path.normpath(str(p))))
    if os.path.commonpath([root, full]) != root:
        raise ValueError(f"Path {p!r} is outside the working directory {root!r}")
    return Path(full)


def sha256_file(path: str | os.PathLike) -> str:
    """Streamed SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    """Canonical SHA-256 hex digest of a JSON-serializable object."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json_atomic(path: str | os.PathLike, payload: Any) -> Path:
    """Atomically write JSON via a same-directory temp file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".tmp-{target.name}-{uuid.uuid4().hex[:8]}"
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(target))
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return target


def swap_dir_atomic(staged_dir: str | os.PathLike, target_dir: str | os.PathLike) -> Path:
    """Atomically promote ``staged_dir`` to ``target_dir`` on the same filesystem.

    Works safely on both Windows NTFS and POSIX without ever leaving ``target_dir``
    missing or half-written: if ``target_dir`` already exists, it is renamed aside first
    and restored automatically if promotion fails.
    """
    staged = Path(staged_dir)
    target = Path(target_dir)
    if not staged.is_dir():
        raise CheckpointError(f"Staged directory does not exist: {staged}")
    if not target.exists():
        os.rename(str(staged), str(target))
        return target
    backup = target.parent / f".old-{target.name}-{uuid.uuid4().hex[:8]}"
    os.rename(str(target), str(backup))
    try:
        os.rename(str(staged), str(target))
    except BaseException:
        try:
            if backup.exists() and not target.exists():
                os.rename(str(backup), str(target))
        except OSError:
            pass
        raise
    shutil.rmtree(backup, ignore_errors=True)
    return target


# ── Precision & Hardware Compatibility (Section 4) ──────────────────────────

@dataclasses.dataclass(frozen=True)
class PrecisionSpec:
    requested: str
    mode: str                                       # "fp16" | "bf16" | "fp32"
    device_type: str                                # "cuda" | "cpu"
    autocast_dtype: torch.dtype
    export_dtype: torch.dtype
    use_autocast: bool
    use_grad_scaler: bool
    native_bf16: bool
    compute_capability: Optional[Tuple[int, int]] = None
    gpu_name: Optional[str] = None
    master_dtype: torch.dtype = torch.float32

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested": self.requested,
            "mode": self.mode,
            "device_type": self.device_type,
            "autocast_dtype": str(self.autocast_dtype),
            "export_dtype": str(self.export_dtype),
            "master_dtype": str(self.master_dtype),
            "use_autocast": self.use_autocast,
            "use_grad_scaler": self.use_grad_scaler,
            "native_bf16": self.native_bf16,
            "compute_capability": list(self.compute_capability) if self.compute_capability else None,
            "gpu_name": self.gpu_name,
        }


def cuda_bf16_capabilities(
    device: Optional[str | torch.device] = None,
) -> Tuple[bool, Optional[Tuple[int, int]], Optional[str]]:
    """Inspect native CUDA BF16 support, compute capability, and device name.

    Native hardware BF16 requires SM >= 8.0 (Ampere/Ada/Hopper) AND
    ``torch.cuda.is_bf16_supported(including_emulation=False)``. Colab T4 is Turing
    (CC 7.5), which does NOT have native BF16 even when PyTorch 2.x returns True for
    ``is_bf16_supported()`` with default ``including_emulation=True``.
    """
    if not torch.cuda.is_available():
        return False, None, None
    idx: Optional[int] = None
    if isinstance(device, torch.device) and device.type == "cuda":
        idx = device.index
    elif isinstance(device, str) and device.startswith("cuda:"):
        try:
            idx = int(device.split(":", 1)[1])
        except ValueError:
            idx = None
    try:
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(idx))
    except Exception:
        return False, None, None
    try:
        name = str(torch.cuda.get_device_name(idx))
    except Exception:
        name = None
    if cap[0] < 8:
        return False, (cap[0], cap[1]), name
    try:
        supported = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        supported = bool(torch.cuda.is_bf16_supported())
    except Exception:
        supported = False
    return supported, (cap[0], cap[1]), name


def is_cuda_native_bf16_supported(device: Optional[str | torch.device] = None) -> bool:
    return cuda_bf16_capabilities(device)[0]


def normalize_precision_name(precision: str) -> str:
    key = str(precision or "auto").strip().lower()
    aliases = {
        "auto": "auto",
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp32": "fp32",
        "float32": "fp32",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported precision {precision!r}. Choose from: auto, fp16, bf16, fp32.")
    return aliases[key]


def resolve_precision(
    precision: str = "auto",
    device: Optional[str | torch.device] = None,
) -> PrecisionSpec:
    """Resolve ``auto|fp16|bf16|fp32`` for the target device without silent fallback.

    Rules:
    - CUDA + ``auto``: native BF16 (SM >= 8.0) -> ``bf16``; otherwise (e.g. T4 CC 7.5) -> ``fp16`` + GradScaler.
    - CUDA + explicit ``bf16`` on unsupported GPU -> raises ``ValueError`` (NEVER silent fallback).
    - CPU + ``auto`` or ``fp32`` -> ``fp32`` (no autocast, no GradScaler).
    - CPU + explicit ``fp16`` or ``bf16`` -> raises ``ValueError`` (NEVER silent fallback).
    """
    req = normalize_precision_name(precision)
    if device is None or str(device).strip().lower() == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = device if isinstance(device, torch.device) else torch.device(str(device))
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Device 'cuda' was requested, but CUDA is not available.")

    if dev.type == "cuda":
        native_bf16, cap, gpu_name = cuda_bf16_capabilities(dev)
        cap_str = f"{cap[0]}.{cap[1]}" if cap else "unknown"
        gpu_label = gpu_name or "CUDA GPU"
        if req == "auto":
            if native_bf16:
                return PrecisionSpec(
                    requested=req, mode="bf16", device_type="cuda",
                    autocast_dtype=torch.bfloat16, export_dtype=torch.bfloat16,
                    use_autocast=True, use_grad_scaler=False,
                    native_bf16=True, compute_capability=cap, gpu_name=gpu_name,
                )
            return PrecisionSpec(
                requested=req, mode="fp16", device_type="cuda",
                autocast_dtype=torch.float16, export_dtype=torch.float16,
                use_autocast=True, use_grad_scaler=True,
                native_bf16=False, compute_capability=cap, gpu_name=gpu_name,
            )
        if req == "fp16":
            return PrecisionSpec(
                requested=req, mode="fp16", device_type="cuda",
                autocast_dtype=torch.float16, export_dtype=torch.float16,
                use_autocast=True, use_grad_scaler=True,
                native_bf16=native_bf16, compute_capability=cap, gpu_name=gpu_name,
            )
        if req == "bf16":
            if not native_bf16:
                raise ValueError(
                    f"Explicit --precision bf16 is not supported on {gpu_label} "
                    f"(compute capability {cap_str}; native BF16 requires SM >= 8.0). "
                    "Refusing silent fallback; use --precision auto or --precision fp16."
                )
            return PrecisionSpec(
                requested=req, mode="bf16", device_type="cuda",
                autocast_dtype=torch.bfloat16, export_dtype=torch.bfloat16,
                use_autocast=True, use_grad_scaler=False,
                native_bf16=True, compute_capability=cap, gpu_name=gpu_name,
            )
        return PrecisionSpec(
            requested=req, mode="fp32", device_type="cuda",
            autocast_dtype=torch.float32, export_dtype=torch.float32,
            use_autocast=False, use_grad_scaler=False,
            native_bf16=native_bf16, compute_capability=cap, gpu_name=gpu_name,
        )

    # CPU path
    if req in ("auto", "fp32"):
        return PrecisionSpec(
            requested=req, mode="fp32", device_type="cpu",
            autocast_dtype=torch.float32, export_dtype=torch.float32,
            use_autocast=False, use_grad_scaler=False,
            native_bf16=False, compute_capability=None, gpu_name=None,
        )
    if req == "bf16":
        raise ValueError(
            "Explicit --precision bf16 is not supported on CPU (no native CUDA BF16 GPU). "
            "Refusing silent fallback; use --precision fp32 or --precision auto."
        )
    raise ValueError(
        "Explicit --precision fp16 with GradScaler requires a CUDA GPU. "
        "Refusing silent fallback; use --precision fp32 or --precision auto on CPU."
    )


def autocast_context(spec: PrecisionSpec):
    """Return the appropriate ``torch.amp.autocast`` context (or no-op for FP32)."""
    if not spec.use_autocast:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=spec.device_type, dtype=spec.autocast_dtype, enabled=True)


class _DisabledGradScaler:
    """Fallback no-op scaler when GradScaler is disabled on CPU-only environments."""

    def is_enabled(self) -> bool:
        return False

    def scale(self, outputs):
        return outputs

    def unscale_(self, optimizer) -> None:
        return None

    def step(self, optimizer, *args, **kwargs):
        return optimizer.step(*args, **kwargs)

    def update(self, new_scale=None) -> None:
        return None

    def get_scale(self) -> float:
        return 1.0

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        return None


def make_grad_scaler(
    spec: PrecisionSpec,
    *,
    init_scale: float = 65536.0,
    growth_factor: float = 2.0,
    backoff_factor: float = 0.5,
    growth_interval: int = 2000,
):
    """Build a properly configured ``torch.amp.GradScaler`` (enabled only for CUDA FP16)."""
    if not spec.use_grad_scaler or spec.device_type != "cuda" or not torch.cuda.is_available():
        return _DisabledGradScaler()
    try:
        return torch.amp.GradScaler(
            "cuda",
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            enabled=True,
        )
    except AttributeError:
        return torch.cuda.amp.GradScaler(
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            enabled=True,
        )


def assert_fp32_master_weights(
    model: torch.nn.Module,
    trainable_params: Optional[Iterable[torch.nn.Parameter]] = None,
) -> None:
    """Verify trainable master/LoRA weights and normalization layers stay in FP32."""
    bad: List[str] = []
    if trainable_params is not None:
        for idx, p in enumerate(trainable_params):
            if p.is_floating_point() and p.dtype != torch.float32:
                bad.append(f"trainable[{idx}]:{p.dtype}")
    for name, p in model.named_parameters():
        if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
            bad.append(f"{name}:{p.dtype}")
    norm_types = tuple(
        t for t in (torch.nn.LayerNorm, getattr(torch.nn, "RMSNorm", None)) if t is not None
    )
    for mod_name, mod in model.named_modules():
        if norm_types and isinstance(mod, norm_types):
            for p_name, p in mod.named_parameters(recurse=False):
                if p.is_floating_point() and p.dtype != torch.float32:
                    bad.append(f"{mod_name}.{p_name}:{p.dtype}")
    if bad:
        raise ValueError(
            "FP32 master/LoRA/norm weight invariant violated; found non-FP32 parameters: "
            + ", ".join(bad[:8])
        )


# ── FP16 Safety & Overflow Guard ────────────────────────────────────────────

@dataclasses.dataclass
class StepOutcome:
    stepped: bool
    overflow: bool
    grad_norm: Optional[float]
    abnormal_grad: bool
    scale_before: float
    scale_after: float
    consecutive_overflows: int
    total_overflows: int


def _scaler_found_inf(scaler: Any, optimizer: Any) -> Optional[bool]:
    """Read whether ``scaler.unscale_(optimizer)`` recorded inf/nan gradients."""
    attr = getattr(scaler, "found_inf", None)
    if isinstance(attr, bool):
        return attr
    per_opt = getattr(scaler, "_per_optimizer_states", None)
    if isinstance(per_opt, dict):
        opt_state = per_opt.get(id(optimizer))
        if isinstance(opt_state, dict):
            fmap = opt_state.get("found_inf_per_device")
            if isinstance(fmap, dict) and fmap:
                return any(bool(float(v.item()) > 0.0) for v in fmap.values())
    return None


def _compute_grad_l2_norm(params: Sequence[torch.nn.Parameter]) -> float:
    if not params:
        return 0.0
    norms = [torch.linalg.vector_norm(p.grad.detach().float()) for p in params if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms)).item())


class FP16StepGuard:
    """Manages FP16/BF16/FP32 optimizer stepping with strict overflow & NaN protection.

    Guarantees:
    - ``scaler.unscale_(optimizer)`` is ALWAYS executed before ``clip_grad_norm_``.
    - Overflow detection inspects both ``found_inf`` (from scaler + gradient finiteness)
      and ``scale_after < scale_before``.
    - On overflow, ``optimizer.step()`` is skipped, ``scheduler.step()`` is NEVER called,
      and ``successful_update_steps`` is NEVER incremented.
    - Consecutive overflows hitting ``max_consecutive_overflows`` abort safely via
      ``ConsecutiveOverflowError`` without touching any existing checkpoint or best adapter.
    """

    def __init__(
        self,
        *,
        max_grad_norm: float = 1.0,
        max_consecutive_overflows: int = 10,
        abnormal_grad_norm_threshold: float = 1e4,
        abort_on_abnormal_grad: bool = False,
    ):
        if max_grad_norm < 0:
            raise ValueError("max_grad_norm cannot be negative")
        if max_consecutive_overflows <= 0:
            raise ValueError("max_consecutive_overflows must be positive")
        self.max_grad_norm = float(max_grad_norm)
        self.max_consecutive_overflows = int(max_consecutive_overflows)
        self.abnormal_grad_norm_threshold = float(abnormal_grad_norm_threshold)
        self.abort_on_abnormal_grad = bool(abort_on_abnormal_grad)
        self.consecutive_overflows = 0
        self.total_overflows = 0
        self.successful_update_steps = 0
        self.attempted_update_steps = 0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "consecutive_overflows": int(self.consecutive_overflows),
            "total_overflows": int(self.total_overflows),
            "successful_update_steps": int(self.successful_update_steps),
            "attempted_update_steps": int(self.attempted_update_steps),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.consecutive_overflows = int(state.get("consecutive_overflows", 0))
        self.total_overflows = int(state.get("total_overflows", 0))
        self.successful_update_steps = int(
            state.get("successful_update_steps", state.get("global_step", state.get("step", 0)))
        )
        self.attempted_update_steps = int(
            state.get("attempted_update_steps", self.successful_update_steps + self.total_overflows)
        )

    def check_loss(
        self,
        loss: torch.Tensor,
        metrics: Optional[Dict[str, float]] = None,
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> float:
        """Verify loss and metrics are finite; clear grads and abort on NaN/Inf."""
        loss_val = float(loss.detach().float().item()) if loss.numel() == 1 else float("nan")
        bad_metric = None
        if metrics:
            for k, v in metrics.items():
                if not math.isfinite(float(v)):
                    bad_metric = f"{k}={v}"
                    break
        if not torch.isfinite(loss).all() or not math.isfinite(loss_val) or bad_metric is not None:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            detail = f"loss={loss_val}" + (f", metric {bad_metric}" if bad_metric else "")
            raise NonFiniteLossError(
                f"Non-finite training loss/metric detected ({detail}); aborted before optimizer step."
            )
        return loss_val

    def step(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        parameters: Sequence[torch.nn.Parameter],
        scaler: Any,
        precision: PrecisionSpec,
    ) -> StepOutcome:
        params = [p for p in parameters if p.grad is not None]
        self.attempted_update_steps += 1

        if precision.use_grad_scaler:
            scale_before = float(scaler.get_scale())
            # Mandatory order: unscale BEFORE gradient norm inspection / clipping.
            scaler.unscale_(optimizer)
            manual_nonfinite = any(not torch.isfinite(p.grad).all() for p in params)
            scaler_inf = _scaler_found_inf(scaler, optimizer)

            if self.max_grad_norm > 0 and params:
                grad_norm_val = float(torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm))
            else:
                grad_norm_val = _compute_grad_l2_norm(params)

            found_inf = bool(manual_nonfinite or (scaler_inf is True) or (not math.isfinite(grad_norm_val)))
            if found_inf and scaler_inf is not True:
                # Defensive guard: if non-finite grads exist but the scaler does not
                # track found_inf internally, refuse to invoke optimizer.step() via scaler.step().
                optimizer.zero_grad(set_to_none=True)
                if hasattr(scaler, "update"):
                    scaler.update()
            else:
                scaler.step(optimizer)
                scaler.update()

            scale_after = float(scaler.get_scale())
            overflow = bool(found_inf or (scale_after < scale_before))
            if overflow:
                optimizer.zero_grad(set_to_none=True)
                self.consecutive_overflows += 1
                self.total_overflows += 1
                if self.consecutive_overflows >= self.max_consecutive_overflows:
                    raise ConsecutiveOverflowError(
                        f"Aborted safely after {self.consecutive_overflows} consecutive FP16 gradient "
                        f"overflows (limit={self.max_consecutive_overflows}, scale={scale_before}->{scale_after}). "
                        "Existing checkpoints and best adapter were not modified."
                    )
                return StepOutcome(
                    stepped=False,
                    overflow=True,
                    grad_norm=grad_norm_val if math.isfinite(grad_norm_val) else None,
                    abnormal_grad=True,
                    scale_before=scale_before,
                    scale_after=scale_after,
                    consecutive_overflows=self.consecutive_overflows,
                    total_overflows=self.total_overflows,
                )

            abnormal = math.isfinite(grad_norm_val) and grad_norm_val > self.abnormal_grad_norm_threshold
            self.consecutive_overflows = 0
            self.successful_update_steps += 1
            if scheduler is not None:
                scheduler.step()
            return StepOutcome(
                stepped=True,
                overflow=False,
                grad_norm=grad_norm_val,
                abnormal_grad=abnormal,
                scale_before=scale_before,
                scale_after=scale_after,
                consecutive_overflows=0,
                total_overflows=self.total_overflows,
            )

        # BF16 / FP32 path (no GradScaler)
        if any(not torch.isfinite(p.grad).all() for p in params):
            optimizer.zero_grad(set_to_none=True)
            raise NonFiniteGradientError(
                f"Non-finite gradient detected in {precision.mode} mode; aborted before optimizer/scheduler step."
            )
        if self.max_grad_norm > 0 and params:
            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm))
        else:
            grad_norm_val = _compute_grad_l2_norm(params)
        if not math.isfinite(grad_norm_val):
            optimizer.zero_grad(set_to_none=True)
            raise NonFiniteGradientError(
                f"Non-finite gradient norm ({grad_norm_val}) in {precision.mode} mode; aborted before step."
            )
        abnormal = grad_norm_val > self.abnormal_grad_norm_threshold
        if abnormal and self.abort_on_abnormal_grad:
            optimizer.zero_grad(set_to_none=True)
            raise NonFiniteGradientError(
                f"Abnormal gradient norm {grad_norm_val:.2f} exceeded limit {self.abnormal_grad_norm_threshold:.2f}."
            )
        optimizer.step()
        self.consecutive_overflows = 0
        self.successful_update_steps += 1
        if scheduler is not None:
            scheduler.step()
        return StepOutcome(
            stepped=True,
            overflow=False,
            grad_norm=grad_norm_val,
            abnormal_grad=abnormal,
            scale_before=1.0,
            scale_after=1.0,
            consecutive_overflows=0,
            total_overflows=self.total_overflows,
        )


# ── RNG Capture & Restore ───────────────────────────────────────────────────

def capture_rng_states() -> Dict[str, Any]:
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": cuda_rng,
    }


def restore_rng_states(state: Dict[str, Any], device_type: str = "cuda") -> None:
    if state.get("python_rng") is not None:
        random.setstate(state["python_rng"])
    if state.get("numpy_rng") is not None:
        np.random.set_state(state["numpy_rng"])
    if state.get("torch_rng") is not None:
        torch_rng = state["torch_rng"]
        if not isinstance(torch_rng, torch.Tensor):
            torch_rng = torch.as_tensor(torch_rng, dtype=torch.uint8)
        torch.set_rng_state(torch_rng.to(device="cpu", dtype=torch.uint8))
    cuda_rng = state.get("cuda_rng")
    if device_type == "cuda" and torch.cuda.is_available() and cuda_rng is not None:
        if isinstance(cuda_rng, (list, tuple)) and len(cuda_rng) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([
                t.to(device="cpu", dtype=torch.uint8) if isinstance(t, torch.Tensor)
                else torch.as_tensor(t, dtype=torch.uint8)
                for t in cuda_rng
            ])


# ── Atomic Verified Checkpoints, Resume & Drive Backup (Section 5) ──────────

def _collect_dir_checksums(directory: Path, *, exclude: Sequence[str] = ("checkpoint_manifest.json",)) -> Dict[str, Dict[str, Any]]:
    excluded = set(exclude)
    files: Dict[str, Dict[str, Any]] = {}
    for item in sorted(directory.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(directory).as_posix()
        if rel in excluded:
            continue
        files[rel] = {
            "sha256": sha256_file(item),
            "size_bytes": int(item.stat().st_size),
        }
    return files


def verify_checkpoint_dir(checkpoint_dir: str | os.PathLike, *, check_loadable: bool = True) -> Dict[str, Any]:
    """Verify checkpoint completeness, file SHA-256 integrity, and loadability.

    Raises ``CheckpointError`` with an explicit reason on any missing, truncated,
    unreadable, or tampered file.
    """
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        raise CheckpointError(f"Checkpoint directory does not exist: {ckpt}")
    manifest_path = ckpt / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise CheckpointError(f"Checkpoint manifest missing (incomplete or unverified checkpoint): {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckpointError(f"Corrupt checkpoint_manifest.json in {ckpt}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise CheckpointError(f"Invalid checkpoint_manifest.json schema in {ckpt}")

    required = list(manifest.get("required_files") or ["adapter_model.safetensors", "training_state.pt"])
    for rel in required:
        if rel not in manifest["files"]:
            raise CheckpointError(f"Checkpoint manifest missing required entry '{rel}' in {ckpt}")

    for rel, meta in manifest["files"].items():
        fp = ckpt / rel
        if not fp.is_file():
            raise CheckpointError(f"Checkpoint file missing: {fp}")
        size = int(fp.stat().st_size)
        expected_size = meta.get("size_bytes")
        if expected_size is not None and size != int(expected_size):
            raise CheckpointError(
                f"Checkpoint file size mismatch for {rel} in {ckpt}: expected {expected_size}, got {size}"
            )
        actual_sha = sha256_file(fp)
        if actual_sha != meta.get("sha256"):
            raise CheckpointError(
                f"Checkpoint checksum mismatch for {rel} in {ckpt}: expected {meta.get('sha256')}, got {actual_sha}"
            )

    if check_loadable:
        adapter_path = ckpt / "adapter_model.safetensors"
        try:
            from safetensors.torch import load_file
            tensors = load_file(str(adapter_path))
            if not tensors:
                raise CheckpointError(f"Checkpoint adapter_model.safetensors is empty: {adapter_path}")
            for k, t in tensors.items():
                if t.is_floating_point() and not torch.isfinite(t).all():
                    raise CheckpointError(f"Checkpoint adapter tensor '{k}' contains NaN/Inf in {adapter_path}")
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"Corrupt or unreadable adapter_model.safetensors in {ckpt}: {exc}") from exc

        state_path = ckpt / "training_state.pt"
        try:
            state = torch.load(str(state_path), map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointError(f"Corrupt or unreadable training_state.pt in {ckpt}: {exc}") from exc
        if not isinstance(state, dict):
            raise CheckpointError(f"Invalid training_state.pt payload in {ckpt}")
        missing_keys = [k for k in REQUIRED_TRAINING_STATE_KEYS if k not in state]
        if missing_keys:
            raise CheckpointError(
                f"Checkpoint training_state.pt in {ckpt} is missing required keys: {', '.join(missing_keys)}"
            )
    return manifest


def save_checkpoint_atomic(
    run_dir: str | os.PathLike,
    checkpoint_name: str,
    *,
    save_adapter_fn: Callable[[Path], Any],
    training_state: Dict[str, Any],
    update_latest: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """Atomically write, verify, and promote a complete training checkpoint bundle.

    Stages everything into a temp directory inside ``run_dir``, verifies checksums and
    loadability via :func:`verify_checkpoint_dir`, and atomically swaps into place.
    Any failure deletes the temp directory and NEVER overwrites an existing good checkpoint.
    """
    missing_keys = [k for k in REQUIRED_TRAINING_STATE_KEYS if k not in training_state]
    if missing_keys:
        raise CheckpointError(
            f"Cannot save checkpoint '{checkpoint_name}': missing required state keys: {', '.join(missing_keys)}"
        )

    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / checkpoint_name
    staged = root / f".tmp-{checkpoint_name}-{uuid.uuid4().hex[:10]}"
    staged.mkdir(parents=True, exist_ok=False)

    try:
        save_adapter_fn(staged)
        if not (staged / "adapter_model.safetensors").is_file():
            raise CheckpointError(f"Adapter saver did not produce adapter_model.safetensors in {staged}")

        # Keep backward-compatible short aliases alongside canonical Section-5 keys.
        state_payload = dict(training_state)
        state_payload.setdefault("step", int(state_payload["global_step"]))
        state_payload.setdefault("offset", int(state_payload["sample_index_in_epoch"]))
        state_payload.setdefault("best", float(state_payload["best_val_loss"]))
        if isinstance(state_payload.get("early_stopping"), dict):
            state_payload.setdefault("stale", int(state_payload["early_stopping"].get("stale_evals", 0)))
        state_payload["checkpoint_format_version"] = CHECKPOINT_FORMAT_VERSION

        torch.save(state_payload, str(staged / "training_state.pt"))

        required_files = ["adapter_model.safetensors", "training_state.pt"]
        if (staged / "adapter_config.json").is_file():
            required_files.append("adapter_config.json")
        if (staged / "extra_trainable.safetensors").is_file():
            required_files.append("extra_trainable.safetensors")

        files_index = _collect_dir_checksums(staged)
        manifest = {
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
            "checkpoint_name": checkpoint_name,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "global_step": int(state_payload["global_step"]),
            "successful_update_steps": int(state_payload["successful_update_steps"]),
            "epoch": int(state_payload["epoch"]),
            "sample_index_in_epoch": int(state_payload["sample_index_in_epoch"]),
            "best_val_loss": float(state_payload["best_val_loss"]),
            "precision": str(state_payload["precision"]),
            "dataset_fingerprint": state_payload["dataset_fingerprint"],
            "base_model_repo": state_payload.get("base_model_repo", PINNED_BASE_REPO),
            "base_model_revision": state_payload["base_model_revision"],
            "pronunciation_dict_fingerprint": state_payload["pronunciation_dict_fingerprint"],
            "pronunciation_dict_version": state_payload["pronunciation_dict_version"],
            "required_files": required_files,
            "files": files_index,
        }
        (staged / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Verify everything BEFORE touching official checkpoint path.
        verify_checkpoint_dir(staged, check_loadable=True)
        swap_dir_atomic(staged, target)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise

    if update_latest:
        write_json_atomic(
            root / "latest_checkpoint.json",
            {
                "checkpoint_name": target.name,
                "global_step": manifest["global_step"],
                "successful_update_steps": manifest["successful_update_steps"],
                "epoch": manifest["epoch"],
                "sample_index_in_epoch": manifest["sample_index_in_epoch"],
                "precision": manifest["precision"],
                "dataset_fingerprint": manifest["dataset_fingerprint"],
                "base_model_revision": manifest["base_model_revision"],
                "pronunciation_dict_fingerprint": manifest["pronunciation_dict_fingerprint"],
                "manifest_sha256": sha256_file(target / "checkpoint_manifest.json"),
                "updated_utc": manifest["created_utc"],
            },
        )
    return target, manifest


def save_adapter_dir_atomic(
    run_dir: str | os.PathLike,
    dir_name: str,
    *,
    save_adapter_fn: Callable[[Path], Any],
    meta_path: Optional[str | os.PathLike] = None,
    meta_payload: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically write, verify, and promote an adapter folder (e.g. ``best_adapter``)."""
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / dir_name
    staged = root / f".tmp-{dir_name}-{uuid.uuid4().hex[:10]}"
    staged.mkdir(parents=True, exist_ok=False)
    try:
        save_adapter_fn(staged)
        adapter_path = staged / "adapter_model.safetensors"
        if not adapter_path.is_file():
            raise CheckpointError(f"Adapter saver did not produce adapter_model.safetensors in {staged}")
        from safetensors.torch import load_file
        tensors = load_file(str(adapter_path))
        if not tensors:
            raise CheckpointError(f"Saved adapter_model.safetensors is empty: {adapter_path}")
        for k, t in tensors.items():
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise CheckpointError(f"Refusing to save adapter with non-finite tensor '{k}'")
        swap_dir_atomic(staged, target)
        if meta_path is not None and meta_payload is not None:
            write_json_atomic(meta_path, meta_payload)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return target


def _list_checkpoint_dirs(run_dir: Path) -> List[Tuple[int, Path]]:
    found: List[Tuple[int, Path]] = []
    if not run_dir.is_dir():
        return found
    for entry in run_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if not entry.name.startswith("checkpoint-"):
            continue
        suffix = entry.name[len("checkpoint-"):]
        if suffix.isdigit():
            found.append((int(suffix), entry))
    found.sort(key=lambda pair: pair[0], reverse=True)
    return found


def resolve_resume_checkpoint(
    run_dir: str | os.PathLike,
    resume_arg: str,
    *,
    enforce_same_run: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """Resolve ``--resume <path>`` or ``--resume latest`` and verify integrity.

    Never silently skips a corrupt latest checkpoint: raises ``CheckpointError``
    clearly (and hints if an earlier verified checkpoint exists).
    """
    root = Path(run_dir).resolve()
    raw = str(resume_arg).strip()
    if not raw:
        raise CheckpointError("Empty --resume argument.")

    if raw.lower() == "latest":
        candidate: Optional[Path] = None
        latest_ptr = root / "latest_checkpoint.json"
        if latest_ptr.is_file():
            try:
                ptr = json.loads(latest_ptr.read_text(encoding="utf-8"))
                ckpt_name = ptr.get("checkpoint_name")
                if ckpt_name:
                    candidate = (root / ckpt_name).resolve()
                    if candidate.parent != root:
                        raise CheckpointError(f"latest_checkpoint.json points outside run directory: {ckpt_name!r}")
            except CheckpointError:
                raise
            except Exception as exc:
                raise CheckpointError(f"Corrupt latest_checkpoint.json in {root}: {exc}") from exc

        discovered = _list_checkpoint_dirs(root)
        if candidate is None:
            if not discovered:
                raise CheckpointError(f"No checkpoints found in {root} for --resume latest.")
            candidate = discovered[0][1].resolve()

        try:
            manifest = verify_checkpoint_dir(candidate, check_loadable=True)
            return candidate, manifest
        except CheckpointError as exc:
            fallback_hint = ""
            for _step, alt in discovered:
                if alt.resolve() == candidate:
                    continue
                try:
                    verify_checkpoint_dir(alt, check_loadable=True)
                    fallback_hint = (
                        f" An earlier verified checkpoint exists ({alt.name}); "
                        f"pass --resume {alt} explicitly if you intend to rewind."
                    )
                    break
                except CheckpointError:
                    continue
            raise CheckpointError(
                f"Latest checkpoint '{candidate.name}' failed verification: {exc}.{fallback_hint}"
            ) from exc

    candidate = Path(raw)
    if not candidate.is_absolute() and not candidate.exists() and (root / raw).exists():
        candidate = root / raw
    candidate = candidate.resolve()
    if enforce_same_run and candidate.parent != root:
        raise CheckpointError(
            f"Resume checkpoint {candidate} does not belong to run directory {root}."
        )
    if not candidate.exists():
        raise CheckpointError(f"Resume checkpoint not found: {candidate}")
    manifest = verify_checkpoint_dir(candidate, check_loadable=True)
    return candidate, manifest


def validate_resume_compatibility(
    state: Dict[str, Any],
    *,
    expected_dataset_fingerprint: str,
    expected_precision: str,
    expected_base_model_revision: str,
    expected_pronunciation_dict_fingerprint: Optional[str],
    expected_pronunciation_dict_version: Optional[str] = None,
) -> None:
    """Strictly verify exact resume compatibility across dataset, precision, base rev, and dict.

    Refuses any mismatch with a clear ``ResumeMismatchError`` (NEVER silent override).
    """
    mismatches: List[str] = []

    ckpt_ds = state.get("dataset_fingerprint")
    if ckpt_ds != expected_dataset_fingerprint:
        mismatches.append(
            f"dataset_fingerprint mismatch (checkpoint={ckpt_ds!r}, current={expected_dataset_fingerprint!r})"
        )

    ckpt_prec = state.get("precision")
    if ckpt_prec != expected_precision:
        mismatches.append(
            f"precision mismatch (checkpoint={ckpt_prec!r}, current={expected_precision!r}; "
            "refusing silent precision switch on resume)"
        )

    ckpt_rev = state.get("base_model_revision")
    if ckpt_rev != expected_base_model_revision:
        mismatches.append(
            f"base_model_revision mismatch (checkpoint={ckpt_rev!r}, current={expected_base_model_revision!r})"
        )

    ckpt_dict_fp = state.get("pronunciation_dict_fingerprint")
    if ckpt_dict_fp != expected_pronunciation_dict_fingerprint:
        mismatches.append(
            "pronunciation_dict_fingerprint mismatch "
            f"(checkpoint={ckpt_dict_fp!r}, current={expected_pronunciation_dict_fingerprint!r})"
        )

    if expected_pronunciation_dict_version is not None:
        ckpt_dict_ver = state.get("pronunciation_dict_version")
        if ckpt_dict_ver is not None and ckpt_dict_ver != expected_pronunciation_dict_version:
            mismatches.append(
                "pronunciation_dict_version mismatch "
                f"(checkpoint={ckpt_dict_ver!r}, current={expected_pronunciation_dict_version!r})"
            )

    if mismatches:
        raise ResumeMismatchError("Refusing to resume incompatible checkpoint: " + "; ".join(mismatches))


def backup_checkpoint_to_drive(
    checkpoint_dir: str | os.PathLike,
    drive_backup_dir: str | os.PathLike,
    *,
    run_name: str,
    run_dir: Optional[str | os.PathLike] = None,
    extra_metadata_files: Sequence[str] = (
        "config.json",
        "best.json",
        "latest_checkpoint.json",
        "metrics.jsonl",
        "train_args.json",
        "train_log.jsonl",
    ),
    include_best_adapter: bool = True,
) -> Dict[str, Any]:
    """Safely and atomically copy a verified checkpoint bundle to a mounted backup folder.

    This performs pure local filesystem operations against a user-mounted path (such as
    Colab's ``/content/drive/MyDrive/...`` or a test directory on drive F:). It NEVER
    mounts Google Drive, authenticates, or calls any network API.
    """
    src = Path(checkpoint_dir).resolve()
    manifest = verify_checkpoint_dir(src, check_loadable=True)

    backup_root = Path(drive_backup_dir).resolve()
    dest_run_dir = backup_root / run_name
    dest_run_dir.mkdir(parents=True, exist_ok=True)

    dest_ckpt = dest_run_dir / src.name
    staged = dest_run_dir / f".tmp-{src.name}-{uuid.uuid4().hex[:10]}"
    staged.mkdir(parents=True, exist_ok=False)

    bytes_copied = 0
    files_copied = 0
    try:
        for item in sorted(src.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(src)
            out_file = staged / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(item), str(out_file))
            bytes_copied += int(out_file.stat().st_size)
            files_copied += 1

        # Verify checksums on the copied destination BEFORE atomic promotion.
        dest_manifest = verify_checkpoint_dir(staged, check_loadable=False)
        if dest_manifest.get("files") != manifest.get("files"):
            raise CheckpointError(f"Copied checkpoint manifest diverged for {src.name}")
        swap_dir_atomic(staged, dest_ckpt)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise

    copied_meta: List[str] = []
    if run_dir is not None:
        src_run = Path(run_dir).resolve()
        for fname in extra_metadata_files:
            meta_src = src_run / fname
            if meta_src.is_file():
                tmp_meta = dest_run_dir / f".tmp-{fname}-{uuid.uuid4().hex[:8]}"
                try:
                    shutil.copy2(str(meta_src), str(tmp_meta))
                    os.replace(str(tmp_meta), str(dest_run_dir / fname))
                    copied_meta.append(fname)
                except BaseException:
                    try:
                        if tmp_meta.exists():
                            tmp_meta.unlink()
                    except OSError:
                        pass
                    raise
        best_src = src_run / "best_adapter"
        if include_best_adapter and best_src.is_dir() and (best_src / "adapter_model.safetensors").is_file():
            best_staged = dest_run_dir / f".tmp-best_adapter-{uuid.uuid4().hex[:8]}"
            best_staged.mkdir(parents=True, exist_ok=False)
            try:
                for item in sorted(best_src.rglob("*")):
                    if item.is_file():
                        out_f = best_staged / item.relative_to(best_src)
                        out_f.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(item), str(out_f))
                if sha256_file(best_staged / "adapter_model.safetensors") != sha256_file(best_src / "adapter_model.safetensors"):
                    raise CheckpointError("best_adapter copy checksum mismatch")
                swap_dir_atomic(best_staged, dest_run_dir / "best_adapter")
                copied_meta.append("best_adapter")
            except BaseException:
                shutil.rmtree(best_staged, ignore_errors=True)
                raise

    return {
        "source": str(src),
        "destination": str(dest_ckpt),
        "run_name": run_name,
        "verified": True,
        "files_copied": files_copied,
        "bytes_copied": bytes_copied,
        "manifest_sha256": sha256_file(dest_ckpt / "checkpoint_manifest.json"),
        "extra_copied": copied_meta,
    }
