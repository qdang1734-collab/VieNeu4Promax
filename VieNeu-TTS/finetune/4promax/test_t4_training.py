"""Comprehensive mocked & synthetic tests for Colab T4 precision, FP16 safety,
atomic checkpoints/resume, Drive backup, approval gates, and train-only bounded sampler.

Uses ONLY tiny synthetic PyTorch models and synthetic in-memory/temp data (no real
training, no model downloads, no Google Drive mounting). Runs cleanly on both CPU-only
Python 3.11 and CUDA Python 3.12 without requiring `peft` or `pyarrow`.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

FINETUNE_4PROMAX = Path(__file__).resolve().parent
FINETUNE_DIR = FINETUNE_4PROMAX.parent
SRC_DIR = FINETUNE_DIR.parent / "src"
for _p in (str(FINETUNE_4PROMAX), str(FINETUNE_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train as train_4promax  # noqa: E402
from vieneu._v3_turbo_engine.configuration_v3_turbo import VieNeuV3TurboConfig  # noqa: E402
from vieneu._v3_turbo_engine.hub_load_v3_turbo import _apply_dtype, _cuda_native_bf16_supported  # noqa: E402
from vieneu._v3_turbo_engine.inference_v3_turbo import VieNeuTTSv3Turbo  # noqa: E402
from vieneu._v3_turbo_engine.modeling_v3_turbo import AcousticAttention, AcousticDecoder  # noqa: E402
from vieneu_lora.data import (  # noqa: E402
    BoundedWeightedSampler,
    build_bounded_epoch_indices,
    compute_bounded_sample_weights,
)
from vieneu_lora.utils import (  # noqa: E402
    PINNED_BASE_REVISION,
    REQUIRED_TRAINING_STATE_KEYS,
    CheckpointError,
    ConsecutiveOverflowError,
    FP16StepGuard,
    NonFiniteGradientError,
    NonFiniteLossError,
    PrecisionSpec,
    ResumeMismatchError,
    assert_fp32_master_weights,
    backup_checkpoint_to_drive,
    make_grad_scaler,
    resolve_precision,
    resolve_resume_checkpoint,
    save_adapter_dir_atomic,
    save_checkpoint_atomic,
    sha256_file,
    validate_resume_compatibility,
    verify_checkpoint_dir,
)


# ── Tiny Synthetic Model, Dataset & Fake GradScaler Helpers ─────────────────

class TinyAdapterModel(nn.Module):
    """Tiny FP32 toy model mimicking base + LoRA + RMSNorm for fast unit tests."""

    def __init__(self, in_dim: int = 8, hidden: int = 12, out_dim: int = 4):
        super().__init__()
        self.base = nn.Linear(in_dim, hidden, bias=False)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.norm = nn.RMSNorm(hidden) if hasattr(nn, "RMSNorm") else nn.LayerNorm(hidden)
        for p in self.norm.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Linear(in_dim, 4, bias=False)
        self.lora_b = nn.Linear(4, hidden, bias=False)
        self.head = nn.Linear(hidden, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base(x) + self.lora_b(self.lora_a(x))
        h = self.norm(h)
        return self.head(h)


class TinyDataset(torch.utils.data.Dataset):
    """Synthetic dataset with `rows` metadata and `collate` matching V3TurboLoraDataset."""

    def __init__(self, rows, *, seed: int = 123, in_dim: int = 8):
        self.rows = list(rows)
        rng = np.random.default_rng(seed)
        self._x = torch.tensor(rng.normal(size=(len(self.rows), in_dim)), dtype=torch.float32)
        self._y = torch.tensor([i % 4 for i in range(len(self.rows))], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self._x[idx],
            "target": self._y[idx],
            "row_idx": torch.tensor(idx, dtype=torch.long),
        }

    @staticmethod
    def collate(items):
        return {
            "input_ids": torch.stack([it["input_ids"] for it in items]),
            "target": torch.stack([it["target"] for it in items]),
            "row_idx": torch.stack([it["row_idx"] for it in items]),
        }


def _tiny_loss_fn(model, batch):
    logits = model(batch["input_ids"])
    loss = nn.functional.cross_entropy(logits.float(), batch["target"])
    with torch.no_grad():
        acc = (logits.argmax(-1) == batch["target"]).float().mean().item()
    lv = float(loss.detach().float().item())
    return loss, {"text_loss": lv * 0.25, "audio_loss": lv * 0.75, "acc_cb0": acc}


def _save_tiny_adapter(model: nn.Module, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.named_parameters() if v.requires_grad}
    save_file(sd, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": 4, "target": "tiny"}), encoding="utf-8")
    return path


def _load_tiny_adapter(model: nn.Module, path: Path) -> None:
    sd = load_file(str(path / "adapter_model.safetensors"))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in sd:
                param.copy_(sd[name].to(device=param.device, dtype=param.dtype))


class ControlledFakeGradScaler:
    """Deterministic GradScaler double usable on CPU to test exact FP16 overflow mechanics."""

    def __init__(self, *, init_scale: float = 1024.0, backoff_factor: float = 0.5, overflow_on_calls=()):
        self._scale = float(init_scale)
        self._backoff = float(backoff_factor)
        self._overflow_calls = set(overflow_on_calls)
        self._call_idx = 0
        self.found_inf = False
        self.events = []

    def get_scale(self) -> float:
        return self._scale

    def scale(self, tensor: torch.Tensor) -> torch.Tensor:
        self.events.append("scale")
        return tensor * self._scale

    def unscale_(self, optimizer) -> None:
        self._call_idx += 1
        self.events.append("unscale_")
        self.found_inf = False
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad.div_(self._scale)
                    if not torch.isfinite(p.grad).all():
                        self.found_inf = True
        if self._call_idx in self._overflow_calls:
            self.found_inf = True
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.fill_(float("inf"))
                        break

    def step(self, optimizer) -> None:
        self.events.append("step")
        if not self.found_inf:
            optimizer.step()

    def update(self) -> None:
        self.events.append("update")
        if self.found_inf:
            self._scale *= self._backoff

    def state_dict(self):
        return {"scale": self._scale, "call_idx": self._call_idx}

    def load_state_dict(self, state):
        self._scale = float(state.get("scale", self._scale))
        self._call_idx = int(state.get("call_idx", 0))


def _make_run_args(
    *,
    run: str = "unit-run",
    steps: int = 4,
    batch_size: int = 1,
    grad_accum: int = 2,
    eval_every: int = 2,
    save_every: int = 0,
    patience: int = 5,
    min_epochs: int = 0,
    seed: int = 20261008,
    lr: float = 1e-2,
    resume=None,
    drive_backup_dir=None,
    precision: str = "fp32",
    sampler_mode: str = "none",
    max_sample_repeat: int = 3,
    emotion_repeat: int = 1,
    max_grad_norm: float = 1.0,
    max_consecutive_overflows: int = 3,
):
    return SimpleNamespace(
        run=run,
        target="backbone",
        rank=16,
        lr=lr,
        steps=steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        eval_every=eval_every,
        save_every=save_every,
        patience=patience,
        min_epochs=min_epochs,
        emotion_repeat=emotion_repeat,
        sampler_mode=sampler_mode,
        max_sample_repeat=max_sample_repeat,
        precision=precision,
        device="cpu",
        max_grad_norm=max_grad_norm,
        max_consecutive_overflows=max_consecutive_overflows,
        seed=seed,
        resume=resume,
        drive_backup_dir=drive_backup_dir,
        pronunciation_dict=None,
        init_adapter=None,
    )


def _run_tiny_experiment(
    run_dir: Path,
    *,
    args,
    train_rows,
    val_rows,
    precision_spec: PrecisionSpec,
    scaler=None,
    dataset_fingerprint: str = "ds-fp-1",
    pron_fp: str | None = "dict-fp-1",
    pron_ver: str | None = "1.0.0",
    base_rev: str = PINNED_BASE_REVISION,
    loss_fn=None,
    observed_train_indices=None,
    observed_val_indices=None,
):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = TinyAdapterModel()
    train_ds = TinyDataset(train_rows, seed=101)
    val_ds = TinyDataset(val_rows, seed=202)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(args.steps, 4), eta_min=1e-4)
    if scaler is None:
        scaler = make_grad_scaler(precision_spec)
    step_guard = FP16StepGuard(
        max_grad_norm=args.max_grad_norm,
        max_consecutive_overflows=args.max_consecutive_overflows,
    )

    base_loss = loss_fn or _tiny_loss_fn

    def _wrapped_loss(m, batch):
        if m.training and observed_train_indices is not None:
            observed_train_indices.extend(batch["row_idx"].tolist())
        elif (not m.training) and observed_val_indices is not None:
            observed_val_indices.extend(batch["row_idx"].tolist())
        return base_loss(m, batch)

    config = {
        "target": args.target,
        "rank": args.rank,
        "lr": args.lr,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "eval_every": args.eval_every,
        "save_every": args.save_every,
        "patience": args.patience,
        "min_epochs": args.min_epochs,
        "emotion_repeat": args.emotion_repeat,
        "sampler_mode": args.sampler_mode,
        "max_sample_repeat": args.max_sample_repeat,
        "precision": precision_spec.mode,
        "precision_requested": args.precision,
        "seed": args.seed,
        "dataset_fingerprint": dataset_fingerprint,
        "release_sha256": dataset_fingerprint,
        "base_revision": base_rev,
        "pronunciation_dict_fingerprint": pron_fp,
        "pronunciation_dict_version": pron_ver,
    }
    summary = train_4promax.run_training_loop(
        model=model,
        peft=model,
        train_ds=train_ds,
        val_ds=val_ds,
        out=run_dir,
        config=config,
        precision_spec=precision_spec,
        device=torch.device("cpu"),
        optim=optim,
        sched=sched,
        scaler=scaler,
        step_guard=step_guard,
        args=args,
        dataset_fingerprint=dataset_fingerprint,
        pronunciation_dict_fingerprint=pron_fp,
        pronunciation_dict_version=pron_ver,
        base_model_revision=base_rev,
        save_adapter_fn=lambda p: _save_tiny_adapter(model, p),
        load_adapter_fn=lambda p: _load_tiny_adapter(model, p),
        move_batch_fn=lambda b: b,
        loss_fn=_wrapped_loss,
    )
    return model, optim, sched, summary


# ── Section 4: Precision Resolution & Dtype Audit Tests ─────────────────────

def test_auto_precision_on_mocked_t4_cc75():
    """Mocked Colab T4 (CC 7.5): auto -> fp16 + GradScaler, even when emulated bf16 reports True."""

    def _fake_is_bf16(*, including_emulation=True):
        return bool(including_emulation)  # Simulates PyTorch 2.x emulation trap on T4!

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.cuda.get_device_name", return_value="Tesla T4"),
        patch("torch.cuda.is_bf16_supported", side_effect=_fake_is_bf16),
    ):
        spec = resolve_precision("auto", "cuda")
        assert spec.mode == "fp16"
        assert spec.autocast_dtype == torch.float16
        assert spec.export_dtype == torch.float16
        assert spec.use_autocast is True
        assert spec.use_grad_scaler is True
        assert spec.native_bf16 is False
        assert spec.compute_capability == (7, 5)
        assert spec.gpu_name == "Tesla T4"
        assert spec.master_dtype == torch.float32

        # Explicit fp16 also enables GradScaler.
        fp16_spec = resolve_precision("fp16", "cuda")
        assert fp16_spec.mode == "fp16" and fp16_spec.use_grad_scaler is True

        # Explicit fp32 disables autocast and GradScaler.
        fp32_spec = resolve_precision("fp32", "cuda")
        assert fp32_spec.mode == "fp32" and fp32_spec.use_autocast is False and fp32_spec.use_grad_scaler is False

    # Older PyTorch without `including_emulation` kwarg: CC (7, 5) still blocks emulated bf16!
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.cuda.get_device_name", return_value="Tesla T4"),
        patch("torch.cuda.is_bf16_supported", side_effect=lambda *a, **kw: (_ for _ in ()).throw(TypeError()) if kw else True),
    ):
        spec_old = resolve_precision("auto", "cuda")
        assert spec_old.mode == "fp16"
        assert spec_old.use_grad_scaler is True


def test_bf16_on_supported_gpu_and_hard_error_on_unsupported_gpu():
    """Native BF16 GPUs (SM >= 8.0) select BF16; unsupported GPUs/CPU error loudly on explicit bf16."""
    # Supported GPU (A100 / L4)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 9)),
        patch("torch.cuda.get_device_name", return_value="NVIDIA L4"),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
        auto_spec = resolve_precision("auto", "cuda")
        assert auto_spec.mode == "bf16"
        assert auto_spec.autocast_dtype == torch.bfloat16
        assert auto_spec.use_autocast is True
        assert auto_spec.use_grad_scaler is False
        assert auto_spec.native_bf16 is True

        bf16_spec = resolve_precision("bf16", "cuda")
        assert bf16_spec.mode == "bf16" and bf16_spec.use_grad_scaler is False

    # Unsupported GPU (Tesla T4 CC 7.5) with explicit --precision bf16 -> HARD ERROR
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.cuda.get_device_name", return_value="Tesla T4"),
        patch("torch.cuda.is_bf16_supported", side_effect=lambda *, including_emulation=True: bool(including_emulation)),
    ):
        with pytest.raises(ValueError, match="Refusing silent fallback"):
            resolve_precision("bf16", "cuda")

    # CPU behavior: auto -> fp32; explicit bf16 or fp16 -> HARD ERROR
    with patch("torch.cuda.is_available", return_value=False):
        cpu_spec = resolve_precision("auto", "auto")
        assert cpu_spec.mode == "fp32" and cpu_spec.device_type == "cpu" and not cpu_spec.use_autocast
        with pytest.raises(ValueError, match="Refusing silent fallback"):
            resolve_precision("bf16", "cpu")
        with pytest.raises(ValueError, match="Refusing silent fallback"):
            resolve_precision("fp16", "cpu")


def test_sdk_dtype_audit_fixes_t4_inference_and_acoustic_attention():
    """Verify fixed `_apply_dtype`, `_resolve_dtype`, `AcousticAttention`, and FP32 master check."""
    # 1. VieNeuTTSv3Turbo._resolve_dtype on mocked T4 (even with PyTorch emulated bf16=True)
    dummy_engine = object.__new__(VieNeuTTSv3Turbo)
    dummy_engine.device = torch.device("cuda", 0)
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.cuda.is_bf16_supported", side_effect=lambda *, including_emulation=True: bool(including_emulation)),
    ):
        assert _cuda_native_bf16_supported(dummy_engine.device) is False
        assert dummy_engine._resolve_dtype("auto") == torch.float16
        assert dummy_engine._resolve_dtype("fp16") == torch.float16
        with pytest.raises(ValueError, match="without native BF16"):
            dummy_engine._resolve_dtype("bfloat16")

    # 2. _apply_dtype must actually cast to float16 when dtype=torch.float16 on CUDA
    class _StubModel:
        def __init__(self):
            self.calls = []

        def to(self, *args, **kwargs):
            self.calls.append(kwargs)
            return self

        def float(self):
            self.calls.append({"dtype": torch.float32})
            return self

    stub = _StubModel()
    _apply_dtype(stub, torch.device("cuda", 0), torch.float16)
    assert {"dtype": torch.float16} in stub.calls

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch("torch.cuda.is_bf16_supported", return_value=False),
    ):
        with pytest.raises(ValueError, match="without native BF16"):
            _apply_dtype(_StubModel(), torch.device("cuda", 0), torch.bfloat16)

    # 3. AcousticAttention / AcousticDecoder dtype alignment when norms output FP32
    cfg = VieNeuV3TurboConfig(
        hidden_size=16, local_num_attention_heads=2, local_intermediate_size=32,
        local_num_hidden_layers=1, n_vq=4,
    )
    attn = AcousticAttention(16, 2)
    x = torch.randn(2, 4, 16, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y = attn(x)
    assert torch.isfinite(y).all()

    dec = AcousticDecoder(cfg)
    pos = torch.tensor([0, 1], dtype=torch.long)
    out, pk, pv = dec.cached_step(torch.randn(1, 2, 16), pos, [None], [None])
    assert torch.isfinite(out).all() and len(pk) == 1 and len(pv) == 1

    # 4. FP32 master weight invariant check
    m = TinyAdapterModel()
    assert_fp32_master_weights(m, [p for p in m.parameters() if p.requires_grad])
    m.lora_a.weight.data = m.lora_a.weight.data.half()
    with pytest.raises(ValueError, match="FP32 master/LoRA/norm weight invariant violated"):
        assert_fp32_master_weights(m, [p for p in m.parameters() if p.requires_grad])


# ── Section 4: FP16 Safety, Overflow, Scheduler Skip & NaN/Inf Tests ────────

def test_fp16_unscale_before_clip_overflow_skips_optimizer_and_scheduler():
    """Overflow must unscale before clipping, skip optimizer & scheduler, and not advance steps."""
    model = TinyAdapterModel()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.SGD(params, lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.5)
    fp16_spec = PrecisionSpec(
        requested="fp16", mode="fp16", device_type="cpu",
        autocast_dtype=torch.float16, export_dtype=torch.float16,
        use_autocast=False, use_grad_scaler=True, native_bf16=False,
    )
    scaler = ControlledFakeGradScaler(init_scale=1024.0, backoff_factor=0.5, overflow_on_calls={1})
    guard = FP16StepGuard(max_grad_norm=1.0, max_consecutive_overflows=3)

    orig_clip = torch.nn.utils.clip_grad_norm_

    def _recording_clip(ps, max_norm):
        scaler.events.append("clip_grad_norm_")
        return orig_clip(ps, max_norm)

    x = torch.randn(2, 8)
    y = torch.tensor([0, 1])

    # Attempt 1: overflow injected -> unscale_ before clip_grad_norm_, optimizer & scheduler skipped!
    weights_before = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    lr_before = sched.get_last_lr()[0]
    optim.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    with patch("torch.nn.utils.clip_grad_norm_", side_effect=_recording_clip):
        out1 = guard.step(optim, sched, params, scaler, fp16_spec)

    assert scaler.events.index("unscale_") < scaler.events.index("clip_grad_norm_")
    assert out1.overflow is True
    assert out1.stepped is False
    assert out1.scale_before == 1024.0 and out1.scale_after == 512.0
    assert out1.consecutive_overflows == 1 and out1.total_overflows == 1
    assert guard.successful_update_steps == 0
    assert sched.get_last_lr()[0] == lr_before  # scheduler.step() was NOT called
    for k, v in model.named_parameters():
        if v.requires_grad:
            assert torch.equal(v.detach(), weights_before[k])

    # Attempt 2: finite gradients -> optimizer + scheduler step, consecutive_overflows resets to 0
    scaler.events.clear()
    optim.zero_grad(set_to_none=True)
    loss2 = nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss2).backward()
    with patch("torch.nn.utils.clip_grad_norm_", side_effect=_recording_clip):
        out2 = guard.step(optim, sched, params, scaler, fp16_spec)

    assert scaler.events.index("unscale_") < scaler.events.index("clip_grad_norm_")
    assert out2.overflow is False
    assert out2.stepped is True
    assert out2.consecutive_overflows == 0 and out2.total_overflows == 1
    assert guard.successful_update_steps == 1
    assert math.isclose(sched.get_last_lr()[0], lr_before * 0.5, rel_tol=1e-6)
    assert any(not torch.equal(v.detach(), weights_before[k]) for k, v in model.named_parameters() if v.requires_grad)

    # Real CUDA GradScaler verification when running on a CUDA interpreter (e.g. local Py3.12)
    if torch.cuda.is_available():
        p = nn.Parameter(torch.ones(4, device="cuda", dtype=torch.float32))
        opt_c = torch.optim.SGD([p], lr=0.1)
        sch_c = torch.optim.lr_scheduler.StepLR(opt_c, step_size=1, gamma=0.5)
        sc_c = torch.amp.GradScaler("cuda", init_scale=65536.0, enabled=True)
        cuda_fp16 = resolve_precision("fp16", "cuda")
        guard_c = FP16StepGuard(max_grad_norm=1.0, max_consecutive_overflows=3)
        p_init = p.detach().clone()
        lr_init = sch_c.get_last_lr()[0]
        sc_c.scale((p * 1e35).sum()).backward()
        ov = guard_c.step(opt_c, sch_c, [p], sc_c, cuda_fp16)
        assert ov.overflow is True and ov.stepped is False
        assert ov.scale_after < ov.scale_before
        assert torch.equal(p.detach(), p_init)
        assert sch_c.get_last_lr()[0] == lr_init
        assert guard_c.successful_update_steps == 0


def test_fp16_consecutive_overflow_limit_aborts_without_corrupting_best_checkpoint(tmp_path: Path):
    """Hitting max_consecutive_overflows aborts safely and preserves best_adapter & checkpoints."""
    train_rows = [{"file_name": f"t{i}.wav", "split": "train"} for i in range(8)]
    val_rows = [{"file_name": f"v{i}.wav", "split": "validation"} for i in range(2)]
    fp16_spec = PrecisionSpec(
        requested="fp16", mode="fp16", device_type="cpu",
        autocast_dtype=torch.float16, export_dtype=torch.float16,
        use_autocast=False, use_grad_scaler=True, native_bf16=False,
    )
    run_dir = tmp_path / "overflow_run"

    # First complete 1 good step with verified best_adapter & checkpoint-1.
    args1 = _make_run_args(run="overflow_run", steps=1, grad_accum=1, eval_every=1, precision="fp16", max_consecutive_overflows=3)
    good_scaler = ControlledFakeGradScaler(init_scale=1024.0, overflow_on_calls=())
    _run_tiny_experiment(run_dir, args=args1, train_rows=train_rows, val_rows=val_rows,
                         precision_spec=fp16_spec, scaler=good_scaler)

    best_adapter_sha = sha256_file(run_dir / "best_adapter" / "adapter_model.safetensors")
    best_json_sha = sha256_file(run_dir / "best.json")
    ckpt1_state_sha = sha256_file(run_dir / "checkpoint-1" / "training_state.pt")

    # Resume and force 3 consecutive overflows -> must abort via ConsecutiveOverflowError!
    args2 = _make_run_args(
        run="overflow_run", steps=4, grad_accum=1, eval_every=1, precision="fp16",
        resume="latest", max_consecutive_overflows=3,
    )
    bad_scaler = ControlledFakeGradScaler(init_scale=1024.0, overflow_on_calls={2, 3, 4})
    with pytest.raises(ConsecutiveOverflowError, match="consecutive FP16 gradient overflows"):
        _run_tiny_experiment(run_dir, args=args2, train_rows=train_rows, val_rows=val_rows,
                             precision_spec=fp16_spec, scaler=bad_scaler)

    # Best adapter and prior verified checkpoint must remain completely untouched!
    assert sha256_file(run_dir / "best_adapter" / "adapter_model.safetensors") == best_adapter_sha
    assert sha256_file(run_dir / "best.json") == best_json_sha
    assert sha256_file(run_dir / "checkpoint-1" / "training_state.pt") == ckpt1_state_sha
    verify_checkpoint_dir(run_dir / "checkpoint-1", check_loadable=True)
    assert not list(run_dir.glob(".tmp-*"))


def test_nan_inf_loss_and_nonfinite_grad_detection(tmp_path: Path):
    """NaN/Inf loss and non-finite gradients abort cleanly without corrupting weights or checkpoints."""
    guard = FP16StepGuard(max_grad_norm=1.0, max_consecutive_overflows=3)
    model = TinyAdapterModel()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.SGD(params, lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.5)

    with pytest.raises(NonFiniteLossError):
        guard.check_loss(torch.tensor(float("nan")), {"text_loss": 1.0}, optimizer=optim)
    with pytest.raises(NonFiniteLossError):
        guard.check_loss(torch.tensor(float("inf")), {"text_loss": 1.0}, optimizer=optim)
    with pytest.raises(NonFiniteLossError):
        guard.check_loss(torch.tensor(1.0), {"text_loss": float("nan")}, optimizer=optim)

    # Non-finite gradient in FP32/BF16 mode aborts before optimizer.step()
    fp32_spec = resolve_precision("fp32", "cpu")
    w_before = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    params[0].grad = torch.full_like(params[0], float("nan"))
    with pytest.raises(NonFiniteGradientError):
        guard.step(optim, sched, params, make_grad_scaler(fp32_spec), fp32_spec)
    for k, v in model.named_parameters():
        if v.requires_grad:
            assert torch.equal(v.detach(), w_before[k])

    # End-to-end inside run_training_loop: NaN loss after step 1 preserves checkpoint-1
    train_rows = [{"file_name": f"t{i}.wav", "split": "train"} for i in range(6)]
    val_rows = [{"file_name": f"v{i}.wav", "split": "validation"} for i in range(2)]
    run_dir = tmp_path / "nan_loss_run"
    args = _make_run_args(run="nan_loss_run", steps=3, grad_accum=1, eval_every=1, precision="fp32")

    calls = {"train": 0}

    def _nan_on_step_2(m, batch):
        if m.training:
            calls["train"] += 1
            if calls["train"] == 2:
                return torch.tensor(float("nan"), requires_grad=True), {"text_loss": 0.0, "audio_loss": 0.0, "acc_cb0": 0.0}
        return _tiny_loss_fn(m, batch)

    with pytest.raises(NonFiniteLossError):
        _run_tiny_experiment(run_dir, args=args, train_rows=train_rows, val_rows=val_rows,
                             precision_spec=fp32_spec, loss_fn=_nan_on_step_2)
    verify_checkpoint_dir(run_dir / "checkpoint-1", check_loadable=True)


# ── Section 5: Atomic Checkpoints, Resume & Drive Backup Tests ──────────────

def test_atomic_checkpoint_write_verify_and_resume_exact_continuity(tmp_path: Path):
    """Verify full Section-5 checkpoint bundle and exact continuity across --resume <path> & latest."""
    train_rows = [
        {"file_name": f"t{i}.wav", "split": "train", "prosody_tags": ["question"] if i % 4 == 0 else ["normal"]}
        for i in range(10)
    ]
    val_rows = [{"file_name": f"v{i}.wav", "split": "validation"} for i in range(3)]
    fp32_spec = resolve_precision("fp32", "cpu")

    # 1. Uninterrupted 4-step baseline
    full_train_seen = []
    full_val_seen = []
    full_dir = tmp_path / "full_run"
    full_args = _make_run_args(
        run="full_run", steps=4, batch_size=1, grad_accum=2, eval_every=2,
        precision="fp32", sampler_mode="balanced", max_sample_repeat=3,
    )
    full_model, _, full_sched, full_summary = _run_tiny_experiment(
        full_dir, args=full_args, train_rows=train_rows, val_rows=val_rows,
        precision_spec=fp32_spec, observed_train_indices=full_train_seen, observed_val_indices=full_val_seen,
    )
    assert full_summary["step"] == 4 and full_summary["successful_update_steps"] == 4

    # Verify all required Section-5 keys in checkpoint-2
    ckpt2 = full_dir / "checkpoint-2"
    manifest2 = verify_checkpoint_dir(ckpt2, check_loadable=True)
    state2 = torch.load(str(ckpt2 / "training_state.pt"), map_location="cpu", weights_only=False)
    for key in REQUIRED_TRAINING_STATE_KEYS:
        assert key in state2, f"Missing required checkpoint state key: {key}"
    assert state2["base_model_revision"] == PINNED_BASE_REVISION
    assert state2["precision"] == "fp32"
    assert state2["dataset_fingerprint"] == "ds-fp-1"
    assert state2["pronunciation_dict_fingerprint"] == "dict-fp-1"
    assert state2["pronunciation_dict_version"] == "1.0.0"
    assert state2["global_step"] == 2 and state2["successful_update_steps"] == 2
    assert state2["sample_index_in_epoch"] == 4
    assert manifest2["global_step"] == 2
    assert (full_dir / "latest_checkpoint.json").is_file()

    # 2. Split run: 2 steps then resume BOTH via explicit path and via `latest`
    for resume_mode in ("explicit", "latest"):
        res_dir = tmp_path / f"resumed_{resume_mode}"
        seen_part1 = []
        args_p1 = _make_run_args(
            run=res_dir.name, steps=2, batch_size=1, grad_accum=2, eval_every=2,
            precision="fp32", sampler_mode="balanced", max_sample_repeat=3,
        )
        _run_tiny_experiment(
            res_dir, args=args_p1, train_rows=train_rows, val_rows=val_rows,
            precision_spec=fp32_spec, observed_train_indices=seen_part1,
        )

        seen_part2 = []
        resume_arg = "latest" if resume_mode == "latest" else str(res_dir / "checkpoint-2")
        args_p2 = _make_run_args(
            run=res_dir.name, steps=4, batch_size=1, grad_accum=2, eval_every=2,
            precision="fp32", sampler_mode="balanced", max_sample_repeat=3, resume=resume_arg,
        )
        res_model, _, res_sched, res_summary = _run_tiny_experiment(
            res_dir, args=args_p2, train_rows=train_rows, val_rows=val_rows,
            precision_spec=fp32_spec, observed_train_indices=seen_part2,
        )

        # Zero duplicated or dropped training samples across resume!
        assert seen_part1 + seen_part2 == full_train_seen
        # Exact LR / scheduler state preserved!
        assert math.isclose(res_sched.get_last_lr()[0], full_sched.get_last_lr()[0], rel_tol=1e-9)
        assert res_summary["successful_update_steps"] == 4
        # Exact weights match uninterrupted training!
        for (k1, p1), (k2, p2) in zip(full_model.named_parameters(), res_model.named_parameters()):
            assert k1 == k2
            assert torch.allclose(p1.detach(), p2.detach(), atol=1e-6), f"Weight drift on {k1}"


def test_atomic_checkpoint_failure_never_overwrites_existing_good_checkpoint(tmp_path: Path):
    """A mid-write crash leaves existing verified checkpoint & best_adapter intact with no temp dirs."""
    model = TinyAdapterModel()
    optim = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=1)
    run_dir = tmp_path / "atomic_guard"

    base_state = {
        "optimizer": optim.state_dict(),
        "scheduler": sched.state_dict(),
        "grad_scaler": {},
        "global_step": 2,
        "successful_update_steps": 2,
        "epoch": 0,
        "sample_index_in_epoch": 4,
        "sampler_state": {"mode": "none", "seed": 42, "epoch": 0, "cursor": 4},
        "best_val_loss": 1.23,
        "early_stopping": {"best_val_loss": 1.23, "stale_evals": 0},
        "python_rng": None,
        "numpy_rng": None,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": None,
        "precision": "fp16",
        "dataset_fingerprint": "ds1",
        "base_model_revision": PINNED_BASE_REVISION,
        "train_config": {"rank": 16},
        "pronunciation_dict_fingerprint": "d1",
        "pronunciation_dict_version": "1.0",
    }
    ckpt_dir, _ = save_checkpoint_atomic(
        run_dir, "checkpoint-2", save_adapter_fn=lambda p: _save_tiny_adapter(model, p), training_state=base_state
    )
    orig_manifest_sha = sha256_file(ckpt_dir / "checkpoint_manifest.json")
    orig_adapter_sha = sha256_file(ckpt_dir / "adapter_model.safetensors")

    def _failing_adapter_saver(p: Path):
        (p / "adapter_model.safetensors").write_bytes(b"corrupt-partial")
        raise OSError("Simulated disk full mid-checkpoint")

    with pytest.raises(OSError, match="Simulated disk full"):
        save_checkpoint_atomic(
            run_dir, "checkpoint-2", save_adapter_fn=_failing_adapter_saver, training_state=base_state
        )

    assert sha256_file(ckpt_dir / "checkpoint_manifest.json") == orig_manifest_sha
    assert sha256_file(ckpt_dir / "adapter_model.safetensors") == orig_adapter_sha
    verify_checkpoint_dir(ckpt_dir, check_loadable=True)
    assert not list(run_dir.glob(".tmp-*"))
    assert not list(run_dir.glob(".old-*"))

    # Same atomic guarantee for best_adapter
    best_dir = save_adapter_dir_atomic(
        run_dir, "best_adapter", save_adapter_fn=lambda p: _save_tiny_adapter(model, p),
        meta_path=run_dir / "best.json", meta_payload={"step": 2, "loss": 1.23},
    )
    best_sha = sha256_file(best_dir / "adapter_model.safetensors")
    with pytest.raises(OSError):
        save_adapter_dir_atomic(
            run_dir, "best_adapter", save_adapter_fn=_failing_adapter_saver,
            meta_path=run_dir / "best.json", meta_payload={"step": 3, "loss": 0.99},
        )
    assert sha256_file(best_dir / "adapter_model.safetensors") == best_sha
    assert json.loads((run_dir / "best.json").read_text(encoding="utf-8"))["step"] == 2


def test_missing_and_corrupt_checkpoint_handling(tmp_path: Path):
    """Missing, truncated, tampered, or unreadable checkpoints raise clear CheckpointError."""
    run_dir = tmp_path / "corrupt_run"
    run_dir.mkdir()

    # Empty run dir -> clear error
    with pytest.raises(CheckpointError, match="No checkpoints found"):
        resolve_resume_checkpoint(run_dir, "latest")
    with pytest.raises(CheckpointError, match="not found"):
        resolve_resume_checkpoint(run_dir, str(run_dir / "checkpoint-99"))

    # Create two valid checkpoints (checkpoint-2 and checkpoint-4)
    train_rows = [{"file_name": f"t{i}.wav", "split": "train"} for i in range(8)]
    val_rows = [{"file_name": f"v{i}.wav", "split": "validation"} for i in range(2)]
    fp32_spec = resolve_precision("fp32", "cpu")
    args = _make_run_args(run=run_dir.name, steps=4, grad_accum=1, eval_every=2, precision="fp32")
    _run_tiny_experiment(run_dir, args=args, train_rows=train_rows, val_rows=val_rows, precision_spec=fp32_spec)

    # Corrupt latest (checkpoint-4) adapter weights -> explicit & latest both fail clearly (and hint checkpoint-2)
    ckpt4 = run_dir / "checkpoint-4"
    (ckpt4 / "adapter_model.safetensors").write_bytes(b"corrupted-bytes")
    with pytest.raises(CheckpointError, match="size mismatch|checksum mismatch"):
        resolve_resume_checkpoint(run_dir, str(ckpt4))
    with pytest.raises(CheckpointError, match="checkpoint-2"):
        resolve_resume_checkpoint(run_dir, "latest")

    # Corrupt training_state.pt on checkpoint-2 -> fails clearly
    ckpt2 = run_dir / "checkpoint-2"
    (ckpt2 / "training_state.pt").write_bytes(b"not-a-torch-file")
    with pytest.raises(CheckpointError, match="size mismatch|checksum mismatch"):
        resolve_resume_checkpoint(run_dir, str(ckpt2))

    # Delete manifest -> fails clearly
    (ckpt2 / "checkpoint_manifest.json").unlink()
    with pytest.raises(CheckpointError, match="manifest missing"):
        verify_checkpoint_dir(ckpt2)


def test_resume_refuses_mismatched_dataset_precision_base_rev_and_dict(tmp_path: Path):
    """Resume strictly refuses mismatched dataset, precision, base revision, or pronunciation dict."""
    state = {
        "dataset_fingerprint": "ds_A",
        "precision": "fp16",
        "base_model_revision": PINNED_BASE_REVISION,
        "pronunciation_dict_fingerprint": "dict_A",
        "pronunciation_dict_version": "1.0",
    }
    # Exact match passes
    validate_resume_compatibility(
        state,
        expected_dataset_fingerprint="ds_A",
        expected_precision="fp16",
        expected_base_model_revision=PINNED_BASE_REVISION,
        expected_pronunciation_dict_fingerprint="dict_A",
        expected_pronunciation_dict_version="1.0",
    )

    with pytest.raises(ResumeMismatchError, match="dataset_fingerprint mismatch"):
        validate_resume_compatibility(
            state,
            expected_dataset_fingerprint="ds_B",
            expected_precision="fp16",
            expected_base_model_revision=PINNED_BASE_REVISION,
            expected_pronunciation_dict_fingerprint="dict_A",
        )
    with pytest.raises(ResumeMismatchError, match="precision mismatch"):
        validate_resume_compatibility(
            state,
            expected_dataset_fingerprint="ds_A",
            expected_precision="bf16",
            expected_base_model_revision=PINNED_BASE_REVISION,
            expected_pronunciation_dict_fingerprint="dict_A",
        )
    with pytest.raises(ResumeMismatchError, match="base_model_revision mismatch"):
        validate_resume_compatibility(
            state,
            expected_dataset_fingerprint="ds_A",
            expected_precision="fp16",
            expected_base_model_revision="0" * 40,
            expected_pronunciation_dict_fingerprint="dict_A",
        )
    with pytest.raises(ResumeMismatchError, match="pronunciation_dict_fingerprint mismatch"):
        validate_resume_compatibility(
            state,
            expected_dataset_fingerprint="ds_A",
            expected_precision="fp16",
            expected_base_model_revision=PINNED_BASE_REVISION,
            expected_pronunciation_dict_fingerprint="dict_B",
        )

    # End-to-end inside run_training_loop: refuse silent precision switch or dataset/dict change on --resume latest
    train_rows = [{"file_name": f"t{i}.wav", "split": "train"} for i in range(6)]
    val_rows = [{"file_name": f"v{i}.wav", "split": "validation"} for i in range(2)]
    run_dir = tmp_path / "mismatch_run"
    fp32_spec = resolve_precision("fp32", "cpu")
    args1 = _make_run_args(run=run_dir.name, steps=2, grad_accum=1, eval_every=2, precision="fp32")
    _run_tiny_experiment(run_dir, args=args1, train_rows=train_rows, val_rows=val_rows,
                         precision_spec=fp32_spec, dataset_fingerprint="ds_v1", pron_fp="dict_v1")
    orig_config_bytes = (run_dir / "config.json").read_bytes()

    # Wrong precision on resume -> refused AND config.json stays completely untouched!
    fake_fp16_spec = PrecisionSpec(
        requested="fp16", mode="fp16", device_type="cpu",
        autocast_dtype=torch.float16, export_dtype=torch.float16,
        use_autocast=False, use_grad_scaler=True, native_bf16=False,
    )
    args_wrong_prec = _make_run_args(run=run_dir.name, steps=4, grad_accum=1, eval_every=2, precision="fp16", resume="latest")
    with pytest.raises(ResumeMismatchError, match="precision"):
        _run_tiny_experiment(run_dir, args=args_wrong_prec, train_rows=train_rows, val_rows=val_rows,
                             precision_spec=fake_fp16_spec, scaler=ControlledFakeGradScaler(),
                             dataset_fingerprint="ds_v1", pron_fp="dict_v1")
    assert (run_dir / "config.json").read_bytes() == orig_config_bytes

    # Wrong dataset fingerprint on resume -> refused AND config.json stays completely untouched!
    args_wrong_ds = _make_run_args(run=run_dir.name, steps=4, grad_accum=1, eval_every=2, precision="fp32", resume="latest")
    with pytest.raises(ResumeMismatchError, match="dataset_fingerprint"):
        _run_tiny_experiment(run_dir, args=args_wrong_ds, train_rows=train_rows, val_rows=val_rows,
                             precision_spec=fp32_spec, dataset_fingerprint="ds_v2", pron_fp="dict_v1")
    assert (run_dir / "config.json").read_bytes() == orig_config_bytes

    # Wrong pronunciation dict fingerprint on resume -> refused AND config.json stays untouched!
    with pytest.raises(ResumeMismatchError, match="pronunciation_dict_fingerprint"):
        _run_tiny_experiment(run_dir, args=args_wrong_ds, train_rows=train_rows, val_rows=val_rows,
                             precision_spec=fp32_spec, dataset_fingerprint="ds_v1", pron_fp="dict_v2")
    assert (run_dir / "config.json").read_bytes() == orig_config_bytes

    # Corrupt checkpoint on resume (even with matching config + extended steps=6) -> refused AND config.json stays untouched!
    (run_dir / "checkpoint-2" / "adapter_model.safetensors").write_bytes(b"corrupted")
    args_corrupt = _make_run_args(run=run_dir.name, steps=6, grad_accum=1, eval_every=2, precision="fp32", resume="latest")
    with pytest.raises(CheckpointError):
        _run_tiny_experiment(run_dir, args=args_corrupt, train_rows=train_rows, val_rows=val_rows,
                             precision_spec=fp32_spec, dataset_fingerprint="ds_v1", pron_fp="dict_v1")
    assert (run_dir / "config.json").read_bytes() == orig_config_bytes


def test_drive_backup_atomic_copy_and_verification(tmp_path: Path):
    """Verified checkpoints copy atomically to mounted Drive backup dir (temp dir on F:)."""
    train_rows = [{"file_name": f"t{i}.wav", "split": "train"} for i in range(6)]
    val_rows = [{"file_name": f"v{i}.wav", "split": "validation"} for i in range(2)]
    run_dir = tmp_path / "drive_run"
    drive_dir = tmp_path / "mounted_drive_backup"
    fp32_spec = resolve_precision("fp32", "cpu")

    args = _make_run_args(
        run=run_dir.name, steps=2, grad_accum=1, eval_every=2, precision="fp32",
        drive_backup_dir=str(drive_dir),
    )
    _run_tiny_experiment(run_dir, args=args, train_rows=train_rows, val_rows=val_rows, precision_spec=fp32_spec)

    backed_ckpt = drive_dir / run_dir.name / "checkpoint-2"
    verify_checkpoint_dir(backed_ckpt, check_loadable=True)
    assert sha256_file(backed_ckpt / "adapter_model.safetensors") == sha256_file(
        run_dir / "checkpoint-2" / "adapter_model.safetensors"
    )
    assert (drive_dir / run_dir.name / "best_adapter" / "adapter_model.safetensors").is_file()
    assert (drive_dir / run_dir.name / "config.json").is_file()
    assert (drive_dir / run_dir.name / "best.json").is_file()
    assert not list((drive_dir / run_dir.name).glob(".tmp-*"))

    # Corrupting source checkpoint must make backup refuse to overwrite the good Drive copy!
    good_backup_sha = sha256_file(backed_ckpt / "adapter_model.safetensors")
    (run_dir / "checkpoint-2" / "adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(CheckpointError):
        backup_checkpoint_to_drive(run_dir / "checkpoint-2", drive_dir, run_name=run_dir.name, run_dir=run_dir)
    assert sha256_file(backed_ckpt / "adapter_model.safetensors") == good_backup_sha
    verify_checkpoint_dir(backed_ckpt, check_loadable=True)


# ── Section 9: Bounded Balanced/Weighted Train-Only Sampler & Gate Tests ────

def test_bounded_balanced_sampler_reproducibility_resume_cap_and_train_only(tmp_path: Path):
    """Balanced/weighted sampler is reproducible, repeat-capped, resumable, and strictly train-only."""
    rows = [{"file_name": f"n{i}.wav", "split": "train", "prosody_tags": ["normal"]} for i in range(20)]
    rows += [{"file_name": f"q{i}.wav", "split": "train", "prosody_tags": ["question", "rise"]} for i in range(2)]
    rows += [{"file_name": "en0.wav", "split": "train", "prosody_tags": ["english", "foreign_name"]}]
    rows += [{"file_name": f"u{i}.wav", "split": "train", "prosody_tags": ["pitch_uncertain", "high"]} for i in range(3)]
    rows += [{"file_name": f"su{i}.wav", "split": "train", "prosody_tags": ["speaker_uncertain", "english"]} for i in range(2)]

    # 1. Reproducibility & repeat cap in balanced mode
    s1 = BoundedWeightedSampler(rows, seed=777, mode="balanced", max_repeat=3, split="train")
    s2 = BoundedWeightedSampler(rows, seed=777, mode="balanced", max_repeat=3, split="train")
    assert list(s1) == list(s2)
    assert s1.repeat_counts() == s2.repeat_counts()
    reps = s1.repeat_counts()
    assert len(reps) == len(rows)
    assert all(1 <= count <= 3 for count in reps.values())
    # Rare non-uncertain tags get boosted (>= 2), uncertainty rows stay strictly at 1!
    assert reps[22] >= 2  # en0.wav (1 of 23 non-uncertain rows) boosted but capped <= 3
    for u_idx in range(23, 28):
        assert s1.bounded_weights[u_idx] == 1.0
        assert reps[u_idx] == 1

    # 2. Extreme explicit weights strictly clamped to [1.0, max_repeat]
    ext_w = [100.0 if i == 0 else (0.1 if i == 1 else 2.0) for i in range(len(rows))]
    bounded = compute_bounded_sample_weights(rows, mode="weighted", max_repeat=3, weights=ext_w, split="train")
    assert bounded[0] == 3.0 and bounded[1] == 1.0 and bounded[2] == 2.0
    _order, ext_reps, _ = build_bounded_epoch_indices(
        rows, seed=777, epoch=0, mode="weighted", max_repeat=3, weights=ext_w, split="train"
    )
    assert all(1 <= c <= 3 for c in ext_reps.values())

    # 3. Exact resume cursor (zero duplicated or dropped samples)
    full_epoch = list(s1)
    cut = 9
    s1.set_cursor(cut)
    saved_state = s1.state_dict()
    s_resumed = BoundedWeightedSampler(rows, seed=777, mode="balanced", max_repeat=3, split="train")
    s_resumed.load_state_dict(saved_state)
    assert full_epoch[:cut] + list(s_resumed) == full_epoch

    # Tampered seed/config rejected on load_state_dict
    s_wrong = BoundedWeightedSampler(rows, seed=888, mode="balanced", max_repeat=3, split="train")
    with pytest.raises(ValueError, match="mismatch"):
        s_wrong.load_state_dict(saved_state)

    # 4. Strictly train-only enforcement
    with pytest.raises(ValueError, match="TRAIN-only"):
        BoundedWeightedSampler(rows, seed=777, mode="balanced", split="validation")
    with pytest.raises(ValueError, match="TRAIN-only"):
        BoundedWeightedSampler(rows, seed=777, mode="balanced", split="heldout")
    bad_rows = copy.deepcopy(rows)
    bad_rows[0]["split"] = "validation"
    with pytest.raises(ValueError, match="non-train row"):
        BoundedWeightedSampler(bad_rows, seed=777, mode="balanced", split="train")

    # 5. End-to-end inside run_training_loop: validation split is completely untouched!
    val_rows = [
        {"file_name": f"v{i}.wav", "split": "validation", "prosody_tags": ["question"] if i == 0 else ["normal"]}
        for i in range(4)
    ]
    val_seen = []
    fp32_spec = resolve_precision("fp32", "cpu")
    args = _make_run_args(
        run="sampler_val_check", steps=2, grad_accum=2, eval_every=2,
        precision="fp32", sampler_mode="balanced", max_sample_repeat=3,
    )
    _run_tiny_experiment(
        tmp_path / "sampler_val_check", args=args, train_rows=rows, val_rows=val_rows,
        precision_spec=fp32_spec, observed_val_indices=val_seen,
    )
    # Two validations ran (step 0 and step 2), each visiting exact unmodified [0, 1, 2, 3].
    assert val_seen == [0, 1, 2, 3, 0, 1, 2, 3]


    # 6. Integration with pitch.compute_training_sample_weights via train.resolve_train_sample_weights
    pitch_weights = train_4promax.resolve_train_sample_weights(rows, sampler_mode="balanced", max_repeat=3)
    assert pitch_weights is not None and len(pitch_weights) == len(rows)
    assert all(1.0 <= w <= 3.0 for w in pitch_weights)
    for u_idx in range(23, 28):
        assert pitch_weights[u_idx] == 1.0


def test_training_blocks_unapproved_or_dict_changed_release(tmp_path: Path):
    """verified_release strictly enforces human approval, integrity, base rev, and pronunciation dict lock."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dict_path = tmp_path / "pronunciation_dict.json"
    v1_dict = {
        "schema_version": 2,
        "version": "1.0",
        "entries": [
            {
                "term": "Al",
                "approved": False,
                "status": "candidate_needs_review",
                "candidates": ["Al", "A-l"],
            }
        ],
    }
    dict_path.write_text(json.dumps(v1_dict), encoding="utf-8")

    # Missing release blocks
    with patch("train.DATA", data_dir):
        with pytest.raises(ValueError, match="No reviewed dataset release"):
            train_4promax.verified_release(dict_path)

    # Build a valid release fixture
    (data_dir / "queue.json").write_text("[]", encoding="utf-8")
    (data_dir / "decisions.json").write_text("{}", encoding="utf-8")
    (data_dir / "train.parquet").write_bytes(b"fake-train-parquet")
    (data_dir / "validation.parquet").write_bytes(b"fake-val-parquet")
    text_pipe_sha = sha256_file(FINETUNE_4PROMAX / "text_pipeline.py")
    dict_fp = sha256_file(dict_path)

    release = {
        "review_mode": "human_reviewed",
        "human_clip_review": True,
        "base_revision": PINNED_BASE_REVISION,
        "text_pipeline_sha256": text_pipe_sha,
        "queue_sha256": sha256_file(data_dir / "queue.json"),
        "decisions_sha256": sha256_file(data_dir / "decisions.json"),
        "pronunciation_dict_fingerprint": dict_fp,
        "pronunciation_dict_version": "1.0",
        "counts": {"train": 100, "validation": 20, "heldout": 20},
        "files": {
            "train.parquet": sha256_file(data_dir / "train.parquet"),
            "validation.parquet": sha256_file(data_dir / "validation.parquet"),
        },
    }
    release["dataset_fingerprint"] = train_4promax.compute_release_dataset_fingerprint(release)
    (data_dir / "release.json").write_text(json.dumps(release), encoding="utf-8")

    with patch("train.DATA", data_dir):
        ok = train_4promax.verified_release(dict_path)
        assert ok["base_revision"] == PINNED_BASE_REVISION

        # Dictionary modified after build -> MUST BLOCK!
        v2_dict = {
            "schema_version": 2,
            "version": "1.1",
            "entries": [
                {
                    "term": "Al",
                    "approved": False,
                    "status": "candidate_needs_review",
                    "candidates": ["Al", "A-l", "A ru"],
                }
            ],
        }
        dict_path.write_text(json.dumps(v2_dict), encoding="utf-8")
        with pytest.raises(ValueError, match="Pronunciation dictionary changed"):
            train_4promax.verified_release(dict_path)

        # Invalid/malformed dictionary JSON must raise loudly (never silently fall back)!
        bad_dict_path = tmp_path / "bad_dict.json"
        bad_dict_path.write_text(json.dumps({"schema_version": 2, "entries": {"Al": "bad"}}), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid structured pronunciation dictionary"):
            train_4promax.verified_release(bad_dict_path)

        # Restore dict, mark release unapproved -> MUST BLOCK!
        dict_path.write_text(json.dumps(v1_dict), encoding="utf-8")
        bad_release = {**release, "approved": False}
        (data_dir / "release.json").write_text(json.dumps(bad_release), encoding="utf-8")
        with pytest.raises(ValueError, match="unapproved"):
            train_4promax.verified_release(dict_path)

        # Wrong base revision -> MUST BLOCK!
        bad_rev = {**release, "base_revision": "deadbeef" * 5}
        (data_dir / "release.json").write_text(json.dumps(bad_rev), encoding="utf-8")
        with pytest.raises(ValueError, match="BASE_REVISION"):
            train_4promax.verified_release(dict_path)


def test_cli_precision_flags_present_across_scripts():
    """All training/merge/eval CLIs expose consistent --precision auto|fp16|bf16|fp32 flags."""
    # 4promax/train.py
    ap = train_4promax.build_arg_parser()
    parsed = ap.parse_args([
        "--run", "r1", "--precision", "auto", "--resume", "latest",
        "--drive-backup-dir", "F:/backup", "--sampler-mode", "balanced",
        "--max-sample-repeat", "3", "--max-consecutive-overflows", "8",
    ])
    assert parsed.precision == "auto"
    assert parsed.resume == "latest"
    assert parsed.sampler_mode == "balanced"
    assert parsed.max_sample_repeat == 3
    assert parsed.max_consecutive_overflows == 8

    # finetune/train_lora.py
    import train_lora
    with patch("sys.argv", ["train_lora.py", "--data", "x.jsonl", "--no-bf16", "--device", "cpu"]):
        targs = train_lora.parse_args()
        spec = train_lora.resolve_cli_precision(targs)
        assert spec.mode == "fp32"
    with patch("sys.argv", ["train_lora.py", "--data", "x.jsonl", "--no-bf16", "--precision", "bf16"]):
        targs_bad = train_lora.parse_args()
        with pytest.raises(ValueError, match="Cannot combine --no-bf16"):
            train_lora.resolve_cli_precision(targs_bad)

    # finetune/merge_lora.py
    import merge_lora
    with patch("sys.argv", ["merge_lora.py", "--adapter", "a", "--out", "o", "--precision", "fp16"]):
        margs = merge_lora.parse_args()
        assert margs.precision == "fp16"
        assert margs.base_revision == PINNED_BASE_REVISION


def test_hub_loader_forwards_pinned_base_revision():
    """load_v3_turbo_checkpoint forwards revision to HF config & hf_hub_download for Hub repos."""
    from vieneu._v3_turbo_engine import hub_load_v3_turbo as hl

    seen = {}

    class _DummyModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(2))

        def tie_weights(self):
            return None

    def _fake_cfg(repo_id, **kwargs):
        seen["cfg"] = (repo_id, kwargs)
        return SimpleNamespace()

    def _fake_dl(repo_id, filename, **kwargs):
        seen["dl"] = (repo_id, filename, kwargs)
        return "fake.safetensors"

    with (
        patch.object(hl.VieNeuV3TurboConfig, "from_pretrained", side_effect=_fake_cfg),
        patch.object(hl, "VieNeuV3TurboForTTS", side_effect=_DummyModel),
        patch.object(hl, "hf_hub_download", side_effect=_fake_dl),
        patch.object(hl, "load_model", return_value=([], [])),
    ):
        hl.load_v3_turbo_checkpoint(
            "pnnbao-ump/VieNeu-TTS-v3-Turbo",
            device=torch.device("cpu"),
            dtype=torch.float32,
            subfolder="update",
            revision=PINNED_BASE_REVISION,
        )

    assert seen["cfg"][1].get("revision") == PINNED_BASE_REVISION
    assert seen["dl"][2].get("revision") == PINNED_BASE_REVISION
