"""Supervised 4Promax LoRA trainer with Colab T4 FP16 safety, atomic resumable checkpoints,
Drive backup, and bounded train-only weighted/balanced sampling."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import common
from common import BASE, BASE_REVISION, DATA, HOME, REPO, base_path, digest, write_json
from conditioning import load_anchor, move_batch
from vieneu_lora.data import BoundedWeightedSampler, build_bounded_epoch_indices
from vieneu_lora.utils import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointError,
    ConsecutiveOverflowError,
    FP16StepGuard,
    NonFiniteGradientError,
    NonFiniteLossError,
    PrecisionSpec,
    ResumeMismatchError,
    assert_fp32_master_weights,
    autocast_context,
    backup_checkpoint_to_drive,
    capture_rng_states,
    make_grad_scaler,
    resolve_precision,
    resolve_resume_checkpoint,
    restore_rng_states,
    save_adapter_dir_atomic,
    save_checkpoint_atomic,
    sha256_file,
    sha256_json,
    validate_resume_compatibility,
)


def initializer_identity(path, rank, target):
    adapter = Path(path).resolve()
    parent = adapter.parent
    if adapter.name != "best_adapter" or parent.parent != (HOME / "runs").resolve():
        raise ValueError("Initializer must be a best adapter from an isolated 4Promax run")
    if not (parent / "complete.json").exists():
        raise ValueError("Parent training is incomplete")
    config = json.loads((parent / "config.json").read_text(encoding="utf-8"))
    if config["rank"] != rank or config["target"] != target or config["base_revision"] != BASE_REVISION:
        raise ValueError("Initializer rank, target or base differs")
    best = json.loads((parent / "best.json").read_text(encoding="utf-8"))
    if best["step"] <= 0:
        raise ValueError("Initializer is not trained")
    return {
        "adapter": str(adapter),
        "parent_run": parent.name,
        "parent_step": best["step"],
        "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        "parent_release_sha256": best["release_sha256"],
    }


def training_order(rows, seed, epoch, emotion_repeat=1):
    """Legacy-compatible deterministic training order (delegates to bounded train-only helper)."""
    order, _reps, _weights = build_bounded_epoch_indices(
        rows,
        seed=seed,
        epoch=epoch,
        mode="emotion" if emotion_repeat > 1 else "none",
        max_repeat=max(1, int(emotion_repeat)),
        emotion_repeat=max(1, int(emotion_repeat)),
        split="train",
    )
    return order


def active_pronunciation_dict_info(dict_path: Optional[str | Path] = None) -> Dict[str, Optional[str]]:
    """Resolve active pronunciation dictionary metadata (path, SHA-256 fingerprint, version)."""
    raw: Optional[Dict[str, Any]] = None
    try:
        import text_pipeline  # type: ignore
    except ImportError:
        text_pipeline = None
    if text_pipeline is not None:
        fn = getattr(text_pipeline, "pronunciation_dict_info", None)
        if callable(fn):
            raw = fn(dict_path)

    if raw is None:
        fn = getattr(common, "pronunciation_dict_info", None)
        if callable(fn):
            try:
                raw = fn(dict_path) if dict_path is not None else fn()
            except TypeError:
                raw = fn()

    if isinstance(raw, dict):
        fp = raw.get("fingerprint") or raw.get("pronunciation_dict_fingerprint")
        ver = raw.get("version") or raw.get("pronunciation_dict_version")
        p = raw.get("path")
        return {"path": str(p) if p else None, "fingerprint": fp, "version": str(ver) if ver is not None else None}

    candidate = dict_path or os.getenv("V4_PRONUNCIATION")
    if not candidate:
        default_dict = REPO / "finetune/4promax/pronunciation_dict.json"
        if default_dict.is_file():
            candidate = str(default_dict)
    if not candidate:
        return {"path": None, "fingerprint": None, "version": None}
    p = Path(candidate)
    if not p.is_file():
        raise FileNotFoundError(f"Configured pronunciation dictionary does not exist: {p}")
    version = None
    try:
        payload = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict) and payload.get("version") is not None:
            version = str(payload.get("version"))
    except Exception as exc:
        raise ValueError(f"Unreadable pronunciation dictionary {p}: {exc}") from exc
    return {"path": str(p.resolve()), "fingerprint": sha256_file(p), "version": version}


def compute_release_dataset_fingerprint(release: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 dataset fingerprint matching ``common.compute_dataset_fingerprint``."""
    fn = getattr(common, "compute_dataset_fingerprint", None)
    if callable(fn):
        return str(fn(release))
    canonical = {
        k: release.get(k)
        for k in (
            "files",
            "counts",
            "base_revision",
            "text_pipeline_sha256",
            "pronunciation_dict_fingerprint",
            "queue_sha256",
            "decisions_sha256",
            "review_mode",
            "data_version",
        )
    }
    return sha256_json(canonical)


def verified_release(pronunciation_dict_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Verify review gate, release integrity, base revision, and pronunciation dictionary lock."""
    path = DATA / "release.json"
    if not path.exists():
        raise ValueError("No reviewed dataset release. Run prepare.py --build after listening review.")
    release = json.loads(path.read_text(encoding="utf-8"))
    review_mode = release.get("review_mode")
    if review_mode not in ("human_reviewed", "automatic_approximate"):
        raise ValueError(f"Unsupported or unapproved review_mode in release.json: {review_mode!r}")
    if review_mode == "human_reviewed" and release.get("human_clip_review") is not True:
        raise ValueError("Missing explicit human review record")
    if release.get("approved") is False:
        raise ValueError("Dataset release is marked unapproved; complete human review before training.")
    if review_mode == "automatic_approximate":
        if release.get("human_clip_review") is not False or digest(DATA / "screening_policy.json") != release["screening_policy_sha256"]:
            raise ValueError("Automatic review provenance is inconsistent")
    if release.get("base_revision") and release["base_revision"] != BASE_REVISION:
        raise ValueError(
            f"Prepared dataset base_revision ({release['base_revision']!r}) differs from pinned "
            f"BASE_REVISION ({BASE_REVISION!r})"
        )
    if release["text_pipeline_sha256"] != digest(REPO / "finetune/4promax/text_pipeline.py"):
        raise ValueError("Phonemization changed since reviewed encoding; rebuild a new release")
    for name, expected in release["files"].items():
        if digest(DATA / name) != expected:
            raise ValueError("Dataset changed since release: " + name)
    for name, key in (("queue.json", "queue_sha256"), ("decisions.json", "decisions_sha256")):
        if digest(DATA / name) != release[key]:
            raise ValueError("Review state changed. Revalidate the release before training.")

    # Verify dataset_fingerprint if stored in release.json.
    fn = getattr(common, "compute_dataset_fingerprint", None)
    if callable(fn) and release.get("dataset_fingerprint"):
        expected_ds_fp = str(fn(release))
        if release["dataset_fingerprint"] != expected_ds_fp:
            raise ValueError(
                "Dataset release dataset_fingerprint mismatch; release manifest may have been altered."
            )

    # Verify pronunciation dictionary fingerprint if recorded in release.json.
    if "pronunciation_dict_fingerprint" in release:
        dict_info = active_pronunciation_dict_info(pronunciation_dict_path)
        if release.get("pronunciation_dict_fingerprint") != dict_info.get("fingerprint"):
            raise ValueError(
                "Pronunciation dictionary changed since reviewed dataset build "
                f"(release={release.get('pronunciation_dict_fingerprint')!r}, "
                f"active={dict_info.get('fingerprint')!r}); rebuild a new release before training."
            )

    counts = release.get("counts") or {}
    if int(counts.get("train", 0)) <= 0:
        raise ValueError("Dataset release contains zero approved training rows.")
    return release


def resolve_train_sample_weights(
    rows: Sequence[Dict[str, Any]],
    *,
    sampler_mode: str,
    max_repeat: int,
) -> Optional[List[float]]:
    """Ask ``pitch.compute_training_sample_weights`` for bounded train-only weights when appropriate."""
    if sampler_mode not in ("weighted", "balanced"):
        return None
    if any(r.get("sample_weight") is not None for r in rows):
        return None
    try:
        import pitch  # type: ignore
    except ImportError:
        return None
    fn = getattr(pitch, "compute_training_sample_weights", None)
    if callable(fn):
        result = fn(rows, max_repeat=float(max_repeat), split="train", strict_train_only=True)
        if isinstance(result, dict) and "weights" in result:
            return [float(w) for w in result["weights"]]
        if isinstance(result, (list, tuple)):
            return [float(w) for w in result]
    return None


def _default_save_adapter(peft, path: Path, tokenizer=None) -> Path:
    from vieneu_lora import save_adapter
    return save_adapter(peft, path, tokenizer)


def _default_load_adapter(peft, path: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(peft, load_file(str(path / "adapter_model.safetensors")))


def run_training_loop(
    *,
    model,
    peft,
    train_ds,
    val_ds,
    out: Path,
    config: Dict[str, Any],
    precision_spec: PrecisionSpec,
    device,
    optim,
    sched,
    scaler,
    step_guard: FP16StepGuard,
    args,
    dataset_fingerprint: str,
    pronunciation_dict_fingerprint: Optional[str],
    pronunciation_dict_version: Optional[str],
    base_model_revision: str = BASE_REVISION,
    anchor=None,
    tokenizer=None,
    save_adapter_fn: Optional[Callable[[Path], Any]] = None,
    load_adapter_fn: Optional[Callable[[Path], Any]] = None,
    move_batch_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    loss_fn: Optional[Callable[[Any, Dict[str, Any]], Tuple[Any, Dict[str, float]]]] = None,
    train_weights: Optional[Sequence[float]] = None,
    architecture_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Core supervised training, validation, atomic checkpoint, resume, and Drive backup loop.

    Separated from CLI/model loading so both real training and synthetic/mocked unit tests
    exercise the exact same precision, FP16 overflow, checkpointing, resume, and sampler code.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from vieneu_lora import compute_loss
    from vieneu_lora.lora import trainable_parameters

    out = Path(out).resolve()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=True)
    parameters = list(trainable_parameters(model))
    if not parameters:
        raise ValueError("Model has zero trainable parameters.")
    assert_fp32_master_weights(model, parameters)

    if save_adapter_fn is None:
        save_adapter_fn = lambda p: _default_save_adapter(peft, p, tokenizer)
    if load_adapter_fn is None:
        load_adapter_fn = lambda p: _default_load_adapter(peft, p)
    if move_batch_fn is None:
        move_batch_fn = lambda b: move_batch(b, anchor, device=device)
    if loss_fn is None:
        loss_fn = compute_loss

    # Validation split is NEVER reweighted or resampled.
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=val_ds.collate)

    sampler_mode = config["sampler_mode"]
    max_repeat = int(config["max_sample_repeat"])
    if train_weights is None:
        train_weights = resolve_train_sample_weights(
            train_ds.rows, sampler_mode=sampler_mode, max_repeat=max_repeat
        )
    train_sampler = BoundedWeightedSampler(
        train_ds.rows,
        seed=args.seed,
        mode=sampler_mode,
        max_repeat=max_repeat,
        emotion_repeat=args.emotion_repeat,
        weights=train_weights,
        split="train",
    )

    config_path = out / "config.json"
    if args.resume:
        if config_path.exists():
            original_config = json.loads(config_path.read_text(encoding="utf-8"))
            original_config.setdefault("min_epochs", 0)
            original_config.setdefault("emotion_repeat", 1)
            original_config.setdefault("precision", precision_spec.mode)
            original_config.setdefault("precision_requested", original_config.get("precision", "auto"))
            original_config.setdefault("sampler_mode", "emotion" if original_config.get("emotion_repeat", 1) > 1 else "none")
            original_config.setdefault("max_sample_repeat", max(3, int(original_config.get("emotion_repeat", 1))))
            original_config.setdefault("max_grad_norm", 1.0)
            original_config.setdefault("max_consecutive_overflows", 10)
            original_config.setdefault("save_every", 0)
            original_config.setdefault("dataset_fingerprint", dataset_fingerprint)
            original_config.setdefault("pronunciation_dict_fingerprint", pronunciation_dict_fingerprint)
            original_config.setdefault("pronunciation_dict_version", pronunciation_dict_version)
            # Allow --drive-backup-dir or --steps extension? Keep strict check on dataset/precision/arch/sampler.
            immutable_keys = (
                "target", "rank", "lr", "batch_size", "grad_accum", "seed",
                "precision", "dataset_fingerprint", "base_revision",
                "pronunciation_dict_fingerprint", "sampler_mode", "max_sample_repeat", "emotion_repeat",
            )
            diff_keys = [
                k for k in immutable_keys
                if k in original_config and k in config and original_config[k] != config[k]
            ]
            if diff_keys:
                raise ResumeMismatchError(
                    "Resume configuration or dataset differs from original run on: " + ", ".join(diff_keys)
                )

    step, epoch, offset, best, stale = 0, 0, 0, float("inf"), 0
    if args.resume:
        checkpoint_dir, _ckpt_manifest = resolve_resume_checkpoint(out, args.resume, enforce_same_run=True)
        state = torch.load(str(checkpoint_dir / "training_state.pt"), map_location="cpu", weights_only=False)
        validate_resume_compatibility(
            state,
            expected_dataset_fingerprint=dataset_fingerprint,
            expected_precision=precision_spec.mode,
            expected_base_model_revision=base_model_revision,
            expected_pronunciation_dict_fingerprint=pronunciation_dict_fingerprint,
            expected_pronunciation_dict_version=pronunciation_dict_version,
        )
        if precision_spec.use_grad_scaler and not state.get("grad_scaler"):
            raise ResumeMismatchError("Missing FP16 GradScaler state")
        if state.get("successful_update_steps") != state["global_step"]:
            raise ResumeMismatchError("Inconsistent optimizer update count")
        for key in ("scheduler_horizon", "batch_size", "grad_accum", "lr", "rank", "target",
                    "seed", "sampler_mode", "max_sample_repeat", "base_checkpoint_sha256",
                    "eval_every", "patience", "min_epochs", "max_grad_norm", "emotion_repeat"):
            if state.get("train_config", {}).get(key) != config.get(key):
                raise ResumeMismatchError("Checkpoint configuration differs: " + key)
        load_adapter_fn(checkpoint_dir)
        optim.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        if precision_spec.use_grad_scaler and state.get("grad_scaler"):
            scaler.load_state_dict(state["grad_scaler"])
        step_guard.load_state_dict(state)
        step = int(state["global_step"])
        epoch = int(state["epoch"])
        offset = int(state["sample_index_in_epoch"])
        best = float(state["best_val_loss"])
        early_state = state.get("early_stopping") or {}
        stale = int(early_state.get("stale_evals", state.get("stale", 0)))
        train_sampler.load_state_dict(state["sampler_state"])
        if train_sampler.epoch != epoch or train_sampler.cursor != offset:
            raise ResumeMismatchError("Sampler and checkpoint positions disagree")
        restore_rng_states(state, device_type=precision_spec.device_type)

    # Persist config.json / architecture.json ONLY after resume verification passes so a
    # rejected/corrupt/mismatched --resume never clobbers the existing run config on disk.
    out.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    if architecture_info is not None:
        write_json(out / "architecture.json", architecture_info)

    log = (out / "metrics.jsonl").open("a", encoding="utf-8")
    drive_backup_dir = getattr(args, "drive_backup_dir", None)
    save_every = int(getattr(args, "save_every", 0) or 0)
    last_backup_receipt: Optional[Dict[str, Any]] = None

    def record(values: Dict[str, Any]) -> None:
        print(json.dumps(values), flush=True)
        log.write(json.dumps(values) + "\n")
        log.flush()

    def evaluate() -> Dict[str, float]:
        model.eval()
        totals = {"loss": 0.0, "text_loss": 0.0, "audio_loss": 0.0, "acc_cb0": 0.0}
        n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch_fn(batch)
                with autocast_context(precision_spec):
                    loss, metrics = loss_fn(model, batch)
                values = {"loss": float(loss.detach().float().item()), **{k: float(v) for k, v in metrics.items()}}
                if not all(math.isfinite(v) for v in values.values()):
                    raise NonFiniteLossError(f"Non-finite validation metric at step {step}: {values}")
                for k in totals:
                    totals[k] += values.get(k, 0.0)
                n += 1
        model.train()
        return {k: v / max(n, 1) for k, v in totals.items()}

    def validation() -> Dict[str, float]:
        nonlocal best, stale
        values = evaluate()
        record({"step": step, "successful_update_steps": step_guard.successful_update_steps, "split": "validation", **values})
        if values["loss"] < best:
            best, stale = values["loss"], 0
            save_adapter_dir_atomic(
                out,
                "best_adapter",
                save_adapter_fn=save_adapter_fn,
                meta_path=out / "best.json",
                meta_payload={
                    "step": step,
                    "successful_update_steps": step_guard.successful_update_steps,
                    **values,
                    "precision": precision_spec.mode,
                    "release_sha256": config.get("release_sha256", ""),
                    "dataset_fingerprint": dataset_fingerprint,
                    "base_model_revision": base_model_revision,
                    "pronunciation_dict_fingerprint": pronunciation_dict_fingerprint,
                    "pronunciation_dict_version": pronunciation_dict_version,
                },
            )
        else:
            stale += 1
        return values

    def checkpoint() -> Path:
        nonlocal last_backup_receipt
        rng_states = capture_rng_states()
        state_payload = {
            "optimizer": optim.state_dict(),
            "scheduler": sched.state_dict(),
            "grad_scaler": scaler.state_dict() if hasattr(scaler, "state_dict") else {},
            "global_step": int(step),
            "successful_update_steps": int(step_guard.successful_update_steps),
            "attempted_update_steps": int(step_guard.attempted_update_steps),
            "consecutive_overflows": int(step_guard.consecutive_overflows),
            "total_overflows": int(step_guard.total_overflows),
            "epoch": int(epoch),
            "sample_index_in_epoch": int(offset),
            "sampler_state": train_sampler.state_dict(),
            "best_val_loss": float(best),
            "early_stopping": {
                "best_val_loss": float(best),
                "stale_evals": int(stale),
                "patience": int(args.patience),
                "min_epochs": int(args.min_epochs),
            },
            **rng_states,
            "precision": precision_spec.mode,
            "precision_spec": precision_spec.to_dict(),
            "dataset_fingerprint": dataset_fingerprint,
            "base_model_repo": BASE,
            "base_model_revision": base_model_revision,
            "train_config": config,
            "pronunciation_dict_fingerprint": pronunciation_dict_fingerprint,
            "pronunciation_dict_version": pronunciation_dict_version,
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        }
        ckpt_dir, _manifest = save_checkpoint_atomic(
            out,
            f"checkpoint-{step}",
            save_adapter_fn=save_adapter_fn,
            training_state=state_payload,
            update_latest=True,
        )
        if drive_backup_dir:
            last_backup_receipt = backup_checkpoint_to_drive(
                ckpt_dir,
                drive_backup_dir,
                run_name=out.name,
                run_dir=out,
                include_best_adapter=True,
            )
            record({"step": step, "split": "drive_backup", "destination": last_backup_receipt["destination"], "verified": True})
        return ckpt_dir

    if not args.resume:
        validation()
    if precision_spec.device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    last_saved_step = step if args.resume else -1
    try:
        while step < args.steps and not (stale >= args.patience and epoch >= args.min_epochs):
            order = train_sampler.set_epoch(epoch, offset=offset)
            loader = DataLoader(
                torch.utils.data.Subset(train_ds, order[offset:]),
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=train_ds.collate,
                num_workers=0,
                generator=torch.Generator().manual_seed(args.seed + epoch),
            )
            batches = iter(loader)
            remaining = len(loader)
            while remaining and step < args.steps and not (stale >= args.patience and epoch >= args.min_epochs):
                count = min(args.grad_accum, remaining)
                optim.zero_grad(set_to_none=True)
                totals = {"loss": 0.0, "text_loss": 0.0, "audio_loss": 0.0, "acc_cb0": 0.0}
                for _ in range(count):
                    batch = next(batches)
                    size = int(batch["input_ids"].shape[0])
                    batch = move_batch_fn(batch)
                    with autocast_context(precision_spec):
                        loss, metrics = loss_fn(model, batch)
                    loss_val = step_guard.check_loss(loss, metrics, optimizer=optim)
                    scaler.scale(loss / count).backward()
                    for k, v in {"loss": loss_val, **{mk: float(mv) for mk, mv in metrics.items()}}.items():
                        if k in totals:
                            totals[k] += v / count
                    offset += size
                remaining -= count
                train_sampler.set_cursor(offset)

                outcome = step_guard.step(optim, sched, parameters, scaler, precision_spec)
                if outcome.overflow:
                    record({
                        "step": step,
                        "successful_update_steps": step_guard.successful_update_steps,
                        "epoch": epoch,
                        "sample_index_in_epoch": offset,
                        "split": "overflow",
                        "precision": precision_spec.mode,
                        "scale_before": outcome.scale_before,
                        "scale_after": outcome.scale_after,
                        "consecutive_overflows": outcome.consecutive_overflows,
                        "total_overflows": outcome.total_overflows,
                        "grad_norm": outcome.grad_norm,
                        "lr": sched.get_last_lr()[0],
                    })
                    continue

                step += 1
                peak_vram = (
                    int(torch.cuda.max_memory_allocated())
                    if (precision_spec.device_type == "cuda" and torch.cuda.is_available())
                    else 0
                )
                record({
                    "step": step,
                    "successful_update_steps": step_guard.successful_update_steps,
                    "epoch": epoch,
                    "sample_index_in_epoch": offset,
                    "split": "train",
                    "precision": precision_spec.mode,
                    **totals,
                    "lr": sched.get_last_lr()[0],
                    "grad_norm": outcome.grad_norm,
                    "abnormal_grad": outcome.abnormal_grad,
                    "scaler_scale": outcome.scale_after,
                    "total_overflows": outcome.total_overflows,
                    "peak_vram_bytes": peak_vram,
                })
                did_eval = False
                if offset >= len(order):
                    epoch += 1
                    offset = 0
                    train_sampler.set_epoch(epoch, offset=0)
                if step % args.eval_every == 0:
                    validation()
                    did_eval = True
                if step != args.steps and ((save_every > 0 and step % save_every == 0) or (save_every == 0 and did_eval)):
                    checkpoint()
                    last_saved_step = step
            if offset >= len(order):
                epoch += 1
                offset = 0
                train_sampler.set_epoch(epoch, offset=0)

        if step % args.eval_every != 0:
            validation()
        save_adapter_dir_atomic(out, "last_adapter", save_adapter_fn=save_adapter_fn)
        if last_saved_step != step:
            checkpoint()
        summary = {
            "step": step,
            "successful_update_steps": step_guard.successful_update_steps,
            "attempted_update_steps": step_guard.attempted_update_steps,
            "total_overflows": step_guard.total_overflows,
            "best_loss": best,
            "complete_epochs": epoch,
            "early_stopped": stale >= args.patience and epoch >= args.min_epochs,
            "precision": precision_spec.mode,
            "dataset_fingerprint": dataset_fingerprint,
            "base_model_revision": base_model_revision,
            "pronunciation_dict_fingerprint": pronunciation_dict_fingerprint,
            "pronunciation_dict_version": pronunciation_dict_version,
            "sampler_summary": train_sampler.summary(),
        }
        write_json(out / "complete.json", summary)
        return summary
    finally:
        log.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", choices=["backbone", "all"], default="backbone")
    ap.add_argument("--rank", type=int, choices=[16, 32, 64], default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0, help="Checkpoint cadence in successful steps (0 = match --eval-every)")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-epochs", type=int, default=0, help="Do not early-stop before this many complete data passes")
    ap.add_argument("--emotion-repeat", type=int, choices=[1, 2, 3], default=1,
                    help="Additional exposure only for accepted emotional TRAIN utterances")
    ap.add_argument("--sampler-mode", choices=["none", "emotion", "weighted", "balanced"], default=None,
                    help="Train-only bounded sampler mode (never alters validation/heldout)")
    ap.add_argument("--max-sample-repeat", type=int, default=3,
                    help="Maximum per-epoch repeat factor per sample for train-only weighted/balanced sampler")
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto",
                    help="Compute precision: auto (T4->fp16+GradScaler, Ampere+->bf16, CPU->fp32), fp16, bf16, fp32")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-consecutive-overflows", type=int, default=10,
                    help="Abort safely if this many consecutive FP16 gradient overflows occur")
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--resume", help="Checkpoint directory path inside this run, or 'latest'")
    ap.add_argument("--drive-backup-dir", default=None,
                    help="Optional mounted Google Drive directory for atomic verified checkpoint backup")
    ap.add_argument("--pronunciation-dict", default=None,
                    help="Optional pronunciation dictionary path (must match dataset release fingerprint)")
    ap.add_argument("--init-adapter", help="Warm-start a NEW run from a completed 4Promax best adapter")
    return ap


def main():
    ap = build_arg_parser()
    args = ap.parse_args()
    release = verified_release(args.pronunciation_dict)  # No model/GPU allocation before the review gate.
    anchor = load_anchor(release)
    initialization = initializer_identity(args.init_adapter, args.rank, args.target) if args.init_adapter else None
    if any(x <= 0 for x in (args.steps, args.batch_size, args.grad_accum, args.eval_every, args.patience, args.lr, args.max_consecutive_overflows, args.max_sample_repeat)):
        raise ValueError("Training settings must be positive")
    if args.min_epochs < 0 or args.save_every < 0 or args.max_grad_norm < 0:
        raise ValueError("min_epochs, save_every, and max_grad_norm cannot be negative")
    out = (HOME / "runs" / args.run).resolve()
    if out.parent != (HOME / "runs").resolve():
        raise ValueError("Run must be a simple folder name")
    if out.exists() and not args.resume:
        raise ValueError("Refusing to overwrite existing run")

    import numpy as np
    import torch
    from transformers import AutoTokenizer, get_scheduler
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    from vieneu_lora import V3TurboLoraDataset, attach_lora, load_rows
    from vieneu_lora.lora import trainable_parameters

    precision_spec = resolve_precision(args.precision, args.device)
    device = torch.device(precision_spec.device_type)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    base = base_path()
    if release["base_revision"] != BASE_REVISION:
        raise ValueError("Prepared dataset and training base revisions differ")

    dict_info = active_pronunciation_dict_info(args.pronunciation_dict)
    dataset_fingerprint = release.get("dataset_fingerprint") or compute_release_dataset_fingerprint(release)
    pron_fp = release.get("pronunciation_dict_fingerprint", dict_info.get("fingerprint"))
    pron_ver = release.get("pronunciation_dict_version", dict_info.get("version"))

    tokenizer = AutoTokenizer.from_pretrained(base, subfolder="update", trust_remote_code=True)
    # Master weights MUST stay in FP32 for FP16/BF16 numerical safety.
    model = load_v3_turbo_checkpoint(base, subfolder="update", device=device, dtype=torch.float32)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft = attach_lora(model, r=args.rank, alpha=args.rank * 2, dropout=0.05, target=args.target)
    if initialization:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        weights = load_file(str(Path(initialization["adapter"]) / "adapter_model.safetensors"))
        expected = get_peft_model_state_dict(peft)
        if set(weights) != set(expected) or any(weights[k].shape != expected[k].shape for k in weights):
            raise ValueError("Initializer adapter tensors do not match this architecture")
        set_peft_model_state_dict(peft, weights)
        actual = get_peft_model_state_dict(peft)
        if any(not torch.equal(actual[k].detach().cpu(), weights[k]) for k in weights):
            raise ValueError("Initializer weights were not loaded exactly")

    datasets = {
        s: V3TurboLoraDataset(load_rows(DATA / (s + ".parquet")), tokenizer, model.config, max_length=1024)
        for s in ("train", "validation")
    }
    for split, ds in datasets.items():
        if len(ds) != release["counts"][split]:
            raise ValueError("Dataset loader dropped reviewed rows; resolve sequence budget/shape before training")
    if {r["source_block"] for r in datasets["train"].rows} & {r["source_block"] for r in datasets["validation"].rows}:
        raise ValueError("Source-block leakage")

    train_ds, val_ds = datasets["train"], datasets["validation"]
    parameters = list(trainable_parameters(model))
    assert_fp32_master_weights(model, parameters)

    optim = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = get_scheduler(
        "cosine",
        optim,
        num_warmup_steps=max(1, math.ceil(args.steps * 0.05)),
        num_training_steps=args.steps,
    )
    scaler = make_grad_scaler(precision_spec)
    step_guard = FP16StepGuard(
        max_grad_norm=args.max_grad_norm,
        max_consecutive_overflows=args.max_consecutive_overflows,
    )

    sampler_mode = args.sampler_mode or ("emotion" if args.emotion_repeat > 1 else "none")
    config = {k: v for k, v in vars(args).items() if k not in ("resume",)}
    config["scheduler_horizon"] = args.steps
    config["precision_requested"] = args.precision
    config["precision"] = precision_spec.mode
    config["precision_spec"] = precision_spec.to_dict()
    config["sampler_mode"] = sampler_mode
    if initialization:
        config["initialization"] = initialization
    else:
        config.pop("init_adapter", None)
    config["release_sha256"] = digest(DATA / "release.json")
    config["dataset_fingerprint"] = dataset_fingerprint
    config["base_repo"] = BASE
    config["base_revision"] = BASE_REVISION
    config["pronunciation_dict_fingerprint"] = pron_fp
    config["pronunciation_dict_version"] = pron_ver
    config["review_mode"] = release.get("review_mode", "human_reviewed")
    config["data_version"] = release.get("data_version", "")
    if anchor is not None:
        config["conditioning"] = "fixed_train_speaker_anchor"
    config["base_checkpoint_sha256"] = digest(Path(base) / "update/model.safetensors")

    architecture_info = {
        "trainable_params": sum(p.numel() for p in parameters),
        "total_params": sum(p.numel() for p in model.parameters()),
        "modules": [n for n, p in model.named_parameters() if p.requires_grad],
        "device": str(device),
        "precision": precision_spec.to_dict(),
        "gpu": torch.cuda.get_device_name(0) if (device.type == "cuda" and torch.cuda.is_available()) else None,
        "total_vram": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if (device.type == "cuda" and torch.cuda.is_available())
            else 0
        ),
    }

    run_training_loop(
        model=model,
        peft=peft,
        train_ds=train_ds,
        val_ds=val_ds,
        out=out,
        config=config,
        precision_spec=precision_spec,
        device=device,
        optim=optim,
        sched=sched,
        scaler=scaler,
        step_guard=step_guard,
        args=args,
        dataset_fingerprint=dataset_fingerprint,
        pronunciation_dict_fingerprint=pron_fp,
        pronunciation_dict_version=pron_ver,
        base_model_revision=BASE_REVISION,
        anchor=anchor,
        tokenizer=tokenizer,
        architecture_info=architecture_info,
    )


if __name__ == "__main__":
    main()
