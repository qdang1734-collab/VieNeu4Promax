"""LoRA fine-tuning of VieNeu-TTS v3 Turbo on ONE voice.

The dataset is one speaker (see prepare_dataset.py); the model is conditioned on the
speaker embedding only, with no in-context reference clip, so the merged model speaks
the voice from ``voice="<name>"`` enrolled with make_voice.py (embedding, no reference codes).

    uv run python finetune/train_lora.py --data finetune/dataset/train.parquet --run my_voice --precision auto

Supports Colab T4 FP16 + GradScaler (``--precision auto`` / ``--precision fp16``),
native BF16 GPUs (``--precision bf16``), and FP32 (``--precision fp32``), along with
atomic verified checkpoints, ``--resume <path|latest>``, optional mounted Drive backup,
and bounded train-only weighted/balanced sampling.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "finetune"))

from vieneu_lora import (                                                                   # noqa: E402
    BoundedWeightedSampler,
    FP16StepGuard,
    PINNED_BASE_REPO,
    PINNED_BASE_REVISION,
    V3TurboLoraDataset,
    assert_fp32_master_weights,
    attach_lora,
    autocast_context,
    backup_checkpoint_to_drive,
    capture_rng_states,
    compute_loss,
    load_rows,
    make_grad_scaler,
    resolve_precision,
    resolve_resume_checkpoint,
    restore_rng_states,
    save_adapter,
    save_adapter_dir_atomic,
    save_checkpoint_atomic,
    validate_resume_compatibility,
)
from vieneu_lora.lora import export_merged, merge_lora_into, trainable_parameters            # noqa: E402
from vieneu_lora.utils import NonFiniteLossError, safe_path, sha256_file, write_json_atomic  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="train.parquet from prepare_dataset.py (or .jsonl)")
    ap.add_argument("--run", default="lora_run", help="run name (sub-folder of --output-dir)")
    ap.add_argument("--output-dir", default=str(ROOT / "finetune" / "output"))
    ap.add_argument("--base", default=PINNED_BASE_REPO)
    ap.add_argument("--base-revision", default=PINNED_BASE_REVISION)
    ap.add_argument("--subfolder", default="update", help="weights sub-folder inside --base")
    # LoRA
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target", default="backbone", help="'backbone' (default), 'all' (+acoustic decoder) or a regex")
    ap.add_argument("--unfreeze", default="", help="comma-separated sub-modules to train fully, e.g. xvec_proj")
    # data
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--eval-ratio", type=float, default=0.03)
    ap.add_argument("--sampler-mode", choices=["none", "weighted", "balanced"], default="none",
                    help="Optional bounded weighted/balanced sampler for TRAIN split only")
    ap.add_argument("--max-sample-repeat", type=int, default=3)
    # optimisation
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = use --epochs)")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-consecutive-overflows", type=int, default=10)
    ap.add_argument("--text-loss-weight", type=float, default=1.0)
    ap.add_argument("--audio-loss-weight", type=float, default=8.0)
    ap.add_argument("--grad-checkpoint", action="store_true", help="backbone gradient checkpointing (less VRAM)")
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default=None,
                    help="Compute precision: auto (T4->fp16+GradScaler, Ampere+->bf16, CPU->fp32), fp16, bf16, fp32")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--no-bf16", action="store_true", help="Deprecated alias for --precision fp32")
    # bookkeeping & resume
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None, help="Checkpoint directory path or 'latest'")
    ap.add_argument("--drive-backup-dir", default=None, help="Optional mounted Drive folder for atomic verified checkpoint backup")
    ap.add_argument("--merge", action="store_true", help="also write the merged full model at the end")
    ap.add_argument("--num-workers", type=int, default=0)
    return ap.parse_args()


def resolve_cli_precision(args):
    if args.no_bf16:
        if args.precision is not None and args.precision != "fp32":
            raise ValueError("Cannot combine --no-bf16 with --precision " + str(args.precision))
        req = "fp32"
    else:
        req = args.precision or "auto"
    return resolve_precision(req, args.device)


@torch.no_grad()
def evaluate(model, loader, device, precision_spec, args):
    model.eval()
    tot, n, acc = 0.0, 0, 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast_context(precision_spec):
            loss, m = compute_loss(model, batch, args.text_loss_weight, args.audio_loss_weight)
        lv = float(loss.detach().float().item())
        if not math.isfinite(lv) or not math.isfinite(float(m["acc_cb0"])):
            raise NonFiniteLossError(f"Non-finite validation metric: loss={lv}, acc_cb0={m['acc_cb0']}")
        tot += lv
        acc += float(m["acc_cb0"])
        n += 1
    model.train()
    return (tot / max(n, 1), acc / max(n, 1))


def main() -> None:
    args = parse_args()
    precision_spec = resolve_cli_precision(args)
    device = torch.device(precision_spec.device_type)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_path = safe_path(args.data)
    dataset_fingerprint = sha256_file(data_path)
    out_dir = safe_path(Path(args.output_dir) / args.run)
    train_config = {
        **{k: v for k, v in vars(args).items() if k != "resume"},
        "precision": precision_spec.mode,
        "precision_spec": precision_spec.to_dict(),
        "dataset_fingerprint": dataset_fingerprint,
        "base_model_revision": args.base_revision,
    }

    # ── model + tokenizer (FP32 master weights, autocast per precision_spec) ──
    from transformers import AutoTokenizer, get_scheduler
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    hub_revision = None if Path(args.base).is_dir() else args.base_revision
    print(f"loading {args.base}/{args.subfolder} (rev={hub_revision or 'local'}, device={device}, precision={precision_spec.mode}) ...")
    tok_kwargs = {"subfolder": args.subfolder or "", "trust_remote_code": True}
    if hub_revision is not None:
        tok_kwargs["revision"] = hub_revision
    tokenizer = AutoTokenizer.from_pretrained(args.base, **tok_kwargs)
    model = load_v3_turbo_checkpoint(
        args.base,
        subfolder=args.subfolder or None,
        device=device,
        dtype=torch.float32,
        revision=hub_revision,
    )
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if args.grad_checkpoint:
        model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    unfreeze = [s.strip() for s in args.unfreeze.split(",") if s.strip()]
    peft_model = attach_lora(model, r=args.r, alpha=args.alpha, dropout=args.dropout,
                             target=args.target, unfreeze=unfreeze)
    params = list(trainable_parameters(model))
    assert_fp32_master_weights(model, params)
    n_train = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train/1e6:.2f}M / {n_all/1e6:.1f}M ({100*n_train/n_all:.2f}%)  "
          f"target={args.target} unfreeze={unfreeze} precision={precision_spec.mode}")

    # ── data (eval split is NEVER reweighted or resampled) ──
    rows = load_rows(data_path)
    rng.shuffle(rows)
    n_eval = max(1, int(len(rows) * args.eval_ratio)) if len(rows) >= 20 else 0
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    mk = lambda rs: V3TurboLoraDataset(rs, tokenizer, model.config, max_length=args.max_length)
    train_ds = mk(train_rows)
    eval_ds = mk(eval_rows) if eval_rows else None
    train_sampler = BoundedWeightedSampler(
        train_ds.rows,
        seed=args.seed,
        mode=args.sampler_mode,
        max_repeat=args.max_sample_repeat,
        split="train",
    )
    eval_loader = (
        DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=eval_ds.collate)
        if eval_ds else None
    )
    steps_per_epoch = math.ceil(math.ceil(train_sampler.epoch_length / args.batch_size) / args.grad_accum)
    total_steps = args.max_steps or max(1, math.ceil(args.epochs * max(steps_per_epoch, 1)))
    print(f"train rows {len(train_ds)} (epoch samples {train_sampler.epoch_length}) | "
          f"eval rows {len(eval_ds) if eval_ds else 0} | {steps_per_epoch} steps/epoch | "
          f"{total_steps} total steps | effective batch {args.batch_size * args.grad_accum}")

    # ── optimiser + FP16 safety guard ──
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    sched = get_scheduler("cosine", optim, num_warmup_steps=max(1, math.ceil(total_steps * args.warmup_ratio)),
                          num_training_steps=total_steps)
    scaler = make_grad_scaler(precision_spec)
    step_guard = FP16StepGuard(
        max_grad_norm=args.max_grad_norm,
        max_consecutive_overflows=args.max_consecutive_overflows,
    )

    step, epoch, offset, best_loss = 0, 0, 0, float("inf")
    if args.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        ckpt_dir, _manifest = resolve_resume_checkpoint(out_dir, args.resume, enforce_same_run=True)
        state = torch.load(str(ckpt_dir / "training_state.pt"), map_location="cpu", weights_only=False)
        validate_resume_compatibility(
            state,
            expected_dataset_fingerprint=dataset_fingerprint,
            expected_precision=precision_spec.mode,
            expected_base_model_revision=args.base_revision,
            expected_pronunciation_dict_fingerprint=None,
        )
        set_peft_model_state_dict(peft_model, load_file(str(ckpt_dir / "adapter_model.safetensors")))
        optim.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        if precision_spec.use_grad_scaler and state.get("grad_scaler"):
            scaler.load_state_dict(state["grad_scaler"])
        step_guard.load_state_dict(state)
        step = int(state["global_step"])
        epoch = int(state["epoch"])
        offset = int(state["sample_index_in_epoch"])
        best_loss = float(state["best_val_loss"])
        train_sampler.load_state_dict(state["sampler_state"])
        restore_rng_states(state, device_type=precision_spec.device_type)
        write_json_atomic(out_dir / "train_args.json", train_config)
        print(f"resumed from {ckpt_dir} at step={step}, epoch={epoch}, offset={offset}, best_loss={best_loss:.4f}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out_dir / "train_args.json", train_config)
        if eval_loader:
            l0, a0 = evaluate(model, eval_loader, device, precision_spec, args)
            best_loss = l0
            print(f"[eval] step 0  loss {l0:.4f}  acc_cb0 {a0:.3f}")
        save_adapter_dir_atomic(out_dir, "best_adapter", save_adapter_fn=lambda p: save_adapter(peft_model, p, tokenizer))

    def save_ckpt():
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
            "best_val_loss": float(best_loss),
            "early_stopping": {"best_val_loss": float(best_loss), "stale_evals": 0},
            **capture_rng_states(),
            "precision": precision_spec.mode,
            "precision_spec": precision_spec.to_dict(),
            "dataset_fingerprint": dataset_fingerprint,
            "base_model_repo": args.base,
            "base_model_revision": args.base_revision,
            "train_config": train_config,
            "pronunciation_dict_fingerprint": None,
            "pronunciation_dict_version": None,
        }
        ckpt_dir, _ = save_checkpoint_atomic(
            out_dir,
            f"checkpoint-{step}",
            save_adapter_fn=lambda p: save_adapter(peft_model, p, tokenizer),
            training_state=state_payload,
            update_latest=True,
        )
        if args.drive_backup_dir:
            backup_checkpoint_to_drive(
                ckpt_dir, args.drive_backup_dir, run_name=out_dir.name, run_dir=out_dir, include_best_adapter=True
            )
        return ckpt_dir

    # ── loop ──
    model.train()
    t0 = time.perf_counter()
    run_loss, run_m, logged_steps = 0.0, {"text_loss": 0.0, "audio_loss": 0.0, "acc_cb0": 0.0}, 0
    log = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    try:
        while step < total_steps:
            order = train_sampler.set_epoch(epoch, offset=offset)
            loader = DataLoader(
                torch.utils.data.Subset(train_ds, order[offset:]),
                batch_size=args.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=args.num_workers,
                collate_fn=train_ds.collate,
                pin_memory=(device.type == "cuda"),
            )
            batches = iter(loader)
            remaining = len(loader)
            while remaining and step < total_steps:
                count = min(args.grad_accum, remaining)
                optim.zero_grad(set_to_none=True)
                step_loss, step_m = 0.0, {"text_loss": 0.0, "audio_loss": 0.0, "acc_cb0": 0.0}
                for _ in range(count):
                    batch = next(batches)
                    size = int(batch["input_ids"].shape[0])
                    batch = {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in batch.items()}
                    with autocast_context(precision_spec):
                        loss, m = compute_loss(model, batch, args.text_loss_weight, args.audio_loss_weight)
                    lv = step_guard.check_loss(loss, m, optimizer=optim)
                    scaler.scale(loss / count).backward()
                    step_loss += lv / count
                    for k in step_m:
                        step_m[k] += float(m[k]) / count
                    offset += size
                remaining -= count
                train_sampler.set_cursor(offset)

                outcome = step_guard.step(optim, sched, params, scaler, precision_spec)
                if outcome.overflow:
                    ov = {
                        "step": step, "overflow": True, "precision": precision_spec.mode,
                        "scale_before": outcome.scale_before, "scale_after": outcome.scale_after,
                        "consecutive_overflows": outcome.consecutive_overflows,
                        "total_overflows": outcome.total_overflows,
                    }
                    print(f"[overflow] step={step} skipped (scale {outcome.scale_before}->{outcome.scale_after}, "
                          f"consecutive={outcome.consecutive_overflows})")
                    log.write(json.dumps(ov) + "\n")
                    log.flush()
                    continue

                step += 1
                run_loss += step_loss
                for k in run_m:
                    run_m[k] += step_m[k]
                logged_steps += 1
                if step % args.log_every == 0 or step == 1:
                    denom = max(1, logged_steps)
                    rec = {
                        "step": step,
                        "successful_update_steps": step_guard.successful_update_steps,
                        "epoch": epoch,
                        "sample_index_in_epoch": offset,
                        "precision": precision_spec.mode,
                        "loss": round(run_loss / denom, 4),
                        "lr": sched.get_last_lr()[0],
                        "grad_norm": round(outcome.grad_norm, 4) if outcome.grad_norm is not None else None,
                        "scaler_scale": outcome.scale_after,
                        "elapsed_s": round(time.perf_counter() - t0),
                    }
                    rec.update({k: round(v / denom, 4) for k, v in run_m.items()})
                    print(f"step {step}/{total_steps}  loss {rec['loss']:.4f}  text {rec['text_loss']:.3f}  "
                          f"audio {rec['audio_loss']:.3f}  acc_cb0 {rec['acc_cb0']:.3f}  lr {rec['lr']:.2e}  {rec['elapsed_s']}s")
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    run_loss, run_m, logged_steps = 0.0, {k: 0.0 for k in run_m}, 0
                if eval_loader and step % args.eval_every == 0:
                    le, ae = evaluate(model, eval_loader, device, precision_spec, args)
                    if le < best_loss:
                        best_loss = le
                        save_adapter_dir_atomic(
                            out_dir, "best_adapter", save_adapter_fn=lambda p: save_adapter(peft_model, p, tokenizer)
                        )
                    print(f"[eval] step {step}  loss {le:.4f}  acc_cb0 {ae:.3f}")
                    log.write(json.dumps({"step": step, "eval_loss": round(le, 4), "eval_acc_cb0": round(ae, 4)}) + "\n")
                    log.flush()
                if offset >= len(order):
                    epoch += 1
                    offset = 0
                    train_sampler.set_epoch(epoch, offset=0)
                if step % args.save_every == 0 and step < total_steps:
                    save_ckpt()
            if offset >= len(order):
                epoch += 1
                offset = 0
                train_sampler.set_epoch(epoch, offset=0)

        save_adapter_dir_atomic(out_dir, "adapter", save_adapter_fn=lambda p: save_adapter(peft_model, p, tokenizer))
        if eval_loader:
            le, ae = evaluate(model, eval_loader, device, precision_spec, args)
            if le < best_loss:
                best_loss = le
                save_adapter_dir_atomic(
                    out_dir, "best_adapter", save_adapter_fn=lambda p: save_adapter(peft_model, p, tokenizer)
                )
            print(f"[eval] final  loss {le:.4f}  acc_cb0 {ae:.3f}")
        save_ckpt()
        print(f"adapter saved to {out_dir / 'adapter'}")
        if args.merge:
            merged = merge_lora_into(peft_model)
            export_merged(merged, tokenizer, args.base, out_dir / "merged", subfolder=args.subfolder,
                          dtype=precision_spec.export_dtype)
            print(f"merged model written to {out_dir / 'merged'} (dtype={precision_spec.export_dtype})")
    finally:
        log.close()


if __name__ == "__main__":
    main()
