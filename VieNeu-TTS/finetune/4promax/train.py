"""Supervised 4Promax LoRA trainer with explicit validation and resumable checkpoints."""
import argparse
import json
import math
import random
import time

from common import BASE, BASE_REVISION, DATA, HOME, REPO, base_path, digest, write_json
from conditioning import load_anchor, move_batch


def initializer_identity(path,rank,target):
    from pathlib import Path
    adapter=Path(path).resolve()
    parent=adapter.parent
    if adapter.name!="best_adapter" or parent.parent!=(HOME/"runs").resolve():
        raise ValueError("Initializer must be a best adapter from an isolated 4Promax run")
    if not (parent/"complete.json").exists(): raise ValueError("Parent training is incomplete")
    config=json.loads((parent/"config.json").read_text())
    if config["rank"]!=rank or config["target"]!=target or config["base_revision"]!=BASE_REVISION:
        raise ValueError("Initializer rank, target or base differs")
    best=json.loads((parent/"best.json").read_text())
    if best["step"]<=0: raise ValueError("Initializer is not trained")
    return {"adapter":str(adapter),"parent_run":parent.name,"parent_step":best["step"],
        "adapter_sha256":digest(adapter/"adapter_model.safetensors"),
        "parent_release_sha256":best["release_sha256"]}


def training_order(rows,seed,epoch,emotion_repeat=1):
    import torch
    indices=list(range(len(rows)))
    emotion=[i for i,r in enumerate(rows) if r.get("emotion_tokens")]
    for _ in range(emotion_repeat-1): indices.extend(emotion)
    generator=torch.Generator().manual_seed(seed+epoch)
    return [indices[i] for i in torch.randperm(len(indices),generator=generator).tolist()]


def verified_release():
    path = DATA / "release.json"
    if not path.exists():
        raise ValueError("No reviewed dataset release. Run prepare.py --build after listening review.")
    release = json.loads(path.read_text())
    if release.get("review_mode") == "automatic_approximate":
        if release.get("human_clip_review") is not False or digest(DATA/"screening_policy.json") != release["screening_policy_sha256"]:
            raise ValueError("Automatic review provenance is inconsistent")
    if release["text_pipeline_sha256"] != digest(REPO/"finetune/4promax/text_pipeline.py"):
        raise ValueError("Phonemization changed since reviewed encoding; rebuild a new release")
    for name,expected in release["files"].items():
        if digest(DATA/name) != expected:
            raise ValueError("Dataset changed since release: " + name)
    for name,key in (("queue.json","queue_sha256"),("decisions.json","decisions_sha256")):
        if digest(DATA/name) != release[key]:
            raise ValueError("Review state changed. Revalidate the release before training.")
    return release


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", choices=["backbone","all"], default="backbone")
    ap.add_argument("--rank", type=int, choices=[16,32,64], default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-epochs", type=int, default=0,help="Do not early-stop before this many complete data passes")
    ap.add_argument("--emotion-repeat", type=int, choices=[1,2,3],default=1,
                    help="Additional exposure only for accepted emotional TRAIN utterances")
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--resume", help="Checkpoint directory from the same run")
    ap.add_argument("--init-adapter",help="Warm-start a NEW run from a completed 4Promax best adapter")
    args = ap.parse_args()
    release = verified_release()  # No model/GPU allocation before the review gate.
    anchor = load_anchor(release)
    initialization=initializer_identity(args.init_adapter,args.rank,args.target) if args.init_adapter else None
    if any(x<=0 for x in (args.steps,args.batch_size,args.grad_accum,args.eval_every,args.patience,args.lr)):
        raise ValueError("Training settings must be positive")
    if args.min_epochs < 0:
        raise ValueError("Minimum epochs cannot be negative")
    out = (HOME/"runs"/args.run).resolve()
    if out.parent != (HOME/"runs").resolve():
        raise ValueError("Run must be a simple folder name")
    if out.exists() and not args.resume:
        raise ValueError("Refusing to overwrite existing run")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_scheduler
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    from vieneu_lora import V3TurboLoraDataset, attach_lora, compute_loss, load_rows, save_adapter
    from vieneu_lora.lora import trainable_parameters
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    base = base_path()
    if release["base_revision"] != BASE_REVISION:
        raise ValueError("Prepared dataset and training base revisions differ")
    tokenizer = AutoTokenizer.from_pretrained(base,subfolder="update",trust_remote_code=True)
    model = load_v3_turbo_checkpoint(base,subfolder="update",device="cuda",dtype=torch.float32)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.semantic_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    peft = attach_lora(model,r=args.rank,alpha=args.rank*2,dropout=.05,target=args.target)
    if initialization:
        from safetensors.torch import load_file
        from peft import get_peft_model_state_dict,set_peft_model_state_dict
        weights=load_file(str(__import__("pathlib").Path(initialization["adapter"])/"adapter_model.safetensors"))
        expected=get_peft_model_state_dict(peft)
        if set(weights)!=set(expected) or any(weights[k].shape!=expected[k].shape for k in weights):
            raise ValueError("Initializer adapter tensors do not match this architecture")
        set_peft_model_state_dict(peft,weights)
        actual=get_peft_model_state_dict(peft)
        if any(not torch.equal(actual[k].detach().cpu(),weights[k]) for k in weights):
            raise ValueError("Initializer weights were not loaded exactly")
    datasets = {s:V3TurboLoraDataset(load_rows(DATA/(s+".parquet")),tokenizer,model.config,max_length=1024)
                for s in ("train","validation")}
    for split,ds in datasets.items():
        if len(ds) != release["counts"][split]:
            raise ValueError("Dataset loader dropped reviewed rows; resolve sequence budget/shape before training")
    if {r["source_block"] for r in datasets["train"].rows} & {r["source_block"] for r in datasets["validation"].rows}:
        raise ValueError("Source-block leakage")
    train_ds,val_ds = datasets["train"],datasets["validation"]
    val_loader = DataLoader(val_ds,batch_size=1,shuffle=False,collate_fn=val_ds.collate)
    parameters = list(trainable_parameters(model))
    optim = torch.optim.AdamW(parameters,lr=args.lr,weight_decay=.01,betas=(.9,.95))
    sched = get_scheduler("cosine",optim,num_warmup_steps=max(1,math.ceil(args.steps*.05)),num_training_steps=args.steps)
    out.mkdir(parents=True,exist_ok=True)
    config = {k:v for k,v in vars(args).items() if k != "resume"}
    if initialization: config["initialization"]=initialization
    else: config.pop("init_adapter",None)
    config["release_sha256"] = digest(DATA/"release.json")
    config["base_revision"] = BASE_REVISION
    config["review_mode"] = release.get("review_mode","human_reviewed")
    config["data_version"] = release.get("data_version","")
    if anchor is not None:
        config["conditioning"]="fixed_train_speaker_anchor"
    config["base_checkpoint_sha256"] = digest(__import__("pathlib").Path(base)/"update/model.safetensors")
    config_path = out/"config.json"
    if args.resume:
        original_config = json.loads(config_path.read_text())
        original_config.setdefault("min_epochs",0)
        original_config.setdefault("emotion_repeat",1)
        if original_config != config:
            raise ValueError("Resume configuration or dataset differs from original run")
    write_json(config_path,config)
    write_json(out/"architecture.json",{"trainable_params":sum(p.numel() for p in parameters),
               "total_params":sum(p.numel() for p in model.parameters()),
               "modules":[n for n,p in model.named_parameters() if p.requires_grad],
               "gpu":torch.cuda.get_device_name(0),"total_vram":torch.cuda.get_device_properties(0).total_memory})
    step,epoch,offset,best,stale = 0,0,0,float("inf"),0
    if args.resume:
        from pathlib import Path
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        checkpoint = Path(args.resume).resolve()
        if checkpoint.parent != out:
            raise ValueError("Resume checkpoint must belong to this run")
        set_peft_model_state_dict(peft,load_file(str(checkpoint/"adapter_model.safetensors")))
        state = torch.load(checkpoint/"training_state.pt",map_location="cpu",weights_only=False)
        optim.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        step,epoch,offset,best,stale = (state[k] for k in ("step","epoch","offset","best","stale"))
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"]); random.setstate(state["python_rng"])
    log = (out/"metrics.jsonl").open("a",encoding="utf-8")
    def record(values):
        print(json.dumps(values),flush=True)
        log.write(json.dumps(values)+"\n"); log.flush()
    def evaluate():
        model.eval()
        totals = {"loss":0.,"text_loss":0.,"audio_loss":0.,"acc_cb0":0.}
        n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch(batch,anchor)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss,metrics = compute_loss(model,batch)
                values = {"loss":loss.item(),**metrics}
                if not all(math.isfinite(v) for v in values.values()):
                    raise ValueError("Nonfinite validation metric")
                for k,v in values.items(): totals[k] += v
                n += 1
        model.train()
        return {k:v/n for k,v in totals.items()}
    def validation():
        nonlocal best,stale
        values = evaluate()
        record({"step":step,"split":"validation",**values})
        if values["loss"] < best:
            best,stale = values["loss"],0
            save_adapter(peft,out/"best_adapter",tokenizer)
            write_json(out/"best.json",{"step":step,**values,"release_sha256":config["release_sha256"]})
        else:
            stale += 1
    def checkpoint():
        path = out/f"checkpoint-{step}"
        save_adapter(peft,path,tokenizer)
        torch.save({"optimizer":optim.state_dict(),"scheduler":sched.state_dict(),
                    "step":step,"epoch":epoch,"offset":offset,"best":best,"stale":stale,
                    "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
                    "numpy_rng":np.random.get_state(),"python_rng":random.getstate()},path/"training_state.pt")
    if not args.resume:
        validation()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    try:
        while step < args.steps and not (stale >= args.patience and epoch >= args.min_epochs):
            order = training_order(train_ds.rows,args.seed,epoch,args.emotion_repeat)
            loader = DataLoader(torch.utils.data.Subset(train_ds,order[offset:]),batch_size=args.batch_size,
                                shuffle=False,collate_fn=train_ds.collate,num_workers=0,
                                generator=torch.Generator().manual_seed(args.seed+epoch))
            batches = iter(loader)
            remaining = len(loader)
            while remaining and step < args.steps and not (stale >= args.patience and epoch >= args.min_epochs):
                count = min(args.grad_accum,remaining)
                optim.zero_grad(set_to_none=True)
                totals = {"loss":0.,"text_loss":0.,"audio_loss":0.,"acc_cb0":0.}
                for _ in range(count):
                    batch = next(batches)
                    size = batch["input_ids"].shape[0]
                    batch = move_batch(batch,anchor)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        loss,metrics = compute_loss(model,batch)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    (loss/count).backward()
                    for k,v in {"loss":loss.item(),**metrics}.items(): totals[k] += v/count
                    offset += size
                torch.nn.utils.clip_grad_norm_(parameters,1.)
                optim.step(); sched.step(); step += 1; remaining -= count
                record({"step":step,"epoch":epoch,"split":"train",**totals,
                        "lr":sched.get_last_lr()[0],"peak_vram_bytes":torch.cuda.max_memory_allocated()})
                if step % args.eval_every == 0:
                    validation(); checkpoint()
            if offset >= len(order): epoch += 1; offset = 0
        if step % args.eval_every != 0:
            validation()
        save_adapter(peft,out/"last_adapter",tokenizer)
        checkpoint()
        write_json(out/"complete.json",{"step":step,"best_loss":best,
                   "complete_epochs":epoch,"early_stopped":stale>=args.patience and epoch>=args.min_epochs})
    finally:
        log.close()


if __name__ == "__main__":
    main()
