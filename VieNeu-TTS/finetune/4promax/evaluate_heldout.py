"""Teacher-forcing check on the frozen reviewed held-out set, after model selection."""
import argparse
import json
import math

from common import DATA, HOME, write_json
from train import verified_release
from conditioning import load_anchor, move_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",required=True)
    args = ap.parse_args()
    release = verified_release()
    anchor = load_anchor(release)
    run = (HOME/"runs"/args.run).resolve()
    if run.parent != (HOME/"runs").resolve() or not (run/"package.json").exists():
        raise ValueError("Need a completed packaged supervised run")
    if (run/"heldout_metrics.json").exists():
        raise ValueError("Held-out metrics already exist; do not repeatedly tune on held-out")
    import torch
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    from vieneu_lora import V3TurboLoraDataset, load_rows, compute_loss
    model_path = run/"merged"
    tokenizer = AutoTokenizer.from_pretrained(str(model_path),subfolder="update",trust_remote_code=True)
    model = load_v3_turbo_checkpoint(str(model_path),subfolder="update",device="cuda",dtype=torch.float32)
    model.eval(); model.config.use_cache=False
    dataset = V3TurboLoraDataset(load_rows(DATA/"heldout.parquet"),tokenizer,model.config,max_length=1024)
    if len(dataset) != release["counts"]["heldout"]:
        raise ValueError("Held-out rows dropped by loader")
    train_blocks = {r["source_block"] for r in load_rows(DATA/"train.parquet")}
    validation_blocks = {r["source_block"] for r in load_rows(DATA/"validation.parquet")}
    if {r["source_block"] for r in dataset.rows} & (train_blocks | validation_blocks):
        raise ValueError("Held-out source-block leakage")
    values = []
    with torch.no_grad():
        for batch in DataLoader(dataset,batch_size=1,shuffle=False,collate_fn=dataset.collate):
            batch = move_batch(batch,anchor)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss,metrics = compute_loss(model,batch)
            record = {"loss":loss.item(),**metrics}
            if not all(math.isfinite(v) for v in record.values()):
                raise ValueError("Nonfinite held-out metric")
            values.append(record)
    result = {"rows":len(values),"metrics":{k:sum(r[k] for r in values)/len(values) for k in values[0]},
              "per_clip":[{"file_name":r["file_name"],**v} for r,v in zip(dataset.rows,values)],
              "not_a_speaker_or_prosody_quality_score":True}
    write_json(run/"heldout_metrics.json",result)
    print(json.dumps(result["metrics"]))


if __name__ == "__main__":
    main()
