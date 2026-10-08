"""Run fixed model comparisons and save repeatable artifacts; never initiates training."""
import argparse
import json
import random
import time
import uuid

from common import HOME, PROJECT, REPO, write_json
from inference import synthesize


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-only",action="store_true")
    ap.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    ap.add_argument("--asr",action="store_true")
    ap.add_argument("--suite",choices=["evaluation.json","evaluation_full.json"],default="evaluation.json")
    args = ap.parse_args()
    models = [("legacy",str(PROJECT/"model"))]
    if not args.baseline_only:
        active = HOME/"active_model.json"
        if not active.exists():
            raise ValueError("No supervised 4Promax model yet")
        record = json.loads(active.read_text())
        if not record.get("supervised") or not record.get("inference_smoke_passed"):
            raise ValueError("4Promax package has not passed inference")
        models.append(("4promax",record["model"]))
    suite = json.loads((REPO/"finetune/4promax/evaluation.json").read_text())
    if args.suite == "evaluation_full.json":
        suite += json.loads((REPO/"finetune/4promax/evaluation_full.json").read_text())
    output = HOME/"evaluation"/("suite-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]+".json")
    comparisons = []
    for case in suite:
        for seed in args.seeds:
            values = []
            for variant,model in models:
                audio,generation = synthesize(case["text"],model,seed=seed,asr=args.asr)
                values.append({"variant":variant,"audio":audio,"generation":generation})
            random.SystemRandom().shuffle(values)
            comparisons.append({"case":case["id"],"text":case["text"],"focus":case["focus"],
                                "seed":seed,"outputs":values,"human_review":"pending"})
            write_json(output,{"baseline_only":args.baseline_only,"comparisons":comparisons})
            print(f"completed {case['id']} seed {seed}",flush=True)
    print(str(output))


if __name__ == "__main__":
    main()
