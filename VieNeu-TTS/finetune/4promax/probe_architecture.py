"""Inspect stored base tensor shapes without loading a GPU model or training."""
import json
import math
import re
from pathlib import Path

from safetensors import safe_open
from common import BASE, BASE_REVISION, HOME, base_path, digest, write_json
from vieneu_lora.lora import TARGETS


def main():
    base = Path(base_path())
    weights = base/"update/model.safetensors"
    with safe_open(weights,framework="np") as f:
        shapes = {name:f.get_slice(name).get_shape() for name in f.keys()}
    matches = {}
    for target,pattern in TARGETS.items():
        selected = {name:shape for name,shape in shapes.items()
                    if name.endswith(".weight") and len(shape)==2 and re.fullmatch(pattern,name[:-7])}
        if not selected:
            raise ValueError("LoRA target matches no stored modules: " + target)
        matches[target] = {"linear_modules":len(selected),
                           "lora_parameters_by_rank":{str(rank):sum(rank*sum(s) for s in selected.values()) for rank in (16,32,64)},
                           "modules":selected}
    report = {"base":BASE,"revision":BASE_REVISION,"path":str(base),"checkpoint_sha256":digest(weights),
              "config":json.loads((base/"update/config.json").read_text()),
              "stored_parameter_entries":sum(math.prod(s) for s in shapes.values()),
              "targets":matches,"training_vram_validated":False,"no_training_performed":True}
    write_json(HOME/"architecture_probe.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("config","targets")},indent=2))
    print(json.dumps({k:{x:y for x,y in v.items() if x != "modules"} for k,v in matches.items()},indent=2))


if __name__ == "__main__":
    main()
