"""One train-only speaker anchor for every supervised utterance and inference chunk."""
import json

import numpy as np

from common import DATA, digest


def load_anchor(release):
    if release.get("conditioning") != "fixed_train_speaker_anchor":
        return None
    path = DATA/"speaker_anchor.json"
    if digest(path) != release["files"][path.name]:
        raise ValueError("Fixed speaker anchor changed since release")
    values = json.loads(path.read_text())
    vector = np.asarray(values["speaker_embedding"],np.float32)
    if vector.shape != (192,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < .5:
        raise ValueError("Invalid fixed speaker anchor")
    if values.get("source_split") != "train":
        raise ValueError("Speaker anchor must be computed from training data only")
    return vector


def move_batch(batch,anchor=None,device="cuda"):
    values = {k:v.to(device) for k,v in batch.items()}
    if anchor is not None:
        import torch
        values["speaker_emb"] = torch.as_tensor(anchor,device=device,dtype=torch.float32).expand(
            values["speaker_emb"].shape[0],-1)
    return values
