"""One train-only speaker anchor for every supervised utterance and inference chunk."""
import json
from pathlib import Path

import numpy as np

from common import DATA, digest


def load_anchor(release, data_dir=None):
    if release.get("conditioning") != "fixed_train_speaker_anchor":
        return None
    base_data = Path(data_dir) if data_dir is not None else DATA
    path = base_data / "speaker_anchor.json"
    if digest(path) != release["files"][path.name]:
        raise ValueError("Fixed speaker anchor changed since release")
    values = json.loads(path.read_text(encoding="utf-8"))
    vector = np.asarray(values["speaker_embedding"], np.float32)
    if vector.shape != (192,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 0.5:
        raise ValueError("Invalid fixed speaker anchor")
    if values.get("source_split") != "train":
        raise ValueError("Speaker anchor must be computed from training data only")
    expected_fp = release.get("speaker_anchor_fingerprint")
    if expected_fp and values.get("speaker_anchor_sha256") and values["speaker_anchor_sha256"] != expected_fp:
        raise ValueError("Speaker anchor fingerprint mismatch")
    anchor_splits = values.get("anchor_splits")
    if anchor_splits and any(s != "train" for s in anchor_splits):
        raise ValueError("Speaker anchor contains non-training clips")
    return vector


def move_batch(batch, anchor=None, device="cuda"):
    values = {k: v.to(device) for k, v in batch.items()}
    if anchor is not None:
        import torch

        values["speaker_emb"] = torch.as_tensor(anchor, device=device, dtype=torch.float32).expand(
            values["speaker_emb"].shape[0], -1
        )
    return values
