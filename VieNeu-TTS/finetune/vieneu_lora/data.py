"""Training rows -> 2-D token sequences for VieNeu-TTS v3 Turbo (one speaker).

A LoRA here teaches the model ONE voice, so the conditioning is deliberately
minimal: the clip's own speaker embedding and no in-context reference clip. At
inference the voice is called the same way — a speaker embedding enrolled from a
clip of that speaker, no reference codes (``make_voice.py``) — so training and
inference see the same prompt.

A training row is a dict with

    phones            : str            phonemes of the utterance (sea-g2p, as the SDK produces)
    codes             : list[list[int]] (T, n_vq) MOSS codec codes of the utterance
    speaker_embedding : list[float]    192-d x-vector of the clip

``prepare_dataset.py`` writes exactly this layout (parquet).

The model reads one row of ``n_vq + 1`` ids per position: column 0 is the text/slot
token, columns 1..n_vq the audio codes (``audio_pad_token_id`` where there is no audio).
A training sequence is

    [style][TPS] phones... [TPE]          text rows      (audio columns = pad)
    [SGS ] codes of the target, frame 0..T-1
    [EOS ]                                 (audio columns = pad)

which is the prompt the SDK builds at inference time for a voice without reference
codes (``build_prompt_2d(..., ref_codes=None)``) followed by the frames the model has
to produce. The base model was trained with reference dropout, so this no-reference
format is one it already knows.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from vieneu._v3_turbo_engine.prompt_v3_turbo import build_prompt_2d

UNCERTAINTY_TAGS = frozenset({"pitch_uncertain", "speaker_uncertain", "contour_uncertain"})

DEFAULT_PROSODY_TAG_WEIGHTS: Dict[str, float] = {
    "normal": 1.0,
    "middle": 1.0,
    "narration": 1.0,
    "low": 1.5,
    "high": 1.5,
    "rise": 1.75,
    "fall": 1.5,
    "fast": 1.25,
    "slow": 1.25,
    "question": 2.0,
    "exclamation": 2.0,
    "dialogue": 1.5,
    "emphasis": 2.0,
    "emotion": 2.0,
    "english": 1.75,
    "foreign_name": 1.75,
    "pitch_uncertain": 1.0,
    "speaker_uncertain": 1.0,
    "contour_uncertain": 1.0,
}


def extract_row_tags(row: Dict[str, Any]) -> List[str]:
    """Collect deduplicated prosody/category tags from a dataset row."""
    seen: set[str] = set()
    tags: List[str] = []

    def _add(raw: Any) -> None:
        if not raw:
            return
        if isinstance(raw, str):
            items = [raw]
        elif isinstance(raw, (list, tuple, set)):
            items = list(raw)
        else:
            return
        for item in items:
            s = str(item).strip().lower()
            if s and s not in seen:
                seen.add(s)
                tags.append(s)

    _add(row.get("prosody_tags"))
    _add(row.get("suggested_tags"))
    quality = row.get("quality")
    if isinstance(quality, dict):
        _add(quality.get("prosody"))
    if row.get("emotion_tokens"):
        _add(["emotion", "emphasis"])
    return tags


def compute_bounded_sample_weights(
    rows: Sequence[Dict[str, Any]],
    *,
    mode: str = "none",
    max_repeat: int = 3,
    emotion_repeat: int = 1,
    weights: Optional[Sequence[float]] = None,
    tag_weights: Optional[Dict[str, float]] = None,
    split: str = "train",
) -> List[float]:
    """Compute strictly bounded per-sample weights in ``[1.0, max_repeat]`` for TRAIN only.

    Validation and heldout splits are strictly forbidden and raise ``ValueError``.
    Uncertainty tags (``pitch_uncertain``, ``speaker_uncertain``, ``contour_uncertain``)
    are never upweighted.
    """
    if str(split).strip().lower() != "train":
        raise ValueError(
            f"Bounded weighted/balanced sampling is strictly TRAIN-only; refusing to alter '{split}' split."
        )
    for idx, row in enumerate(rows):
        row_split = row.get("split")
        if row_split not in (None, "", "train"):
            raise ValueError(
                f"Bounded weighted/balanced sampling received non-train row {idx} (split={row_split!r}); "
                "validation and heldout distributions must never be altered."
            )
    if not isinstance(max_repeat, int) or isinstance(max_repeat, bool) or max_repeat < 1:
        raise ValueError(f"max_repeat must be an integer >= 1, got {max_repeat!r}")
    if emotion_repeat < 1:
        raise ValueError(f"emotion_repeat must be >= 1, got {emotion_repeat!r}")

    mode_key = str(mode or "none").strip().lower()
    if mode_key not in ("none", "emotion", "weighted", "balanced"):
        raise ValueError(f"Unsupported sampler mode {mode!r}; choose from none, emotion, weighted, balanced.")

    n = len(rows)
    if n == 0:
        return []

    cap = float(max_repeat)

    if mode_key == "none":
        return [1.0] * n

    if mode_key == "emotion":
        eff_rep = float(min(max_repeat, int(emotion_repeat)))
        return [eff_rep if row.get("emotion_tokens") else 1.0 for row in rows]

    if weights is not None:
        if len(weights) != n:
            raise ValueError(f"Explicit sample weights length ({len(weights)}) != rows length ({n}).")
        out: List[float] = []
        for idx, raw_w in enumerate(weights):
            w = float(raw_w)
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"Sample weight at index {idx} must be finite and > 0, got {raw_w!r}")
            out.append(min(cap, max(1.0, w)))
        return out

    if mode_key == "weighted":
        merged_tag_weights = dict(DEFAULT_PROSODY_TAG_WEIGHTS)
        if tag_weights:
            for k, v in tag_weights.items():
                key = str(k).strip().lower()
                if key not in UNCERTAINTY_TAGS:
                    merged_tag_weights[key] = float(v)
        out = []
        for idx, row in enumerate(rows):
            tags = extract_row_tags(row)
            has_uncertain = any(t in UNCERTAINTY_TAGS for t in tags)
            if "sample_weight" in row and row["sample_weight"] is not None:
                w = float(row["sample_weight"])
                if not math.isfinite(w) or w <= 0.0:
                    raise ValueError(f"Invalid row sample_weight at index {idx}: {row['sample_weight']!r}")
                out.append(1.0 if has_uncertain else min(cap, max(1.0, w)))
                continue
            if has_uncertain:
                out.append(1.0)
                continue
            eligible = [t for t in tags if t not in UNCERTAINTY_TAGS]
            if not eligible:
                out.append(1.0)
            else:
                best_w = max(merged_tag_weights.get(t, 1.0) for t in eligible)
                out.append(min(cap, max(1.0, best_w)))
        return out

    # mode_key == "balanced": bounded inverse-frequency category balancing
    row_tags = [extract_row_tags(row) for row in rows]
    tag_counts: collections.Counter[str] = collections.Counter()
    for tags in row_tags:
        if any(t in UNCERTAINTY_TAGS for t in tags):
            continue
        eligible = [t for t in tags if t not in UNCERTAINTY_TAGS]
        if eligible:
            tag_counts.update(eligible)
        else:
            tag_counts["normal"] += 1

    max_count = max(tag_counts.values()) if tag_counts else 1
    out = []
    for tags in row_tags:
        if any(t in UNCERTAINTY_TAGS for t in tags):
            out.append(1.0)
            continue
        eligible = [t for t in tags if t not in UNCERTAINTY_TAGS]
        if not eligible:
            out.append(1.0)
            continue
        rarest = min(tag_counts.get(t, max_count) for t in eligible)
        w = math.sqrt(float(max_count) / float(max(rarest, 1)))
        out.append(min(cap, max(1.0, w)))
    return out


def build_bounded_epoch_indices(
    rows: Sequence[Dict[str, Any]],
    *,
    seed: int,
    epoch: int,
    mode: str = "none",
    max_repeat: int = 3,
    emotion_repeat: int = 1,
    weights: Optional[Sequence[float]] = None,
    tag_weights: Optional[Dict[str, float]] = None,
    split: str = "train",
) -> Tuple[List[int], Dict[int, int], List[float]]:
    """Build deterministic per-epoch sample order and exact repeat counts for TRAIN only.

    Returns ``(order, repeat_counts_by_idx, bounded_weights)``.
    Every training row is guaranteed to appear between ``1`` and ``max_repeat`` times.
    """
    bounded_weights = compute_bounded_sample_weights(
        rows,
        mode=mode,
        max_repeat=max_repeat,
        emotion_repeat=emotion_repeat,
        weights=weights,
        tag_weights=tag_weights,
        split=split,
    )
    n = len(rows)
    if n == 0:
        return [], {}, []

    mode_key = str(mode or "none").strip().lower()
    rng = np.random.default_rng(int(seed) + int(epoch) * 1000003)
    repeat_counts: Dict[int, int] = {}
    for i, w in enumerate(bounded_weights):
        if mode_key in ("none", "emotion"):
            rep = min(max_repeat, max(1, int(round(w))))
        else:
            base = int(math.floor(w))
            frac = w - base
            extra = 1 if (frac > 0.0 and float(rng.random()) < frac) else 0
            rep = min(max_repeat, max(1, base + extra))
        repeat_counts[i] = rep

    # Preserve base order `[0..n-1]` plus extra repeat passes so mode="emotion" matches
    # the historical `training_order()` permutation bit-for-bit.
    indices = list(range(n))
    for copy_idx in range(1, max_repeat):
        for i in range(n):
            if repeat_counts[i] > copy_idx:
                indices.append(i)

    gen = torch.Generator().manual_seed(int(seed) + int(epoch))
    order = [indices[j] for j in torch.randperm(len(indices), generator=gen).tolist()]
    return order, repeat_counts, bounded_weights


class BoundedWeightedSampler(Sampler[int]):
    """Deterministic, resumable, strictly bounded train-only weighted/balanced sampler.

    Never alters validation or heldout splits (enforced via ``split='train'`` and row
    metadata validation). Guarantees every approved train sample appears between ``1``
    and ``max_repeat`` times per epoch, with an exact sample cursor for seamless resume.
    """

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        *,
        seed: int = 20261008,
        mode: str = "none",
        max_repeat: int = 3,
        emotion_repeat: int = 1,
        weights: Optional[Sequence[float]] = None,
        tag_weights: Optional[Dict[str, float]] = None,
        split: str = "train",
        epoch: int = 0,
        offset: int = 0,
    ):
        self.rows = list(rows)
        self.seed = int(seed)
        self.mode = str(mode or "none").strip().lower()
        self.max_repeat = int(max_repeat)
        self.emotion_repeat = int(emotion_repeat)
        self.split = str(split).strip().lower()
        self._explicit_weights = [float(w) for w in weights] if weights is not None else None
        self._tag_weights = dict(tag_weights) if tag_weights is not None else None

        # Validate split/weights immediately at construction time.
        self.bounded_weights = compute_bounded_sample_weights(
            self.rows,
            mode=self.mode,
            max_repeat=self.max_repeat,
            emotion_repeat=self.emotion_repeat,
            weights=self._explicit_weights,
            tag_weights=self._tag_weights,
            split=self.split,
        )
        self.weights_sha256 = hashlib.sha256(
            json.dumps([round(w, 6) for w in self.bounded_weights], separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        self.epoch = 0
        self.cursor = 0
        self._order: List[int] = []
        self._repeat_counts: Dict[int, int] = {}
        self.set_epoch(epoch, offset=offset)

    def epoch_order(self, epoch: int) -> List[int]:
        epoch_int = int(epoch)
        if epoch_int == self.epoch and self._order:
            return list(self._order)
        order, _reps, _w = build_bounded_epoch_indices(
            self.rows,
            seed=self.seed,
            epoch=epoch_int,
            mode=self.mode,
            max_repeat=self.max_repeat,
            emotion_repeat=self.emotion_repeat,
            weights=self.bounded_weights,
            tag_weights=self._tag_weights,
            split=self.split,
        )
        return order

    def set_epoch(self, epoch: int, offset: int = 0) -> List[int]:
        self.epoch = int(epoch)
        self._order, self._repeat_counts, _ = build_bounded_epoch_indices(
            self.rows,
            seed=self.seed,
            epoch=self.epoch,
            mode=self.mode,
            max_repeat=self.max_repeat,
            emotion_repeat=self.emotion_repeat,
            weights=self.bounded_weights,
            tag_weights=self._tag_weights,
            split=self.split,
        )
        self.set_cursor(offset)
        return list(self._order)

    def set_cursor(self, offset: int) -> None:
        off = int(offset)
        if off < 0 or off > len(self._order):
            raise ValueError(f"Sampler offset {off} out of bounds for epoch length {len(self._order)}")
        self.cursor = off

    @property
    def epoch_length(self) -> int:
        return len(self._order)

    @property
    def order_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self._order, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def repeat_counts(self) -> Dict[int, int]:
        return dict(self._repeat_counts)

    def summary(self) -> Dict[str, Any]:
        counts = list(self._repeat_counts.values())
        return {
            "mode": self.mode,
            "split": self.split,
            "num_rows": len(self.rows),
            "epoch": self.epoch,
            "epoch_length": len(self._order),
            "cursor": self.cursor,
            "max_repeat_cap": self.max_repeat,
            "min_repeat_actual": min(counts) if counts else 0,
            "max_repeat_actual": max(counts) if counts else 0,
            "mean_repeat": (sum(counts) / len(counts)) if counts else 0.0,
            "order_sha256": self.order_sha256,
            "weights_sha256": self.weights_sha256,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "split": self.split,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "max_repeat": self.max_repeat,
            "emotion_repeat": self.emotion_repeat,
            "num_rows": len(self.rows),
            "epoch_length": len(self._order),
            "order_sha256": self.order_sha256,
            "weights_sha256": self.weights_sha256,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("Invalid sampler state_dict")
        for key, current in (
            ("mode", self.mode),
            ("seed", self.seed),
            ("max_repeat", self.max_repeat),
            ("num_rows", len(self.rows)),
            ("weights_sha256", self.weights_sha256),
        ):
            if key in state and state[key] != current:
                raise ValueError(
                    f"Sampler state mismatch for '{key}': checkpoint={state[key]!r}, current={current!r}"
                )
        self.set_epoch(int(state.get("epoch", 0)), offset=int(state.get("cursor", 0)))
        expected_order_sha = state.get("order_sha256")
        if expected_order_sha and expected_order_sha != self.order_sha256:
            raise ValueError(
                f"Sampler epoch order hash mismatch on resume: checkpoint={expected_order_sha}, current={self.order_sha256}"
            )

    def __iter__(self) -> Iterator[int]:
        return iter(self._order[self.cursor:])

    def __len__(self) -> int:
        return max(0, len(self._order) - self.cursor)


def load_rows(path: str | Path) -> List[Dict[str, Any]]:
    """Read ``train.parquet`` / ``.jsonl`` into a list of row dicts."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(str(path)).to_pylist()
    if path.suffix == ".jsonl":
        import json
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    raise ValueError(f"Unsupported dataset file: {path} (use .parquet or .jsonl)")


class V3TurboLoraDataset(Dataset):
    """Builds one ``(T, n_vq+1)`` sequence per row.

    Args:
        rows: training rows (see module docstring).
        tokenizer: the v3 Turbo tokenizer (phoneme vocabulary).
        config: the model config (token ids, ``n_vq``, style ids).
        max_length: hard cap on sequence length; rows whose target audio cannot fit
            together with the prompt and the EOS row are dropped up front (a truncated
            sequence would lose its EOS and teach the model to never stop).
        style: speaking-style label of the data (``config.style_labels``); the SDK
            always synthesises with the default (natural) style, so keep the default
            unless you know why.
    """

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        tokenizer,
        config,
        max_length: int = 1024,
        style: Optional[str] = None,
    ):
        self.tok, self.cfg = tokenizer, config
        self.n_vq = int(config.n_vq)
        self.audio_pad = int(config.audio_pad_token_id)
        self.text_pad = int(config.pad_token_id)
        self.sgs = int(config.speech_generation_start_token_id)
        self.eos = int(config.speech_generation_end_token_id)
        self.max_length = int(max_length)
        labels = getattr(config, "style_labels", None) or {}
        self.style_id = int(labels.get(style, config.default_style_token_id)) if style else int(config.default_style_token_id)
        self.spk_dim = int(getattr(config, "speaker_embedding_dim", 192))

        # Validate + budget check. Text tokens are counted once here.
        self.rows: List[Dict[str, Any]] = []
        n_bad = n_long = 0
        for r in rows:
            codes, emb = r.get("codes"), r.get("speaker_embedding")
            if not r.get("phones") or not codes or emb is None or len(emb) != self.spk_dim:
                n_bad += 1
                continue
            n_text = len(self.tok.encode(r["phones"], add_special_tokens=False)) + 3   # style, TPS, TPE
            if n_text + len(codes) + 1 > self.max_length:
                n_long += 1
                continue
            self.rows.append(r)
        if n_bad or n_long:
            print(f"[dataset] kept {len(self.rows)} rows; dropped {n_bad} invalid, "
                  f"{n_long} too long for max_length={self.max_length}")
        if not self.rows:
            raise ValueError("No usable training rows.")

    def __len__(self) -> int:
        return len(self.rows)

    def _codes_tensor(self, codes) -> torch.LongTensor:
        t = torch.as_tensor(np.asarray(codes, dtype=np.int64))
        if t.ndim != 2 or t.shape[1] != self.n_vq:
            raise ValueError(f"codes must be (T, {self.n_vq}), got {tuple(t.shape)}")
        return t

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.rows[idx]
        target = self._codes_tensor(r["codes"])
        prompt = build_prompt_2d(r["phones"], None, self.tok, self.cfg, style_token_id=self.style_id)
        gen = torch.full((target.shape[0], self.n_vq + 1), self.audio_pad, dtype=torch.long)
        gen[:, 0] = self.sgs
        gen[:, 1:] = target
        eos = torch.full((1, self.n_vq + 1), self.audio_pad, dtype=torch.long)
        eos[0, 0] = self.eos
        seq = torch.cat([prompt, gen, eos], dim=0)
        if seq.shape[0] > self.max_length:            # cannot happen after the init budget check
            raise RuntimeError(f"row {idx}: sequence {seq.shape[0]} > max_length {self.max_length}")
        return {
            "input_ids": seq,
            "prompt_len": torch.tensor(int(prompt.shape[0])),
            "speaker_emb": torch.as_tensor(np.asarray(r["speaker_embedding"], dtype=np.float32)),
        }

    def collate(self, items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        return collate_batch(items, text_pad=self.text_pad, audio_pad=self.audio_pad)


def collate_batch(items: List[Dict[str, torch.Tensor]], *, text_pad: int, audio_pad: int) -> Dict[str, torch.Tensor]:
    """Right-pad the sequences of a batch to the longest one."""
    T = max(int(it["input_ids"].shape[0]) for it in items)
    B, W = len(items), int(items[0]["input_ids"].shape[1])
    ids = torch.full((B, T, W), audio_pad, dtype=torch.long)
    ids[:, :, 0] = text_pad
    mask = torch.zeros((B, T), dtype=torch.bool)
    for b, it in enumerate(items):
        n = int(it["input_ids"].shape[0])
        ids[b, :n] = it["input_ids"]
        mask[b, :n] = True
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "prompt_len": torch.stack([it["prompt_len"] for it in items]),
        "speaker_emb": torch.stack([it["speaker_emb"] for it in items]),
    }
