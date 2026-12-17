"""Input / output normalisation and the segmentation encoding shared by training and deployment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class Normalizer:
    """Affine per-channel normalisation ``(x - mean) / std`` for each modality."""

    def __init__(self, stats: dict):
        self.stats = {k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in stats.items()}

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        return cls(json.loads(Path(path).read_text()))

    def norm(self, key: str, x: np.ndarray, axis: int = -1) -> np.ndarray:
        s = self.stats[key]
        shape = [1] * x.ndim
        shape[axis] = -1
        return (x - s["mean"].reshape(shape)) / s["std"].reshape(shape)

    def denorm(self, key: str, x, axis: int = -1):
        s = self.stats[key]
        shape = [1] * x.ndim
        shape[axis] = -1
        mean, std = s["mean"].reshape(shape), s["std"].reshape(shape)
        if isinstance(x, torch.Tensor):
            mean, std = torch.as_tensor(mean, device=x.device), torch.as_tensor(std, device=x.device)
        return x * std + mean


def instance_colours(track: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random colour in [-1, 1]^3 per instance id (> 0), background 0: [H, W, 3]."""
    out = np.zeros(track.shape + (3,), dtype=np.float32)
    for i in np.unique(track):
        if i > 0:
            out[track == i] = rng.uniform(-1, 1, size=3)
    return out
