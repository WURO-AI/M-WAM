"""Loading model weights from per-rank checkpoint shards (``ema_r*.pt`` / ``params_r*.pt``)."""

from __future__ import annotations

from pathlib import Path

import torch


def load_param_shards(model: torch.nn.Module, directory: Path, pattern: str) -> int:
    """Copy tensors from all ``pattern`` shard files (e.g. ``ema_r*.pt``) into the model's parameters."""
    params = dict(model.named_parameters())
    n = 0
    with torch.no_grad():
        for f in sorted(Path(directory).glob(pattern)):
            for name, t in torch.load(f, map_location="cpu").items():
                params[name].copy_(t)
                n += 1
    return n


def load_ema_weights(model: torch.nn.Module, directory: Path) -> int:
    return load_param_shards(model, directory, "ema_r*.pt")
