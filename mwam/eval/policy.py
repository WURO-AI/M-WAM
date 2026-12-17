"""Deployment-time M-WAM policy.

Builds the same inputs as training from the live simulator (identical
renderer), encodes the ``[T; C]`` context once per decision, and integrates
the action flow with Euler steps. No motion is generated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data.geometry import backproject, invert, transform
from ..data.libero_views import CAMERAS, REFERENCE
from ..data.normalize import Normalizer, instance_colours
from ..flow import inference_sigmas
from ..models.mwam import MWAM, MWAMConfig
from ..models.pixeldit import PixelDiTConfig
from ..checkpoint import load_param_shards


@dataclass
class PolicyConfig:
    steps: int = 5
    shift: float = 5.0
    seg_views: tuple[str, ...] = ("agentview",)


def load_model(ckpt_dir: str, device: str = "cuda", weights: str = "ema", dtype: torch.dtype = torch.float32) -> tuple[MWAM, dict]:
    """Load ``<run>/ema/<tag>`` or ``<run>/last``. ``weights="ema"`` uses the EMA shards,
    ``"raw"`` the raw parameter shards (only present in ``last``)."""
    d = Path(ckpt_dir)
    meta = json.loads((d / "meta.json").read_text())
    mc = dict(meta["model_config"])
    mc["backbone"] = PixelDiTConfig(**mc["backbone"])
    mc["image_size"] = tuple(mc["image_size"])
    mc["grad_checkpointing"] = False
    model = MWAM(MWAMConfig(**mc))
    frozen = torch.load(d / "frozen.pt", map_location="cpu")
    n = load_param_shards(model, d, "ema_r*.pt" if weights == "ema" else "params_r*.pt")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in frozen.items():
            params[k].copy_(v)
    if n + len(frozen) != len(params):
        raise RuntimeError(f"checkpoint covers {n + len(frozen)} of {len(params)} parameters")
    model = model.to(device)
    with torch.no_grad():  # parameters only; RoPE tables stay fp32
        for p in model.parameters():
            p.data = p.data.to(dtype)
    return model.eval(), meta["config"]


class MWAMPolicy:
    def __init__(self, model: MWAM, normalizer: Normalizer, cfg: PolicyConfig, device: str = "cuda", seed: int = 0):
        self.model = model
        self.norm = normalizer
        self.cfg = cfg
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def build_condition(self, render: dict, track_id: np.ndarray | None) -> torch.Tensor:
        """``render``: output of :class:`SceneRenderer.render` for ``CAMERAS``."""
        T_ref_inv = invert(render["T_cam"][CAMERAS.index(REFERENCE)])
        rows = []
        for i, cam in enumerate(CAMERAS):
            rgb = render["rgb"][i].astype(np.float32) / 127.5 - 1.0
            xyz = transform(T_ref_inv, transform(render["T_cam"][i], backproject(render["depth"][i], render["K"][i])))
            xyz = self.norm.norm("xyz", xyz.astype(np.float32))
            if cam in self.cfg.seg_views and track_id is not None:
                seg = instance_colours(track_id, self.rng)
            else:
                seg = np.zeros_like(rgb)
            rows.append(np.concatenate([rgb, xyz, seg], axis=-1))
        cond = np.concatenate(rows, axis=0)
        dtype = next(self.model.parameters()).dtype
        return torch.from_numpy(cond).permute(2, 0, 1)[None].to(self.device, dtype)

    @torch.no_grad()
    def act(self, cond: torch.Tensor, text: torch.Tensor, proprio: np.ndarray) -> np.ndarray:
        """Returns a de-normalised action chunk [H, J]."""
        m = self.model
        dtype = next(m.parameters()).dtype
        q = torch.from_numpy(self.norm.norm("proprio", proprio.astype(np.float32)))[None].to(self.device, dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kv = m.encode_context(cond, text[None].to(self.device, dtype))
        x = torch.randn(1, m.cfg.action_horizon, m.cfg.action_dim, device=self.device, generator=self.gen)
        sig = inference_sigmas(self.cfg.steps, self.cfg.shift, self.device)
        for s, s2 in zip(sig[:-1], sig[1:]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = m.action_velocity(kv, x.to(dtype), q, s.expand(1)).float()
            x = x + (s2 - s) * v
        return self.norm.denorm("action", x[0].cpu().numpy())
