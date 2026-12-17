"""Building blocks shared by the PixelDiT backbone and the M-WAM branches.

Parameter names follow the public PixelDiT release so that its checkpoint can
be loaded without renaming (``weight`` for RMSNorm, ``w1/w2/w3`` for SwiGLU,
``fc1/fc2`` for the pixel MLP, ``mlp.0/mlp.2`` for the timestep embedder).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMSNorm computed in fp32, scale-only."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward; ``hidden`` is the nominal width (scaled by 2/3)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        inner = int(2 * hidden / 3)
        self.w1 = nn.Linear(dim, inner, bias=False)
        self.w3 = nn.Linear(dim, inner, bias=False)
        self.w2 = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GeluMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep features followed by a two-layer MLP.

    PixelDiT is trained with the timestep expressed as ``1000 * sigma`` and a
    sinusoid ``max_period`` of 10; both are kept so pretrained weights apply.
    """

    def __init__(self, dim: int, freq_dim: int = 256, max_period: float = 10.0):
        super().__init__()
        self.freq_dim = freq_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def sinusoid(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t.float()[..., None] * freqs
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        feats = self.sinusoid(t).to(self.mlp[0].weight.dtype)
        return self.mlp(feats)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


# ----------------------------------------------------------------------------
# Rotary position embeddings
# ----------------------------------------------------------------------------

def rope_2d(head_dim: int, height: int, width: int, theta: float = 10000.0, extent: float = 16.0) -> torch.Tensor:
    """2D RoPE table with positions normalised to ``[0, extent]`` on each axis.

    Returns complex frequencies of shape ``[height * width, head_dim // 2]``
    whose pairs alternate between the x and y axes, matching PixelDiT.
    """
    xs = torch.linspace(0, extent, width)
    ys = torch.linspace(0, extent, height)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    base = 1.0 / (theta ** (torch.arange(0, head_dim, 4)[: head_dim // 4].float() / head_dim))
    ang_x = torch.outer(xx.reshape(-1), base)
    ang_y = torch.outer(yy.reshape(-1), base)
    cis_x = torch.polar(torch.ones_like(ang_x), ang_x)
    cis_y = torch.polar(torch.ones_like(ang_y), ang_y)
    return torch.stack([cis_x, cis_y], dim=-1).reshape(height * width, -1)


def rope_1d(head_dim: int, length: int, theta: float = 10000.0) -> torch.Tensor:
    base = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(length).float(), base)
    return torch.polar(torch.ones_like(ang), ang)


def apply_rope(x: torch.Tensor, cis: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` of shape ``[B, N, H, D]`` by ``cis`` of shape ``[N, D/2]``."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    out = torch.view_as_real(xc * cis[None, :, None, :]).flatten(3)
    return out.type_as(x)


# ----------------------------------------------------------------------------
# Fixed sin-cos absolute embedding for pixel tokens (MAE convention)
# ----------------------------------------------------------------------------

def _sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def pixel_sincos_table(dim: int, height: int, width: int) -> torch.Tensor:
    """Per-pixel table ``[height * width, dim]``, first half from x, second from y."""
    gw, gh = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    emb = np.concatenate([_sincos_1d(dim // 2, gw), _sincos_1d(dim // 2, gh)], axis=1)
    return torch.from_numpy(emb).float()
