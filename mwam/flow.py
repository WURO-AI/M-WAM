"""Flow-matching conventions and the inference sampler.

``x_sigma = (1 - sigma) * x0 + sigma * noise`` with ``sigma = 1`` pure noise;
the network predicts the velocity ``noise - x0`` (PixelDiT convention).
"""

from __future__ import annotations

import torch


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * sigma / (1 + (shift - 1) * sigma)


def inference_sigmas(steps: int, shift: float, device=None) -> torch.Tensor:
    """``steps + 1`` decreasing noise levels from 1 to 0 (time-uniform, then shifted)."""
    base = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return shift_sigma(base, shift)


@torch.no_grad()
def euler_sample(velocity_fn, x: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Integrate ``dx/dsigma = v`` from ``sigmas[0]`` down to ``sigmas[-1]``."""
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        v = velocity_fn(x, s.expand(x.shape[0]))
        x = x + (s_next - s) * v
    return x
