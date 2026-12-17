"""PixelDiT text-to-image backbone, re-implemented.

The module names mirror the public ``PixDiT_T2I`` checkpoint
(``nvidia/PixelDiT-1300M-1024px``), so the weights load with
``load_state_dict`` and no renaming.

Architecture of the 1.3B model: 14 patch-level MM-DiT blocks of width 1536
(24 heads, head dim 64) with a separate text stream, followed by 2 pixel-level
blocks (pixel width 16, attention over per-patch compacted tokens of width
1152 with 16 heads). Timesteps enter as ``1000 * sigma``; the network
predicts the flow velocity ``noise - x0`` of ``x_sigma = (1 - sigma) x0 + sigma noise``.

``PatchBlock`` exposes the pieces M-WAM needs to run several token groups
(text, condition, dynamics) through the same weights with different
modulation and an asymmetric attention pattern.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    GeluMLP,
    RMSNorm,
    SwiGLU,
    TimestepEmbedder,
    apply_rope,
    modulate,
    pixel_sincos_table,
    rope_1d,
    rope_2d,
)


@dataclass
class PixelDiTConfig:
    in_channels: int = 3
    patch_size: int = 16
    hidden_size: int = 1536
    num_heads: int = 24
    patch_depth: int = 14
    pixel_hidden_size: int = 16
    pixel_attn_hidden_size: int = 1152
    pixel_num_heads: int = 16
    pixel_depth: int = 2
    txt_embed_dim: int = 2304
    txt_max_length: int = 300
    mlp_ratio: float = 4.0
    rope_theta: float = 10000.0


# ----------------------------------------------------------------------------
# Patch level
# ----------------------------------------------------------------------------

class JointAttention(nn.Module):
    """Projections of the MM-DiT attention; image (x) and text (y) streams."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv_x = nn.Linear(dim, 3 * dim, bias=False)
        self.qkv_y = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm_x = RMSNorm(self.head_dim)
        self.k_norm_x = RMSNorm(self.head_dim)
        self.q_norm_y = RMSNorm(self.head_dim)
        self.k_norm_y = RMSNorm(self.head_dim)
        self.proj_x = nn.Linear(dim, dim)
        self.proj_y = nn.Linear(dim, dim)

    def _qkv(self, h: torch.Tensor, stream: str, rope: torch.Tensor | None):
        B, N, _ = h.shape
        qkv = getattr(self, f"qkv_{stream}")(h).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = getattr(self, f"q_norm_{stream}")(q)
        k = getattr(self, f"k_norm_{stream}")(k)
        if rope is not None:
            q = apply_rope(q, rope)
            k = apply_rope(k, rope)
        return q, k, v  # [B, N, H, D]

    def qkv_img(self, h, rope):
        return self._qkv(h, "x", rope)

    def qkv_txt(self, h, rope):
        return self._qkv(h, "y", rope)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention on ``[B, N, H, D]`` tensors, returning ``[B, N, H*D]``."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).flatten(2)


class PatchBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_x1 = RMSNorm(dim)
        self.norm_y1 = RMSNorm(dim)
        self.attn = JointAttention(dim, num_heads)
        self.norm_x2 = RMSNorm(dim)
        self.norm_y2 = RMSNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp_x = SwiGLU(dim, hidden)
        self.mlp_y = SwiGLU(dim, hidden)
        self.adaLN_modulation_img = nn.Sequential(nn.Linear(dim, 6 * dim))
        self.adaLN_modulation_txt = nn.Sequential(nn.Linear(dim, 6 * dim))

    # Modulation vectors are computed from ``silu(t_emb)`` of shape [B, 1, dim].
    def mod_img(self, c: torch.Tensor):
        return self.adaLN_modulation_img(c).chunk(6, dim=-1)

    def mod_txt(self, c: torch.Tensor):
        return self.adaLN_modulation_txt(c).chunk(6, dim=-1)

    @staticmethod
    def _post(h, attn_out, mod, norm2, mlp):
        _, _, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod
        h = h + gate_msa * attn_out
        return h + gate_mlp * mlp(modulate(norm2(h), shift_mlp, scale_mlp))

    def forward(self, x, y, c, rope_img, rope_txt):
        """Plain text-to-image block: every image token reads every token."""
        mx, my = self.mod_img(c), self.mod_txt(c)
        qx, kx, vx = self.attn.qkv_img(modulate(self.norm_x1(x), mx[0], mx[1]), rope_img)
        qy, ky, vy = self.attn.qkv_txt(modulate(self.norm_y1(y), my[0], my[1]), rope_txt)
        q = torch.cat([qy, qx], 1)
        k = torch.cat([ky, kx], 1)
        v = torch.cat([vy, vx], 1)
        out = sdpa(q, k, v)
        Ny = y.shape[1]
        out_y, out_x = self.attn.proj_y(out[:, :Ny]), self.attn.proj_x(out[:, Ny:])
        x = self._post(x, out_x, mx, self.norm_x2, self.mlp_x)
        y = self._post(y, out_y, my, self.norm_y2, self.mlp_y)
        return x, y


# ----------------------------------------------------------------------------
# Pixel level
# ----------------------------------------------------------------------------

class PixelAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim).unbind(2)
        q = apply_rope(self.q_norm(q), rope)
        k = apply_rope(self.k_norm(k), rope)
        return self.proj(sdpa(q, k, v))


class PixelBlock(nn.Module):
    """Pixel-level block: per-pixel adaLN from the patch token, attention over
    patch-compacted pixel features."""

    def __init__(self, pixel_dim: int, patch_dim: int, patch_size: int, attn_dim: int, num_heads: int):
        super().__init__()
        self.pixel_dim = pixel_dim
        self.attn_dim = attn_dim
        p2 = patch_size * patch_size
        self.p2 = p2
        self.compress_to_attn = nn.Linear(p2 * pixel_dim, attn_dim)
        self.expand_from_attn = nn.Linear(attn_dim, p2 * pixel_dim)
        self.norm1 = RMSNorm(pixel_dim)
        self.attn = PixelAttention(attn_dim, num_heads)
        self.norm2 = RMSNorm(pixel_dim)
        self.mlp = GeluMLP(pixel_dim, 4 * pixel_dim)
        self.adaLN_modulation = nn.Sequential(nn.Linear(patch_dim, 6 * pixel_dim * p2))

    def forward(self, x: torch.Tensor, s_cond: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """``x``: [B, L, P2, Cp] pixel tokens grouped by patch; ``s_cond``: [B, L, D]."""
        B, L, P2, C = x.shape
        mod = self.adaLN_modulation(s_cond).view(B, L, P2, 6 * C).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        h = self.compress_to_attn(h.reshape(B, L, P2 * C))
        h = self.expand_from_attn(self.attn(h, rope)).view(B, L, P2, C)
        x = x + gate_msa * h
        return x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


class PixelEmbedder(nn.Module):
    """Per-pixel linear embedding plus fixed sin-cos position, grouped by patch."""

    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(in_channels, dim)
        self._pos: dict[tuple[int, int], torch.Tensor] = {}

    def forward(self, img: torch.Tensor, patch_size: int) -> torch.Tensor:
        B, _, H, W = img.shape
        key = (H, W)
        if key not in self._pos:
            self._pos[key] = pixel_sincos_table(self.dim, H, W).view(H, W, self.dim)
        x = self.proj(img.permute(0, 2, 3, 1)) + self._pos[key].to(img.device, img.dtype)
        p = patch_size
        x = x.view(B, H // p, p, W // p, p, self.dim).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(B, (H // p) * (W // p), p * p, self.dim)


class FinalLayer(nn.Module):
    def __init__(self, dim: int, out_channels: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.linear = nn.Linear(dim, out_channels)

    def forward(self, x):
        return self.linear(self.norm(x))


class TextEmbedder(nn.Module):
    def __init__(self, in_dim: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.norm = RMSNorm(dim)

    def forward(self, y):
        return self.norm(self.proj(y))


def patchify(img: torch.Tensor, p: int) -> torch.Tensor:
    """[B, C, H, W] -> [B, L, C*p*p], flattened channel-major as ``F.unfold``."""
    return F.unfold(img, kernel_size=p, stride=p).transpose(1, 2)


def unpatchify_pixels(x: torch.Tensor, H: int, W: int, p: int) -> torch.Tensor:
    """[B, L, p*p, C] pixel tokens -> [B, C, H, W]."""
    B, L, P2, C = x.shape
    x = x.view(B, H // p, W // p, p, p, C).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(B, C, H, W)


# ----------------------------------------------------------------------------
# Full text-to-image model (used to verify the checkpoint port)
# ----------------------------------------------------------------------------

class PixelDiTT2I(nn.Module):
    def __init__(self, cfg: PixelDiTConfig = PixelDiTConfig()):
        super().__init__()
        self.cfg = cfg
        D = cfg.hidden_size
        p = cfg.patch_size
        self.pixel_embedder = PixelEmbedder(cfg.in_channels, cfg.pixel_hidden_size)
        self.s_embedder = nn.Module()
        self.s_embedder.proj = nn.Linear(cfg.in_channels * p * p, D)
        self.t_embedder = TimestepEmbedder(D)
        self.y_embedder = TextEmbedder(cfg.txt_embed_dim, D)
        self.y_pos_embedding = nn.Parameter(torch.randn(1, cfg.txt_max_length, D))
        self.patch_blocks = nn.ModuleList(PatchBlock(D, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.patch_depth))
        self.pixel_blocks = nn.ModuleList(
            PixelBlock(cfg.pixel_hidden_size, D, p, cfg.pixel_attn_hidden_size, cfg.pixel_num_heads)
            for _ in range(cfg.pixel_depth)
        )
        self.final_layer = FinalLayer(cfg.pixel_hidden_size, cfg.in_channels)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, _, H, W = x.shape
        p = cfg.patch_size
        Hs, Ws = H // p, W // p
        head = cfg.hidden_size // cfg.num_heads
        rope_img = rope_2d(head, Hs, Ws, cfg.rope_theta).to(x.device)
        Ly = min(y.shape[1], cfg.txt_max_length)
        rope_txt = rope_1d(head, Ly, cfg.rope_theta).to(x.device)

        t_emb = self.t_embedder(timestep).view(B, 1, -1)
        c = F.silu(t_emb)
        yh = self.y_embedder(y[:, :Ly]) + self.y_pos_embedding[:, :Ly].to(t_emb.dtype)
        s = self.s_embedder.proj(patchify(x, p))
        for blk in self.patch_blocks:
            s, yh = blk(s, yh, c, rope_img, rope_txt)
        s_cond = F.silu(t_emb + s)

        rope_pix = rope_2d(cfg.pixel_attn_hidden_size // cfg.pixel_num_heads, Hs, Ws, cfg.rope_theta).to(x.device)
        px = self.pixel_embedder(x, p)
        for blk in self.pixel_blocks:
            px = blk(px, s_cond, rope_pix)
        return unpatchify_pixels(self.final_layer(px), H, W, p)


def load_pixeldit_state_dict(path: str) -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    out = {k.removeprefix("module.").removeprefix("core."): v for k, v in obj.items()}
    # the REPA projector is a training-only head of the T2I run
    return {k: v for k, v in out.items() if not k.startswith("_repa_projector.")}
