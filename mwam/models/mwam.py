"""M-WAM: motion-centric world-action model.

Token groups (paper Sec. 3.3):

* ``T`` – language tokens (Gemma-2 features through the PixelDiT text stream).
* ``C`` – condition tokens from the current observation (RGB, normalised XYZ,
  segmentation encoding), patch-level only.
* ``D`` – noisy 3D motion-map tokens (3K channels), patch level followed by
  PixelDiT's pixel-level blocks and a 3K-channel output head.
* ``A`` – J action tokens, one per control dimension, each embedding the
  full H-step noisy trajectory of that dimension (Eq. 8), plus one clean
  proprioception token.

Attention (Eqs. 7 and 9): ``T`` and ``C`` attend only to ``[T; C]``; ``D``
attends to ``[T; C; D]``; ``A`` attends to ``[T; C; A]`` where the ``[T; C]``
keys/values are those of the backbone layer with the same index (Mixture of
Transformers, 14 layers aligned with the 14 patch blocks). ``T`` and ``C``
are always modulated with the clean noise level ``sigma = 0``, so their
features never depend on the dynamics branch and can be computed once per
observation at deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .layers import RMSNorm, SwiGLU, TimestepEmbedder, modulate, rope_1d, rope_2d
from .pixeldit import (
    FinalLayer,
    PatchBlock,
    PixelBlock,
    PixelDiTConfig,
    PixelEmbedder,
    TextEmbedder,
    patchify,
    sdpa,
    unpatchify_pixels,
)


@dataclass
class MWAMConfig:
    backbone: PixelDiTConfig = field(default_factory=PixelDiTConfig)
    image_size: tuple[int, int] = (448, 224)  # (H, W) of the view mosaic
    cond_channels: int = 9  # RGB 3 + XYZ 3 + segmentation encoding 3
    num_offsets: int = 4  # K future offsets -> 3K motion channels
    action_dim: int = 7  # J
    action_horizon: int = 32  # H
    proprio_dim: int = 8
    timestep_scale: float = 1000.0  # network input = scale * sigma (PixelDiT convention)
    grad_checkpointing: bool = True

    @property
    def motion_channels(self) -> int:
        return 3 * self.num_offsets


class ActionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.Linear(dim, 6 * dim))

    def forward(self, a, c, k_ctx, v_ctx):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, -1)
        h = modulate(self.norm1(a), shift_msa, scale_msa)
        B, N, _ = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        out = sdpa(q, torch.cat([k_ctx, k], 1), torch.cat([v_ctx, v], 1))
        a = a + gate_msa * self.proj(out)
        return a + gate_mlp * self.mlp(modulate(self.norm2(a), shift_mlp, scale_mlp))


class AlignedLayer(nn.Module):
    """Backbone patch block ``i`` (text, condition, dynamics) and action block ``i``."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.patch = PatchBlock(dim, num_heads, mlp_ratio)
        self.action = ActionBlock(dim, num_heads, mlp_ratio)

    def context_kv(self, yh, ch, mod_ctx_c, rope_img, rope_txt):
        blk = self.patch
        mt, mc = blk.mod_txt(mod_ctx_c), blk.mod_img(mod_ctx_c)
        qt, kt, vt = blk.attn.qkv_txt(modulate(blk.norm_y1(yh), mt[0], mt[1]), rope_txt)
        qc, kc, vc = blk.attn.qkv_img(modulate(blk.norm_x1(ch), mc[0], mc[1]), rope_img)
        return (qt, qc), torch.cat([kt, kc], 1), torch.cat([vt, vc], 1), (mt, mc)

    def update_context(self, yh, ch, q, k_ctx, v_ctx, mods):
        blk = self.patch
        Ly = yh.shape[1]
        out = sdpa(torch.cat(q, 1), k_ctx, v_ctx)
        new_y = blk._post(yh, blk.attn.proj_y(out[:, :Ly]), mods[0], blk.norm_y2, blk.mlp_y)
        new_c = blk._post(ch, blk.attn.proj_x(out[:, Ly:]), mods[1], blk.norm_x2, blk.mlp_x)
        return new_y, new_c

    def forward(self, yh, ch, dh, ah, mod_ctx_c, mod_d_c, mod_a_c, rope_img, rope_txt, last: bool):
        blk = self.patch
        q, k_ctx, v_ctx, mods = self.context_kv(yh, ch, mod_ctx_c, rope_img, rope_txt)
        if not last:  # the final context update feeds nothing downstream
            yh, ch = self.update_context(yh, ch, q, k_ctx, v_ctx, mods)
        if dh is not None:
            md = blk.mod_img(mod_d_c)
            qd, kd, vd = blk.attn.qkv_img(modulate(blk.norm_x1(dh), md[0], md[1]), rope_img)
            out_d = sdpa(qd, torch.cat([k_ctx, kd], 1), torch.cat([v_ctx, vd], 1))
            dh = blk._post(dh, blk.attn.proj_x(out_d), md, blk.norm_x2, blk.mlp_x)
        if ah is not None:
            ah = self.action(ah, mod_a_c, k_ctx, v_ctx)
        return yh, ch, dh, ah


class ActionFinal(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.adaLN_modulation = nn.Sequential(nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, out)

    def forward(self, a, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, -1)
        return self.linear(modulate(self.norm(a), shift, scale))


class MWAM(nn.Module):
    def __init__(self, cfg: MWAMConfig = MWAMConfig()):
        super().__init__()
        self.cfg = cfg
        bb = cfg.backbone
        D = bb.hidden_size
        p = bb.patch_size
        H, W = cfg.image_size
        assert H % p == 0 and W % p == 0
        self.grid = (H // p, W // p)

        # --- shared backbone (PixelDiT names) -----------------------------
        self.t_embedder = TimestepEmbedder(D)
        self.y_embedder = TextEmbedder(bb.txt_embed_dim, D)
        self.y_pos_embedding = nn.Parameter(torch.zeros(1, bb.txt_max_length, D))
        self.layers = nn.ModuleList(AlignedLayer(D, bb.num_heads, bb.mlp_ratio) for _ in range(bb.patch_depth))
        self.pixel_blocks = nn.ModuleList(
            PixelBlock(bb.pixel_hidden_size, D, p, bb.pixel_attn_hidden_size, bb.pixel_num_heads)
            for _ in range(bb.pixel_depth)
        )
        # --- adapted inputs / outputs ----------------------------------------
        self.c_embedder = nn.Linear(cfg.cond_channels * p * p, D)
        self.d_embedder = nn.Linear(cfg.motion_channels * p * p, D)
        self.pixel_embedder = PixelEmbedder(cfg.motion_channels, bb.pixel_hidden_size)
        self.final_layer = FinalLayer(bb.pixel_hidden_size, cfg.motion_channels)

        # --- action branch -------------------------------------------------
        self.action_t_embedder = TimestepEmbedder(D)
        self.action_in = nn.Linear(cfg.action_horizon, D)
        self.action_dim_embed = nn.Parameter(torch.zeros(1, cfg.action_dim, D))
        self.state_in = nn.Sequential(nn.Linear(cfg.proprio_dim, D), nn.SiLU(), nn.Linear(D, D))
        self.state_type_embed = nn.Parameter(torch.zeros(1, 1, D))
        self.action_final = ActionFinal(D, cfg.action_horizon)

        head = D // bb.num_heads
        self.register_buffer("rope_img", torch.view_as_real(rope_2d(head, *self.grid, bb.rope_theta)), persistent=False)
        self.register_buffer("rope_txt", torch.view_as_real(rope_1d(head, bb.txt_max_length, bb.rope_theta)), persistent=False)
        pix_head = bb.pixel_attn_hidden_size // bb.pixel_num_heads
        self.register_buffer("rope_pix", torch.view_as_real(rope_2d(pix_head, *self.grid, bb.rope_theta)), persistent=False)
        self.reset_parameters()
        # The text-stream update of the last block is never consumed; freezing it
        # keeps every trainable parameter in the graph (required by DDP).
        last = self.layers[-1].patch
        for m in (last.attn.proj_y, last.attn.q_norm_y, last.norm_y2, last.mlp_y):
            m.requires_grad_(False)

    # ------------------------------------------------------------------
    # initialisation
    # ------------------------------------------------------------------
    def reset_parameters(self):
        def _xavier(lin: nn.Linear):
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                _xavier(m)
        for t in (self.t_embedder, self.action_t_embedder):
            nn.init.normal_(t.mlp[0].weight, std=0.02)
            nn.init.normal_(t.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_pos_embedding, std=0.02)
        nn.init.normal_(self.action_dim_embed, std=0.02)
        nn.init.normal_(self.state_type_embed, std=0.02)
        # zero-initialised outputs and residual gates of the new branch
        for lin in (self.final_layer.linear, self.action_final.linear, self.action_final.adaLN_modulation[0]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        for layer in self.layers:
            nn.init.zeros_(layer.action.adaLN_modulation[0].weight)
            nn.init.zeros_(layer.action.adaLN_modulation[0].bias)

    @torch.no_grad()
    def load_pixeldit(self, sd: dict[str, torch.Tensor], action_init: str = "backbone") -> dict:
        """Load a PixelDiT-T2I state dict.

        Backbone tensors are copied by name. ``s_embedder`` initialises the RGB
        columns of ``c_embedder`` (the remaining columns start at zero). The
        final norm is reused; the motion head and pixel embedder are new.
        With ``action_init == "backbone"`` each action block copies the image
        stream of the patch block with the same index, and the action timestep
        embedder copies the backbone's.
        """
        own = self.state_dict()
        loaded = []
        sd = {(f"layers.{k.split('.')[1]}.patch." + ".".join(k.split(".")[2:])) if k.startswith("patch_blocks.") else k: v
              for k, v in sd.items()}
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape and not k.startswith(("pixel_embedder.", "final_layer.linear")):
                own[k].copy_(v)
                loaded.append(k)
        p2 = self.cfg.backbone.patch_size ** 2
        w = sd["s_embedder.proj.weight"]  # [D, 3*p2], channel-major columns
        self.c_embedder.weight.zero_()
        self.c_embedder.weight[:, : 3 * p2].copy_(w)
        self.c_embedder.bias.copy_(sd["s_embedder.proj.bias"])
        loaded.append("s_embedder.proj -> c_embedder[rgb]")

        if action_init == "backbone":
            self.action_t_embedder.load_state_dict(self.t_embedder.state_dict())
            loaded += [f"action_t_embedder.{k}" for k in self.action_t_embedder.state_dict()]
            for i, layer in enumerate(self.layers):
                blk = layer.action
                pre = f"layers.{i}.patch."
                mapping = {
                    "norm1.weight": "norm_x1.weight",
                    "norm2.weight": "norm_x2.weight",
                    "qkv.weight": "attn.qkv_x.weight",
                    "q_norm.weight": "attn.q_norm_x.weight",
                    "k_norm.weight": "attn.k_norm_x.weight",
                    "proj.weight": "attn.proj_x.weight",
                    "proj.bias": "attn.proj_x.bias",
                    "mlp.w1.weight": "mlp_x.w1.weight",
                    "mlp.w2.weight": "mlp_x.w2.weight",
                    "mlp.w3.weight": "mlp_x.w3.weight",
                    "adaLN_modulation.0.weight": "adaLN_modulation_img.0.weight",
                    "adaLN_modulation.0.bias": "adaLN_modulation_img.0.bias",
                }
                blk.load_state_dict({k: sd[pre + v] for k, v in mapping.items()})
                loaded += [f"layers.{i}.action.{k}" for k in mapping]
        elif action_init != "random":
            raise ValueError(action_init)
        missing = sorted(set(own) - set(k for k in loaded if k in own))
        return {"loaded": loaded, "not_from_checkpoint": missing}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _tvec(self, embedder: TimestepEmbedder, sigma: torch.Tensor, B: int) -> torch.Tensor:
        sigma = sigma.expand(B) if sigma.numel() == 1 else sigma
        return embedder(sigma * self.cfg.timestep_scale).view(B, 1, -1)

    def _ropes(self):
        return (
            torch.view_as_complex(self.rope_img),
            torch.view_as_complex(self.rope_txt),
            torch.view_as_complex(self.rope_pix),
        )

    def embed_action_tokens(self, noisy_actions: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """``noisy_actions``: [B, H, J]; ``proprio``: [B, P] -> [B, J+1, D]."""
        a = self.action_in(noisy_actions.transpose(1, 2)) + self.action_dim_embed
        s = self.state_in(proprio).unsqueeze(1) + self.state_type_embed
        return torch.cat([a, s], dim=1)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        cond_img: torch.Tensor,  # [B, Cc, H, W]
        text: torch.Tensor,  # [B, Ly, 2304]
        noisy_motion: torch.Tensor | None,  # [B, 3K, H, W]
        sigma_d: torch.Tensor | None,  # [B]
        noisy_actions: torch.Tensor | None,  # [B, H, J]
        proprio: torch.Tensor | None,  # [B, P]
        sigma_a: torch.Tensor | None,  # [B]
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        p = cfg.backbone.patch_size
        B = cond_img.shape[0]
        zero = torch.zeros(1, device=cond_img.device)
        mod_ctx_c = F.silu(self._tvec(self.t_embedder, zero, B))

        Ly = min(text.shape[1], cfg.backbone.txt_max_length)
        yh = self.y_embedder(text[:, :Ly]) + self.y_pos_embedding[:, :Ly].to(text.dtype)
        ch = self.c_embedder(patchify(cond_img, p))

        dh = mod_d_c = t_d = None
        if noisy_motion is not None:
            t_d = self._tvec(self.t_embedder, sigma_d, B)
            mod_d_c = F.silu(t_d)
            dh = self.d_embedder(patchify(noisy_motion, p))
        ah = mod_a_c = None
        if noisy_actions is not None:
            mod_a_c = F.silu(self._tvec(self.action_t_embedder, sigma_a, B))
            ah = self.embed_action_tokens(noisy_actions, proprio)

        rope_img, rope_txt, _ = self._ropes()
        rope_txt = rope_txt[:Ly]
        ckpt = cfg.grad_checkpointing and self.training and torch.is_grad_enabled()
        n = len(self.layers)
        for i, layer in enumerate(self.layers):
            args = (yh, ch, dh, ah, mod_ctx_c, mod_d_c, mod_a_c, rope_img, rope_txt, i == n - 1)
            yh, ch, dh, ah = checkpoint(layer, *args, use_reentrant=False) if ckpt else layer(*args)

        out: dict[str, torch.Tensor] = {}
        if dh is not None:
            out["motion_velocity"] = self._pixel_head(noisy_motion, dh, t_d)
        if ah is not None:
            J = cfg.action_dim
            v = self.action_final(ah[:, :J], mod_a_c)  # [B, J, H]
            out["action_velocity"] = v.transpose(1, 2)
        return out

    def _pixel_head(self, noisy_motion, dh, t_d):
        p = self.cfg.backbone.patch_size
        _, _, rope_pix = self._ropes()
        H, W = noisy_motion.shape[-2:]
        s_cond = F.silu(t_d + dh)
        px = self.pixel_embedder(noisy_motion, p)
        for blk in self.pixel_blocks:
            if self.cfg.grad_checkpointing and self.training and torch.is_grad_enabled():
                px = checkpoint(blk, px, s_cond, rope_pix, use_reentrant=False)
            else:
                px = blk(px, s_cond, rope_pix)
        return unpatchify_pixels(self.final_layer(px), H, W, p)

    # ------------------------------------------------------------------
    # deployment: condition K/V once, then action denoising only
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_context(self, cond_img: torch.Tensor, text: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer ``[T; C]`` keys/values; independent of any noisy input."""
        cfg = self.cfg
        p = cfg.backbone.patch_size
        B = cond_img.shape[0]
        rope_img, rope_txt, _ = self._ropes()
        zero = torch.zeros(1, device=cond_img.device)
        c = F.silu(self._tvec(self.t_embedder, zero, B))
        Ly = min(text.shape[1], cfg.backbone.txt_max_length)
        yh = self.y_embedder(text[:, :Ly]) + self.y_pos_embedding[:, :Ly].to(text.dtype)
        ch = self.c_embedder(patchify(cond_img, p))
        kv = []
        rope_txt = rope_txt[:Ly]
        for layer in self.layers:
            q, k_ctx, v_ctx, mods = layer.context_kv(yh, ch, c, rope_img, rope_txt)
            kv.append((k_ctx, v_ctx))
            yh, ch = layer.update_context(yh, ch, q, k_ctx, v_ctx, mods)
        return kv

    @torch.no_grad()
    def action_velocity(self, kv, noisy_actions, proprio, sigma_a) -> torch.Tensor:
        B = noisy_actions.shape[0]
        c = F.silu(self._tvec(self.action_t_embedder, sigma_a, B))
        ah = self.embed_action_tokens(noisy_actions, proprio)
        for layer, (k_ctx, v_ctx) in zip(self.layers, kv):
            ah = layer.action(ah, c, k_ctx, v_ctx)
        return self.action_final(ah[:, : self.cfg.action_dim], c).transpose(1, 2)

    @torch.no_grad()
    def sample_motion(self, cond_img, text, sigmas: torch.Tensor, generator=None) -> torch.Tensor:
        """Generate normalised motion maps by Euler integration (diagnostics only)."""
        B = cond_img.shape[0]
        H, W = self.cfg.image_size
        x = torch.randn(B, self.cfg.motion_channels, H, W, device=cond_img.device, generator=generator)
        for s, s2 in zip(sigmas[:-1], sigmas[1:]):
            v = self(cond_img, text, x, s.expand(B), None, None, None)["motion_velocity"].float()
            x = x + (s2 - s) * v
        return x
