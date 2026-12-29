from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class ViTSelfAttention(nn.Module):
    """Unfused Q/K/V/O multi-head self-attention for per-projection CIM mapping."""

    def __init__(self, d_model: int = 384, num_heads: int = 6, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        # For head_dim=64: scale = 0.125 = 2^-3 (exact bit-shift >> 3 in Verilog)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.proj_drop(self.o_proj(out))


class ViTMLP(nn.Module):
    """Standard ViT feed-forward network with explicit fc1/fc2 Linear layers."""

    def __init__(self, d_model: int = 384, ffn_dim: int = 1536, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class ViTBlock(nn.Module):
    """Pre-LN ViT encoder block matching timm vit_small_patch16_224 numerically."""

    def __init__(
        self,
        d_model: int = 384,
        num_heads: int = 6,
        ffn_dim: int = 1536,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.attn = ViTSelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = ViTMLP(d_model=d_model, ffn_dim=ffn_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ViTSmallEncoder(nn.Module):
    """100% Linear-homogeneous ViT-Small encoder compatible with timm pretrained weights.

    Key hardware-friendly design choices:
    - Patch embedding Conv2d(3, 384, k=16, s=16) is reparameterized losslessly to
      `nn.Linear(768, 384)` so all 73 static encoder projections share the same VMM path.
    - Fused `attn.qkv` is split into separate `q_proj`, `k_proj`, `v_proj` layers to
      enable fine-grained module sensitivity analysis and mixed-precision mapping.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        d_model: int = 384,
        num_layers: int = 12,
        num_heads: int = 6,
        ffn_dim: int = 1536,
        dropout: float = 0.0,
        pretrained: bool = False,
        timm_name: str = "vit_small_patch16_224",
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")

        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.in_chans = int(in_chans)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_dim = in_chans * patch_size * patch_size

        self.patch_embed = nn.Linear(self.patch_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                ViTBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model, eps=1e-6)

        if pretrained:
            self.load_pretrained_from_timm(timm_name)

        if freeze_backbone:
            self.set_trainable(False)

    def set_trainable(self, trainable: bool) -> None:
        for param in self.parameters():
            param.requires_grad = trainable

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        """Convert [B, C, H, W] into non-overlapping flattened patches [B, N, C*P*P]."""
        bsz, chans, height, width = images.shape
        p = self.patch_size
        if height != self.img_size or width != self.img_size:
            raise ValueError(f"Expected image size {self.img_size}x{self.img_size}, got {height}x{width}")
        # Match Conv2d(in_c, out_c, kernel_size=p, stride=p) memory layout: [C, kh, kw] per patch
        patches = images.unfold(2, p, p).unfold(3, p, p)  # [B, C, gh, gw, p, p]
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        return patches.view(bsz, self.num_patches, chans * p * p)

    @torch.no_grad()
    def load_from_timm_model(self, timm_vit: nn.Module) -> None:
        """Losslessly copy weights from a timm VisionTransformer into this Linear-only encoder."""
        conv = timm_vit.patch_embed.proj
        self.patch_embed.weight.copy_(conv.weight.detach().reshape(self.d_model, self.patch_dim))
        if conv.bias is not None and self.patch_embed.bias is not None:
            self.patch_embed.bias.copy_(conv.bias.detach())

        self.cls_token.copy_(timm_vit.cls_token.detach())
        self.pos_embed.copy_(timm_vit.pos_embed.detach())

        if len(timm_vit.blocks) != len(self.blocks):
            raise ValueError(f"Layer count mismatch: timm={len(timm_vit.blocks)} vs self={len(self.blocks)}")

        for dst_blk, src_blk in zip(self.blocks, timm_vit.blocks):
            dst_blk.norm1.weight.copy_(src_blk.norm1.weight.detach())
            dst_blk.norm1.bias.copy_(src_blk.norm1.bias.detach())

            # Split fused qkv [3*D, D] -> q_proj, k_proj, v_proj [D, D]
            qkv_w = src_blk.attn.qkv.weight.detach()
            qw, kw, vw = qkv_w.chunk(3, dim=0)
            dst_blk.attn.q_proj.weight.copy_(qw)
            dst_blk.attn.k_proj.weight.copy_(kw)
            dst_blk.attn.v_proj.weight.copy_(vw)

            if src_blk.attn.qkv.bias is not None:
                qb, kb, vb = src_blk.attn.qkv.bias.detach().chunk(3, dim=0)
                dst_blk.attn.q_proj.bias.copy_(qb)
                dst_blk.attn.k_proj.bias.copy_(kb)
                dst_blk.attn.v_proj.bias.copy_(vb)

            dst_blk.attn.o_proj.weight.copy_(src_blk.attn.proj.weight.detach())
            if src_blk.attn.proj.bias is not None:
                dst_blk.attn.o_proj.bias.copy_(src_blk.attn.proj.bias.detach())

            dst_blk.norm2.weight.copy_(src_blk.norm2.weight.detach())
            dst_blk.norm2.bias.copy_(src_blk.norm2.bias.detach())

            dst_blk.ffn.fc1.weight.copy_(src_blk.mlp.fc1.weight.detach())
            if src_blk.mlp.fc1.bias is not None:
                dst_blk.ffn.fc1.bias.copy_(src_blk.mlp.fc1.bias.detach())

            dst_blk.ffn.fc2.weight.copy_(src_blk.mlp.fc2.weight.detach())
            if src_blk.mlp.fc2.bias is not None:
                dst_blk.ffn.fc2.bias.copy_(src_blk.mlp.fc2.bias.detach())

        self.norm.weight.copy_(timm_vit.norm.weight.detach())
        self.norm.bias.copy_(timm_vit.norm.bias.detach())

    def load_pretrained_from_timm(self, timm_name: str = "vit_small_patch16_224") -> None:
        import timm

        timm_vit = timm.create_model(timm_name, pretrained=True)
        self.load_from_timm_model(timm_vit)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode [B, 3, 224, 224] -> visual memory tokens [B, 197, d_model]."""
        bsz = images.shape[0]
        patches = self.patchify(images)
        x = self.patch_embed(patches)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)
