from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

LayerKVCache = Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]


class MultiHeadAttention(nn.Module):
    """Hardware-friendly Multi-Head Attention with native KV Cache support.

    For `d_model=384, num_heads=6`, `head_dim=64`, so `scale = 1 / sqrt(64) = 0.125 = 2^-3`,
    which maps to an exact arithmetic right-shift (`>> 3`) in Verilog with zero multipliers.
    """

    def __init__(self, d_model: int = 384, num_heads: int = 6, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _reshape_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: Optional[torch.Tensor] = None,
        value: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_cross_attn: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, tq, _ = query.shape
        q = self._reshape_heads(self.q_proj(query))

        if is_cross_attn and past_kv is not None:
            k, v = past_kv
        else:
            if key is None or value is None:
                raise ValueError("key and value must be provided when past_kv is None or self-attention")
            k_new = self._reshape_heads(self.k_proj(key))
            v_new = self._reshape_heads(self.v_proj(value))
            if (not is_cross_attn) and past_kv is not None:
                past_k, past_v = past_kv
                k = torch.cat([past_k, k_new], dim=2)
                v = torch.cat([past_v, v_new], dim=2)
            else:
                k, v = k_new, v_new

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            mask = attn_mask
            if mask.dim() == 2:
                mask = mask[None, None, :, :]
            elif mask.dim() == 3:
                mask = mask[:, None, :, :]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores.masked_fill(mask == 0, float("-inf"))

        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, tq, self.d_model)
        out = self.o_proj(out)

        present_kv = (k, v) if use_cache else None
        return out, present_kv


class DecoderFFN(nn.Module):
    """Two-layer feed-forward network with hardware-friendly ReLU activation by default."""

    def __init__(
        self,
        d_model: int = 384,
        ffn_dim: int = 1536,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        if activation == "relu":
            self.act: nn.Module = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


class DecoderLayer(nn.Module):
    """Pre-LN Transformer Decoder layer with KV-Cache support."""

    def __init__(
        self,
        d_model: int = 384,
        num_heads: int = 6,
        ffn_dim: int = 1536,
        dropout: float = 0.1,
        activation: str = "relu",
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.norm_first = bool(norm_first)
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn = DecoderFFN(d_model=d_model, ffn_dim=ffn_dim, dropout=dropout, activation=activation)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor],
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[LayerKVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[LayerKVCache]]:
        past_self = None if past_key_value is None else (past_key_value[0], past_key_value[1])
        past_cross = (
            None
            if (past_key_value is None or past_key_value[2] is None or past_key_value[3] is None)
            else (past_key_value[2], past_key_value[3])
        )

        if self.norm_first:
            h = self.norm1(x)
            sa_out, present_self = self.self_attn(
                query=h,
                key=h,
                value=h,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                past_kv=past_self,
                is_cross_attn=False,
                use_cache=use_cache,
            )
            x = x + self.dropout(sa_out)

            h = self.norm2(x)
            ca_out, present_cross = self.cross_attn(
                query=h,
                key=memory,
                value=memory,
                past_kv=past_cross,
                is_cross_attn=True,
                use_cache=use_cache,
            )
            x = x + self.dropout(ca_out)

            x = x + self.dropout(self.ffn(self.norm3(x)))
        else:
            sa_out, present_self = self.self_attn(
                query=x,
                key=x,
                value=x,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                past_kv=past_self,
                is_cross_attn=False,
                use_cache=use_cache,
            )
            x = self.norm1(x + self.dropout(sa_out))

            ca_out, present_cross = self.cross_attn(
                query=x,
                key=memory,
                value=memory,
                past_kv=past_cross,
                is_cross_attn=True,
                use_cache=use_cache,
            )
            x = self.norm2(x + self.dropout(ca_out))

            x = self.norm3(x + self.dropout(self.ffn(x)))

        if not use_cache:
            return x, None
        assert present_self is not None and present_cross is not None
        return x, (present_self[0], present_self[1], present_cross[0], present_cross[1])


class HardwareFriendlyDecoder(nn.Module):
    """6-layer Pre-LN ReLU Transformer Decoder with native KV Cache."""

    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        ffn_dim: int = 1536,
        dropout: float = 0.1,
        activation: str = "relu",
        norm_first: bool = True,
        max_len: int = 30,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.max_len = int(max_len)
        self.pad_id = int(pad_id)

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    activation=activation,
                    norm_first=norm_first,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def _build_causal_mask(self, query_len: int, key_len: int, device: torch.device) -> torch.Tensor:
        past_len = key_len - query_len
        q_pos = torch.arange(past_len, key_len, device=device)[:, None]
        k_pos = torch.arange(key_len, device=device)[None, :]
        return k_pos <= q_pos

    def forward(
        self,
        input_ids: torch.Tensor,
        memory: Optional[torch.Tensor],
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[LayerKVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[LayerKVCache]]]:
        bsz, seq_len = input_ids.shape
        past_len = 0 if past_key_values is None else int(past_key_values[0][0].size(2))
        total_len = past_len + seq_len
        if total_len > self.max_len:
            raise ValueError(f"Sequence length {total_len} exceeds max_len {self.max_len}")

        device = input_ids.device
        positions = torch.arange(past_len, total_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model) + self.position_embedding(positions)
        x = self.dropout(x)

        if past_key_values is None and tgt_key_padding_mask is None:
            tgt_key_padding_mask = input_ids.eq(self.pad_id)

        tgt_mask = self._build_causal_mask(seq_len, total_len, device)

        next_cache: List[LayerKVCache] = []
        for idx, layer in enumerate(self.layers):
            layer_past = None if past_key_values is None else past_key_values[idx]
            x, present = layer(
                x=x,
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                past_key_value=layer_past,
                use_cache=use_cache,
            )
            if use_cache:
                assert present is not None
                next_cache.append(present)

        logits = self.output_proj(self.final_norm(x))
        return logits, (next_cache if use_cache else None)
