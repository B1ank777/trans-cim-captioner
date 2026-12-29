from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Digital45nmConfig:
    """Unified 45nm CMOS digital op energies (Horowitz ISSCC 2014 + Phase 5 RTL override slot)."""

    source: str = "horowitz_45nm"
    int8_mac_pj: float = 0.23
    int16_mac_pj: float = 0.65
    fp32_mac_pj: float = 4.6
    int16_add_pj: float = 0.03
    int16_mul_pj: float = 0.62
    layernorm_per_elem_pj: float = 0.45
    softmax_per_elem_pj: float = 0.60
    gelu_per_elem_pj: float = 0.35
    relu_per_elem_pj: float = 0.01
    embedding_lookup_per_elem_pj: float = 0.05
    rtl_measured_overrides_j_per_image: Dict[str, Optional[float]] = field(default_factory=dict)


def compute_digital_non_vmm_energy(
    *,
    num_enc_layers: int = 12,
    num_dec_layers: int = 6,
    enc_tokens: int = 197,
    dec_gen_steps: int = 15,
    d_model: int = 384,
    ffn_dim: int = 1536,
    num_heads: int = 6,
    cfg: Digital45nmConfig = Digital45nmConfig(),
) -> Dict[str, float]:
    """Compute exact per-image 45nm digital non-VMM energy for full autoregressive captioning.

    Supports seamless Phase 5 replacement of any component via `cfg.rtl_measured_overrides_j_per_image`.
    """
    head_dim = d_model // num_heads

    # 1. Dynamic Attention MACs (QK^T and Attn*V) in INT16 digital CMOS
    enc_dyn_macs = num_enc_layers * (2 * num_heads * enc_tokens * enc_tokens * head_dim)
    # Autoregressive decoder with KV cache: step t attends to t self tokens and enc_tokens cross tokens
    self_len_sum = sum(range(1, dec_gen_steps + 1))
    dec_self_dyn_macs = num_dec_layers * (2 * num_heads * self_len_sum * head_dim)
    dec_cross_dyn_macs = num_dec_layers * (2 * num_heads * dec_gen_steps * enc_tokens * head_dim)
    dyn_attn_j = (enc_dyn_macs + dec_self_dyn_macs + dec_cross_dyn_macs) * cfg.int16_mac_pj * 1e-12

    # 2. Softmax elements
    enc_softmax_elems = num_enc_layers * num_heads * enc_tokens * enc_tokens
    dec_softmax_elems = num_dec_layers * num_heads * (self_len_sum + dec_gen_steps * enc_tokens)
    softmax_j = (enc_softmax_elems + dec_softmax_elems) * cfg.softmax_per_elem_pj * 1e-12

    # 3. LayerNorm elements (2 per ViT block + 1 final enc norm; 3 per Dec block + 1 final dec norm)
    ln_elems = (num_enc_layers * 2 + 1) * enc_tokens * d_model + (num_dec_layers * 3 + 1) * dec_gen_steps * d_model
    layernorm_j = ln_elems * cfg.layernorm_per_elem_pj * 1e-12

    # 4. Activations (Encoder GELU + Decoder ReLU)
    gelu_j = (num_enc_layers * enc_tokens * ffn_dim) * cfg.gelu_per_elem_pj * 1e-12
    relu_j = (num_dec_layers * dec_gen_steps * ffn_dim) * cfg.relu_per_elem_pj * 1e-12
    activation_j = gelu_j + relu_j

    # 5. Residuals + Embeddings
    res_adds = (num_enc_layers * 2 * enc_tokens * d_model) + (num_dec_layers * 3 * dec_gen_steps * d_model)
    emb_elems = (enc_tokens + dec_gen_steps) * d_model
    residual_emb_j = (res_adds * cfg.int16_add_pj + emb_elems * cfg.embedding_lookup_per_elem_pj) * 1e-12

    breakdown = {
        "dynamic_attention": dyn_attn_j,
        "softmax": softmax_j,
        "layernorm": layernorm_j,
        "activation": activation_j,
        "residual_and_embedding": residual_emb_j,
    }

    # Apply Phase 5 RTL-measured overrides when provided
    for key, val in cfg.rtl_measured_overrides_j_per_image.items():
        if val is not None and key in breakdown:
            breakdown[key] = float(val)

    breakdown["total_j"] = sum(breakdown.values())
    return breakdown


def compute_full_digital_mac_energy(
    *,
    total_static_linear_macs_per_image: float,
    cfg: Digital45nmConfig = Digital45nmConfig(),
    precision: str = "int8",
) -> float:
    """Compute matched-scope 45nm digital static-VMM MAC energy for apples-to-apples comparison."""
    pj_map = {
        "int8": cfg.int8_mac_pj,
        "int16": cfg.int16_mac_pj,
        "fp32": cfg.fp32_mac_pj,
    }
    if precision not in pj_map:
        raise ValueError(f"Unsupported digital precision: {precision}")
    return float(total_static_linear_macs_per_image) * pj_map[precision] * 1e-12
