from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Sram45nmConfig:
    """45nm on-chip SRAM energy (CACTI 6.5 reference)."""

    source: str = "CACTI_6.5_45nm_onchip_SRAM_reference"
    read_pj_per_byte: float = 3.0
    write_pj_per_byte: float = 3.5


def compute_autoregressive_sram_energy(
    *,
    num_enc_layers: int = 12,
    num_dec_layers: int = 6,
    enc_tokens: int = 197,
    dec_gen_steps: int = 15,
    d_model: int = 384,
    ffn_dim: int = 1536,
    activation_bytes: int = 2,  # INT16 digital activations
    kv_bytes: int = 1,          # INT8 KV cache storage (XCZU5EV BRAM contract)
    cfg: Sram45nmConfig = Sram45nmConfig(),
) -> Dict[str, float]:
    """Estimate per-image on-chip SRAM buffer + autoregressive KV Cache read/write energy."""
    # Encoder activation traffic (each block reads/writes token tensors & FFN intermediates)
    enc_act_bytes = num_enc_layers * enc_tokens * (4 * d_model + 2 * ffn_dim) * activation_bytes

    # Decoder activation traffic across autoregressive generation steps
    dec_act_bytes = num_dec_layers * dec_gen_steps * (6 * d_model + 2 * ffn_dim) * activation_bytes

    # KV Cache writes: 1 write per layer per step for self K/V + 1 write per layer for visual cross K/V
    kv_write_bytes = num_dec_layers * (2 * dec_gen_steps * d_model + 2 * enc_tokens * d_model) * kv_bytes
    # KV Cache reads: step t reads t self K/V tokens + enc_tokens cross K/V tokens
    self_len_sum = sum(range(1, dec_gen_steps + 1))
    kv_read_bytes = num_dec_layers * (2 * self_len_sum * d_model + 2 * dec_gen_steps * enc_tokens * d_model) * kv_bytes

    act_energy_j = (enc_act_bytes + dec_act_bytes) * (cfg.read_pj_per_byte + cfg.write_pj_per_byte) * 1e-12
    kv_energy_j = (kv_read_bytes * cfg.read_pj_per_byte + kv_write_bytes * cfg.write_pj_per_byte) * 1e-12

    return {
        "activation_sram_energy_j": act_energy_j,
        "kv_cache_sram_energy_j": kv_energy_j,
        "kv_read_bytes": float(kv_read_bytes),
        "kv_write_bytes": float(kv_write_bytes),
        "total_j": act_energy_j + kv_energy_j,
    }
