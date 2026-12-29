from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import yaml

from .digital_ops_45nm import Digital45nmConfig, compute_digital_non_vmm_energy, compute_full_digital_mac_energy
from .peripheral_model import PeripheralConfig, compute_peripheral_energy
from .sram_cacti_45nm import Sram45nmConfig, compute_autoregressive_sram_energy


@dataclass
class EndToEndEnergyReport:
    """Complete 4-bucket end-to-end per-image energy & PPA report at unified 45nm CMOS."""

    technology_node_nm: int
    crossbar_core_energy_j: float
    analog_peripheral_energy_j: float
    digital_non_vmm_energy_j: float
    sram_kv_cache_energy_j: float
    cim_total_energy_j: float
    full_digital_int8_total_energy_j: float
    full_digital_int16_total_energy_j: float
    energy_ratio_vs_digital_int8: float
    energy_ratio_vs_digital_int16: float
    crossbar_area_mm2: float
    peripheral_area_mm2: float
    total_cim_area_mm2: float
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_45nm_energy_config(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def estimate_end_to_end_energy_and_ppa(
    *,
    energy_cfg: Dict[str, Any],
    core_read_energy_j_per_image: float,
    adc_conversions_per_image: float,
    dac_base_conversions_per_image: float,
    digital_accum_ops_per_image: float,
    bias_ops_per_image: float,
    adaptive_shift_ops_per_image: float,
    total_static_linear_macs_per_image: float,
    total_crossbar_cells: int,
    num_adcs: int,
    num_dacs: int,
    num_enc_layers: int = 12,
    num_dec_layers: int = 6,
    enc_tokens: int = 197,
    dec_gen_steps: int = 15,
    d_model: int = 384,
    ffn_dim: int = 1536,
    num_heads: int = 6,
    allow_explicit_zero_periph: bool = False,
) -> EndToEndEnergyReport:
    """Combine all 4 energy buckets + 45nm matched Full-Digital baseline + Area PPA."""
    tech_nm = int(energy_cfg.get("technology_node_nm", 45))
    ap = energy_cfg["analog_peripherals"]
    periph_cfg = PeripheralConfig(
        adc_unit_energy_pj=float(ap["adc_unit_energy_pj"]),
        dac_unit_energy_pj=float(ap["dac_unit_energy_pj"]),
        digital_accum_energy_pj_per_op=float(ap.get("digital_accum_energy_pj_per_op", 0.03)),
        bias_add_energy_pj_per_op=float(ap.get("bias_add_energy_pj_per_op", 0.03)),
        adaptive_shift_energy_pj_per_op=float(ap.get("adaptive_shift_energy_pj_per_op", 0.005)),
        dac_count_mode=str(ap.get("dac_count_mode", "multi_bit_voltage")),
        dac_input_bits=int(ap.get("dac_input_bits", 10)),
        adc_source=str(ap.get("adc_source", "unspecified")),
        dac_source=str(ap.get("dac_source", "unspecified")),
        allow_explicit_zero=allow_explicit_zero_periph,
    )
    periph = compute_peripheral_energy(
        adc_conversions=adc_conversions_per_image,
        dac_base_conversions=dac_base_conversions_per_image,
        digital_accum_ops=digital_accum_ops_per_image,
        bias_ops=bias_ops_per_image,
        adaptive_shift_ops=adaptive_shift_ops_per_image,
        cfg=periph_cfg,
    )

    dig_raw = energy_cfg["digital_non_vmm_45nm"]
    dig_cfg = Digital45nmConfig(
        source=str(dig_raw.get("source", "horowitz_45nm")),
        int8_mac_pj=float(dig_raw.get("int8_mac_pj", 0.23)),
        int16_mac_pj=float(dig_raw.get("int16_mac_pj", 0.65)),
        fp32_mac_pj=float(dig_raw.get("fp32_mac_pj", 4.6)),
        int16_add_pj=float(dig_raw.get("int16_add_pj", 0.03)),
        int16_mul_pj=float(dig_raw.get("int16_mul_pj", 0.62)),
        layernorm_per_elem_pj=float(dig_raw.get("layernorm_per_elem_pj", 0.45)),
        softmax_per_elem_pj=float(dig_raw.get("softmax_per_elem_pj", 0.60)),
        gelu_per_elem_pj=float(dig_raw.get("gelu_per_elem_pj", 0.35)),
        relu_per_elem_pj=float(dig_raw.get("relu_per_elem_pj", 0.01)),
        embedding_lookup_per_elem_pj=float(dig_raw.get("embedding_lookup_per_elem_pj", 0.05)),
        rtl_measured_overrides_j_per_image=dict(dig_raw.get("rtl_measured_overrides_j_per_image") or {}),
    )
    digital_non_vmm = compute_digital_non_vmm_energy(
        num_enc_layers=num_enc_layers,
        num_dec_layers=num_dec_layers,
        enc_tokens=enc_tokens,
        dec_gen_steps=dec_gen_steps,
        d_model=d_model,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        cfg=dig_cfg,
    )

    sram_raw = energy_cfg["sram_cacti_45nm"]
    sram_cfg = Sram45nmConfig(
        source=str(sram_raw.get("source", "CACTI_6.5_45nm")),
        read_pj_per_byte=float(sram_raw.get("read_pj_per_byte", 3.0)),
        write_pj_per_byte=float(sram_raw.get("write_pj_per_byte", 3.5)),
    )
    sram = compute_autoregressive_sram_energy(
        num_enc_layers=num_enc_layers,
        num_dec_layers=num_dec_layers,
        enc_tokens=enc_tokens,
        dec_gen_steps=dec_gen_steps,
        d_model=d_model,
        ffn_dim=ffn_dim,
        cfg=sram_cfg,
    )

    cim_total = (
        float(core_read_energy_j_per_image)
        + periph.total_energy_j
        + digital_non_vmm["total_j"]
        + sram["total_j"]
    )
    dig_int8_static = compute_full_digital_mac_energy(
        total_static_linear_macs_per_image=total_static_linear_macs_per_image,
        cfg=dig_cfg,
        precision="int8",
    )
    dig_int16_static = compute_full_digital_mac_energy(
        total_static_linear_macs_per_image=total_static_linear_macs_per_image,
        cfg=dig_cfg,
        precision="int16",
    )
    full_dig_int8 = dig_int8_static + digital_non_vmm["total_j"] + sram["total_j"]
    full_dig_int16 = dig_int16_static + digital_non_vmm["total_j"] + sram["total_j"]

    # Area estimation at unified tech node (F = tech_nm * 1e-6 mm)
    f_mm = tech_nm * 1e-6
    cell_area_f2 = float(energy_cfg["crossbar"].get("cell_area_f2", 16.0))
    crossbar_area_mm2 = float(total_crossbar_cells) * cell_area_f2 * (f_mm * f_mm)
    adc_area_mm2 = float(num_adcs) * float(ap.get("adc_area_um2_per_unit", 1800.0)) * 1e-6
    dac_area_mm2 = float(num_dacs) * float(ap.get("dac_area_um2_per_unit", 180.0)) * 1e-6
    periph_area_mm2 = adc_area_mm2 + dac_area_mm2

    return EndToEndEnergyReport(
        technology_node_nm=tech_nm,
        crossbar_core_energy_j=float(core_read_energy_j_per_image),
        analog_peripheral_energy_j=periph.total_energy_j,
        digital_non_vmm_energy_j=digital_non_vmm["total_j"],
        sram_kv_cache_energy_j=sram["total_j"],
        cim_total_energy_j=cim_total,
        full_digital_int8_total_energy_j=full_dig_int8,
        full_digital_int16_total_energy_j=full_dig_int16,
        energy_ratio_vs_digital_int8=cim_total / max(full_dig_int8, 1e-30),
        energy_ratio_vs_digital_int16=cim_total / max(full_dig_int16, 1e-30),
        crossbar_area_mm2=crossbar_area_mm2,
        peripheral_area_mm2=periph_area_mm2,
        total_cim_area_mm2=crossbar_area_mm2 + periph_area_mm2,
        details={
            "peripheral": asdict(periph),
            "digital_non_vmm": digital_non_vmm,
            "sram_kv_cache": sram,
            "boundaries": energy_cfg.get("boundaries", {}),
        },
    )
