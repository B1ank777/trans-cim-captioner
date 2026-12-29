from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

BOLTZMANN_J_PER_K = 1.380649e-23


@dataclass(frozen=True)
class PeripheralConfig:
    """45nm parameterized analog/mixed-signal peripheral unit energies (pJ per conversion/op)."""

    adc_unit_energy_pj: float
    dac_unit_energy_pj: float
    digital_accum_energy_pj_per_op: float = 0.03
    bias_add_energy_pj_per_op: float = 0.03
    adaptive_shift_energy_pj_per_op: float = 0.005
    dac_count_mode: str = "multi_bit_voltage"
    dac_input_bits: int = 10
    adc_source: str = "unspecified"
    dac_source: str = "unspecified"
    allow_explicit_zero: bool = False

    def validate(self) -> None:
        if not self.allow_explicit_zero:
            if self.adc_unit_energy_pj <= 0.0:
                raise ValueError(
                    "adc_unit_energy_pj must be > 0 (refusing silent 0 fallback; set allow_explicit_zero=True if intentional)."
                )
            if self.dac_unit_energy_pj <= 0.0:
                raise ValueError(
                    "dac_unit_energy_pj must be > 0 (refusing silent 0 fallback; set allow_explicit_zero=True if intentional)."
                )
        if self.dac_count_mode not in {"multi_bit_voltage", "bit_serial_input"}:
            raise ValueError(f"Unsupported dac_count_mode: {self.dac_count_mode}")


@dataclass
class PeripheralBreakdown:
    adc_conversions: float = 0.0
    dac_conversions: float = 0.0
    digital_accum_ops: float = 0.0
    bias_ops: float = 0.0
    adaptive_shift_ops: float = 0.0
    adc_energy_j: float = 0.0
    dac_energy_j: float = 0.0
    digital_accum_energy_j: float = 0.0
    bias_energy_j: float = 0.0
    adaptive_shift_energy_j: float = 0.0

    @property
    def total_energy_j(self) -> float:
        return (
            self.adc_energy_j
            + self.dac_energy_j
            + self.digital_accum_energy_j
            + self.bias_energy_j
            + self.adaptive_shift_energy_j
        )


def ktc_min_sampling_cap_f(full_scale_v: float, bits: int, temperature_k: float = 300.0) -> float:
    """Minimum sampling capacitance such that sqrt(kT/C) <= LSB / sqrt(12)."""
    lsb = float(full_scale_v) / float(1 << bits)
    return 12.0 * BOLTZMANN_J_PER_K * float(temperature_k) / (lsb * lsb)


def compute_peripheral_energy(
    *,
    adc_conversions: float,
    dac_base_conversions: float,
    digital_accum_ops: float,
    bias_ops: float,
    adaptive_shift_ops: float,
    cfg: PeripheralConfig,
) -> PeripheralBreakdown:
    """Compute peripheral energies strictly decoupled from crossbar resistive core energy."""
    cfg.validate()
    dac_mult = float(cfg.dac_input_bits) if cfg.dac_count_mode == "bit_serial_input" else 1.0
    dac_conv = float(dac_base_conversions) * dac_mult

    return PeripheralBreakdown(
        adc_conversions=float(adc_conversions),
        dac_conversions=dac_conv,
        digital_accum_ops=float(digital_accum_ops),
        bias_ops=float(bias_ops),
        adaptive_shift_ops=float(adaptive_shift_ops),
        adc_energy_j=float(adc_conversions) * cfg.adc_unit_energy_pj * 1e-12,
        dac_energy_j=dac_conv * cfg.dac_unit_energy_pj * 1e-12,
        digital_accum_energy_j=float(digital_accum_ops) * cfg.digital_accum_energy_pj_per_op * 1e-12,
        bias_energy_j=float(bias_ops) * cfg.bias_add_energy_pj_per_op * 1e-12,
        adaptive_shift_energy_j=float(adaptive_shift_ops) * cfg.adaptive_shift_energy_pj_per_op * 1e-12,
    )


def sweep_adc_dac_sensitivity(
    *,
    core_read_energy_j: float,
    digital_non_vmm_energy_j: float,
    sram_energy_j: float,
    adc_conversions: float,
    dac_base_conversions: float,
    digital_accum_ops: float,
    bias_ops: float,
    adaptive_shift_ops: float,
    base_cfg: PeripheralConfig,
    adc_grid_pj: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0),
    dac_grid_pj: Sequence[float] = (0.01, 0.03, 0.1, 0.3, 1.0),
) -> List[Dict[str, float | str]]:
    """Sweep e_ADC x e_DAC without re-running model forward passes."""
    rows: List[Dict[str, float | str]] = []
    for e_adc in adc_grid_pj:
        for e_dac in dac_grid_pj:
            cfg = PeripheralConfig(
                adc_unit_energy_pj=float(e_adc),
                dac_unit_energy_pj=float(e_dac),
                digital_accum_energy_pj_per_op=base_cfg.digital_accum_energy_pj_per_op,
                bias_add_energy_pj_per_op=base_cfg.bias_add_energy_pj_per_op,
                adaptive_shift_energy_pj_per_op=base_cfg.adaptive_shift_energy_pj_per_op,
                dac_count_mode=base_cfg.dac_count_mode,
                dac_input_bits=base_cfg.dac_input_bits,
            )
            periph = compute_peripheral_energy(
                adc_conversions=adc_conversions,
                dac_base_conversions=dac_base_conversions,
                digital_accum_ops=digital_accum_ops,
                bias_ops=bias_ops,
                adaptive_shift_ops=adaptive_shift_ops,
                cfg=cfg,
            )
            total = core_read_energy_j + periph.total_energy_j + digital_non_vmm_energy_j + sram_energy_j
            parts = {
                "core_read": core_read_energy_j,
                "adc": periph.adc_energy_j,
                "dac": periph.dac_energy_j,
                "digital_non_vmm": digital_non_vmm_energy_j,
                "sram_kv_cache": sram_energy_j,
                "accum_bias_shift": periph.digital_accum_energy_j + periph.bias_energy_j + periph.adaptive_shift_energy_j,
            }
            dominant = max(parts.items(), key=lambda kv: kv[1])[0]
            rows.append(
                {
                    "adc_unit_energy_pj": float(e_adc),
                    "dac_unit_energy_pj": float(e_dac),
                    "total_energy_j": total,
                    "core_share": core_read_energy_j / max(total, 1e-30),
                    "adc_share": periph.adc_energy_j / max(total, 1e-30),
                    "dac_share": periph.dac_energy_j / max(total, 1e-30),
                    "digital_non_vmm_share": digital_non_vmm_energy_j / max(total, 1e-30),
                    "sram_share": sram_energy_j / max(total, 1e-30),
                    "dominant_component": dominant,
                }
            )
    return rows
