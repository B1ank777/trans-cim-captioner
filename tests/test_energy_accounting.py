from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from trans_cim.energy.conductance import extract_model_tiles
from trans_cim.energy.peripheral_model import PeripheralConfig, sweep_adc_dac_sensitivity
from trans_cim.energy.ppa_model import estimate_end_to_end_energy_and_ppa, load_45nm_energy_config
from trans_cim.energy.spice_validator import analytic_tile_energy
from trans_cim.hardware.crosssim_mapper import map_model_to_crosssim
from trans_cim.hardware.specs import HardwareSpec
from trans_cim.models.factory import ModelConfig, build_captioner_from_config


def test_peripheral_config_rejects_silent_zero_fallback() -> None:
    cfg_bad = PeripheralConfig(adc_unit_energy_pj=0.0, dac_unit_energy_pj=0.1)
    with pytest.raises(ValueError, match="adc_unit_energy_pj"):
        cfg_bad.validate()

    cfg_bad2 = PeripheralConfig(adc_unit_energy_pj=1.0, dac_unit_energy_pj=0.0)
    with pytest.raises(ValueError, match="dac_unit_energy_pj"):
        cfg_bad2.validate()


def test_analytic_tile_energy_and_balanced_extraction() -> None:
    r = np.full((4, 8), 1000.0, dtype=np.float64)
    v = np.full((4,), 0.1, dtype=np.float64)
    res = analytic_tile_energy(r, v, pulse_ns=10.0)
    # 4 * 8 = 32 resistors of 1 kOhm at 0.1 V => P = 32 * 0.01 / 1000 = 3.2e-4 W; E = 3.2e-12 J
    assert abs(res["power_w"] - 3.2e-4) < 1e-12
    assert abs(res["energy_j"] - 3.2e-12) < 1e-20

    mini_cfg = ModelConfig(
        name="mini_energy",
        encoder={
            "img_size": 32,
            "patch_size": 16,
            "d_model": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "pretrained": False,
        },
        decoder={
            "d_model": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "activation": "relu",
            "norm_first": True,
            "max_len": 12,
        },
        vocab={"vocab_size": 64, "min_freq": 1, "pad_id": 0, "bos_id": 1, "eos_id": 2, "unk_id": 3},
    )
    model = build_captioner_from_config(mini_cfg, override_pretrained=False)
    spec = HardwareSpec(backend="crosssim", scope="lm_head_only", tile_rows=64, tile_cols=64)
    mapped, _ = map_model_to_crosssim(model, spec)
    tiles = extract_model_tiles(mapped)
    assert len(tiles) == 2  # BALANCED => pos + neg
    assert {t.polarity for t in tiles} == {"pos", "neg"}


def test_four_bucket_45nm_end_to_end_and_rtl_override() -> None:
    cfg = load_45nm_energy_config(Path("configs/energy/tech_45nm_reference.yaml"))
    report = estimate_end_to_end_energy_and_ppa(
        energy_cfg=cfg,
        core_read_energy_j_per_image=2.0e-5,
        adc_conversions_per_image=5.0e6,
        dac_base_conversions_per_image=5.0e6,
        digital_accum_ops_per_image=5.0e6,
        bias_ops_per_image=1.0e6,
        adaptive_shift_ops_per_image=5.0e6,
        total_static_linear_macs_per_image=4.0e9,
        total_crossbar_cells=38_830_000 * 2,
        num_adcs=1024,
        num_dacs=1024,
    )
    bucket_sum = (
        report.crossbar_core_energy_j
        + report.analog_peripheral_energy_j
        + report.digital_non_vmm_energy_j
        + report.sram_kv_cache_energy_j
    )
    assert abs(report.cim_total_energy_j - bucket_sum) < 1e-18
    assert report.technology_node_nm == 45
    assert report.total_cim_area_mm2 > 0.0

    # Test Phase 5 RTL-measured override slot
    cfg["digital_non_vmm_45nm"]["rtl_measured_overrides_j_per_image"]["layernorm"] = 1.23e-6
    report_rtl = estimate_end_to_end_energy_and_ppa(
        energy_cfg=cfg,
        core_read_energy_j_per_image=2.0e-5,
        adc_conversions_per_image=5.0e6,
        dac_base_conversions_per_image=5.0e6,
        digital_accum_ops_per_image=5.0e6,
        bias_ops_per_image=1.0e6,
        adaptive_shift_ops_per_image=5.0e6,
        total_static_linear_macs_per_image=4.0e9,
        total_crossbar_cells=38_830_000 * 2,
        num_adcs=1024,
        num_dacs=1024,
    )
    assert report_rtl.details["digital_non_vmm"]["layernorm"] == 1.23e-6

    # Test sensitivity grid sweep
    grid = sweep_adc_dac_sensitivity(
        core_read_energy_j=report.crossbar_core_energy_j,
        digital_non_vmm_energy_j=report.digital_non_vmm_energy_j,
        sram_energy_j=report.sram_kv_cache_energy_j,
        adc_conversions=5.0e6,
        dac_base_conversions=5.0e6,
        digital_accum_ops=5.0e6,
        bias_ops=1.0e6,
        adaptive_shift_ops=5.0e6,
        base_cfg=PeripheralConfig(adc_unit_energy_pj=1.0, dac_unit_energy_pj=0.1),
    )
    assert len(grid) == 25
