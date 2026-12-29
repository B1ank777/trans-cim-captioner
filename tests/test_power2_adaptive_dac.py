from __future__ import annotations

import torch
import torch.nn as nn

from trans_cim.hardware.crosssim_mapper import map_model_to_crosssim
from trans_cim.hardware.dac_scaling import calibrate_layer_dac_scales, nearest_power_of_two_ceil
from trans_cim.hardware.specs import HardwareSpec


class _ToyTwoLayerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.output_proj = nn.Linear(64, 64, bias=True)

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        return self.decoder.output_proj(images)


def test_nearest_power_of_two_ceil() -> None:
    assert nearest_power_of_two_ceil(1.0) == (0, 1.0)
    assert nearest_power_of_two_ceil(3.2) == (2, 4.0)
    assert nearest_power_of_two_ceil(50.0) == (6, 64.0)
    assert nearest_power_of_two_ceil(77.4) == (7, 128.0)


def test_power2_adaptive_dac_eliminates_clipping_and_preserves_bias() -> None:
    torch.manual_seed(99)
    model = _ToyTwoLayerModel()
    with torch.no_grad():
        model.decoder.output_proj.bias.fill_(5.25)
    model.eval()

    # Large activations (~ +/- 45) that suffer severe clipping under fixed [-1, 1] CrossSim DAC
    x = torch.randn(4, 64) * 15.0
    dummy_caps = torch.zeros(4, 4, dtype=torch.long)

    with torch.no_grad():
        ref = model(x, dummy_caps)

    spec_fixed = HardwareSpec(
        backend="crosssim",
        scope="lm_head_only",
        tile_rows=64,
        tile_cols=64,
        dac_bits=10,
        dac_model="QuantizerDAC",
        dac_range_mode="fixed",
    )
    m_fixed, _ = map_model_to_crosssim(model, spec_fixed)
    with torch.no_grad():
        out_fixed = m_fixed(x, dummy_caps)

    scales = calibrate_layer_dac_scales(
        model,
        ["decoder.output_proj"],
        [(x, dummy_caps)],
        device=torch.device("cpu"),
        mode="power2_layer_wise",
    )
    shift_k = int(scales["decoder.output_proj"]["shift_k"])
    assert scales["decoder.output_proj"]["scale"] == float(2**shift_k)
    assert scales["decoder.output_proj"]["scale"] >= float(x.abs().max().item())

    spec_p2 = HardwareSpec(
        backend="crosssim",
        scope="lm_head_only",
        tile_rows=64,
        tile_cols=64,
        dac_bits=10,
        dac_model="QuantizerDAC",
        dac_range_mode="power2_layer_wise",
    )
    m_p2, _ = map_model_to_crosssim(model, spec_p2, dac_scales=scales)
    with torch.no_grad():
        out_p2 = m_p2(x, dummy_caps)

    mae_fixed = (ref - out_fixed).abs().mean().item()
    mae_p2 = (ref - out_p2).abs().mean().item()
    assert mae_fixed > 1.0, "Expected severe clipping error under fixed [-1,1] DAC"
    assert mae_p2 < 0.05, f"Power-of-2 Adaptive DAC failed to recover accuracy: MAE={mae_p2}"
    assert mae_p2 < mae_fixed * 0.02
