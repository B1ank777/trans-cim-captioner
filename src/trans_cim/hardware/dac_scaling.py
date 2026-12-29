from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


def nearest_power_of_two_ceil(value: float, min_exp: int = -12, max_exp: int = 12) -> Tuple[int, float]:
    """Return (shift_k, 2**k) such that 2**k >= value for exact Verilog bit-shift DAC scaling."""
    v = max(float(value), 2.0**min_exp)
    k = int(math.ceil(math.log2(v)))
    k = max(min_exp, min(max_exp, k))
    return k, float(2.0**k)


class AdaptiveDACLinear(nn.Module):
    """First-class hardware wrapper implementing adaptive DAC input range scaling.

    For `mode="power2_layer_wise"`, the input is divided by `2**shift_k` before
    entering CrossSim `AnalogLinear` (mapping inputs into `[-1, 1]` without clipping)
    and the linear output is multiplied back by `2**shift_k` while keeping digital
    bias unscaled. In Verilog, both scaling operations compile to pure arithmetic
    bit-shifts (`>> k` and `<< k`) with zero multipliers.
    """

    def __init__(
        self,
        analog_linear: nn.Module,
        *,
        mode: str = "power2_layer_wise",
        scale: float = 1.0,
        shift_k: int = 0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if mode not in {"power2_layer_wise", "absmax_layer_wise", "batch_wise"}:
            raise ValueError(f"Unsupported AdaptiveDACLinear mode: {mode}")
        self.analog_linear = analog_linear
        self.mode = str(mode)
        self.shift_k = int(shift_k)
        self.eps = float(eps)
        self.register_buffer("scale_buf", torch.tensor(max(float(scale), eps), dtype=torch.float32))

    @property
    def in_features(self) -> int:
        return int(getattr(self.analog_linear, "in_features"))

    @property
    def out_features(self) -> int:
        return int(getattr(self.analog_linear, "out_features"))

    @property
    def core(self):
        return getattr(self.analog_linear, "core", None)

    @property
    def bias(self):
        return getattr(self.analog_linear, "bias", None)

    def _broadcast_bias(self, output: torch.Tensor) -> Optional[torch.Tensor]:
        bias = self.bias
        if bias is None:
            return None
        shape = [1] * output.dim()
        shape[-1] = int(bias.numel())
        return bias.view(*shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "batch_wise":
            scale = x.detach().abs().amax().clamp_min(self.eps).to(dtype=x.dtype, device=x.device)
        else:
            scale = self.scale_buf.to(dtype=x.dtype, device=x.device)

        x_scaled = x / scale
        out = self.analog_linear(x_scaled)
        bias = self._broadcast_bias(out)
        if bias is None:
            return out * scale
        return (out - bias) * scale + bias


@torch.no_grad()
def calibrate_layer_dac_scales(
    digital_model: nn.Module,
    layer_names: Iterable[str],
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    mode: str = "power2_layer_wise",
    percentile: float = 100.0,
) -> Dict[str, Dict[str, float | int]]:
    """Offline activation range calibration for mapped Linear layers.

    Returns `{layer_name: {"absmax": float, "scale": float, "shift_k": int}}`.
    """
    names = list(layer_names)
    modules = dict(digital_model.named_modules())
    max_abs: Dict[str, float] = {n: 0.0 for n in names}
    samples: Dict[str, List[torch.Tensor]] = {n: [] for n in names}

    handles = []
    for name in names:
        if name not in modules:
            raise KeyError(f"Calibration layer not found in model: {name}")

        def _make_hook(layer_name: str):
            def _hook(_mod, inputs, _out):
                x = inputs[0].detach().float().abs()
                cur = float(x.amax().cpu())
                if cur > max_abs[layer_name]:
                    max_abs[layer_name] = cur
                if percentile < 100.0:
                    flat = x.reshape(-1).cpu()
                    # Keep bounded sample per batch to stay memory-safe
                    if flat.numel() > 16384:
                        step = max(flat.numel() // 16384, 1)
                        flat = flat[::step]
                    samples[layer_name].append(flat)
            return _hook

        handles.append(modules[name].register_forward_hook(_make_hook(name)))

    digital_model.eval()
    try:
        for images, captions in batches:
            images = images.to(device, non_blocking=True)
            captions = captions.to(device, non_blocking=True)
            _ = digital_model(images, captions[:, :-1])
    finally:
        for h in handles:
            h.remove()

    result: Dict[str, Dict[str, float | int]] = {}
    for name in names:
        if percentile < 100.0 and samples[name]:
            merged = torch.cat(samples[name], dim=0)
            ref_val = float(torch.quantile(merged, percentile / 100.0).item())
        else:
            ref_val = max_abs[name]
        ref_val = max(ref_val, 1e-6)
        if mode == "power2_layer_wise":
            shift_k, scale = nearest_power_of_two_ceil(ref_val)
        else:
            shift_k, scale = nearest_power_of_two_ceil(ref_val)
            scale = ref_val
        result[name] = {"absmax": max_abs[name], "scale": float(scale), "shift_k": int(shift_k)}
    return result
