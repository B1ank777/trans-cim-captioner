from __future__ import annotations

"""Lightweight Noise-Aware Fine-Tuning (NAFT) with straight-through conductance-scale noise."""

import contextlib
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


@contextlib.contextmanager
def inject_ste_weight_noise(
    model: nn.Module,
    *,
    layer_names: Iterable[str],
    noise_std: float,
    cell_bits: int = 0,
):
    """Temporarily perturb weights (normalized by per-layer max abs) with STE during forward pass."""
    modules = dict(model.named_modules())
    handles = []

    def _make_pre_hook(std: float, bits: int):
        def _pre_hook(mod: nn.Linear, inputs):
            w = mod.weight
            scale = w.detach().abs().amax().clamp_min(1e-12)
            w_norm = w / scale
            if bits > 0:
                levels = float((1 << (bits - 1)) - 1)
                w_q = torch.round(w_norm.clamp(-1.0, 1.0) * levels) / levels
                w_norm = w_norm + (w_q - w_norm).detach()
            if std > 0.0:
                noise = torch.randn_like(w_norm) * std
                w_norm = w_norm + noise.detach()
            mod._naft_orig_weight = mod.weight
            mod._parameters["weight"] = w_norm * scale
            return inputs

        return _pre_hook

    def _post_hook(mod: nn.Linear, _inputs, output):
        if hasattr(mod, "_naft_orig_weight"):
            mod._parameters["weight"] = mod._naft_orig_weight
            delattr(mod, "_naft_orig_weight")
        return output

    for name in layer_names:
        mod = modules[name]
        if not isinstance(mod, nn.Linear):
            continue
        handles.append(mod.register_forward_pre_hook(_make_pre_hook(noise_std, cell_bits)))
        handles.append(mod.register_forward_hook(_post_hook))

    try:
        yield
    finally:
        for h in handles:
            h.remove()
