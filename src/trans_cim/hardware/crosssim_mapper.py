from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .dac_scaling import AdaptiveDACLinear
from .specs import HardwareSpec, LayerPolicy, match_scope


MEASURED_DEVICE_MODELS = {"RRAMWan", "RRAMMilo", "PCMJoshi", "SONOS"}


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def build_crosssim_params(policy: LayerPolicy):
    """Build CrossSimParameters from a validated LayerPolicy."""
    from simulator import CrossSimParameters

    policy.validate()
    params = CrossSimParameters()

    adc_enable = policy.adc_bits > 0
    dac_enable = policy.dac_bits > 0
    adc_model = policy.adc_model if (adc_enable and policy.adc_model != "IdealADC") else ("QuantizerADC" if adc_enable else "IdealADC")
    dac_model = policy.dac_model if (dac_enable and policy.dac_model != "IdealDAC") else ("QuantizerDAC" if dac_enable else "IdealDAC")

    # Measured device models (RRAMWan, RRAMMilo, etc.) define conductance-dependent error internally
    is_measured_write = policy.write_noise_model in MEASURED_DEVICE_MODELS
    prog_enable = is_measured_write or (policy.write_noise_std > 0.0)

    cfg = {
        "core.style": policy.core_style,
        "core.rows_max": int(policy.tile_rows),
        "core.cols_max": int(policy.tile_cols),
        "core.output_dtype": "FLOAT32",
        "simulation.useGPU": bool(policy.use_gpu),
        "xbar.device.Rmin": float(policy.rmin),
        "xbar.device.Rmax": float(policy.rmax),
        "xbar.device.Vread": float(policy.vread),
        "xbar.device.cell_bits": int(policy.cell_bits),
        "xbar.adc.mvm.model": adc_model,
        "xbar.adc.vmm.model": adc_model,
        "xbar.adc.mvm.bits": int(policy.adc_bits),
        "xbar.adc.vmm.bits": int(policy.adc_bits),
        "xbar.adc.mvm.adc_range_option": "MAX",
        "xbar.adc.vmm.adc_range_option": "MAX",
        "xbar.dac.mvm.model": dac_model,
        "xbar.dac.vmm.model": dac_model,
        "xbar.dac.mvm.bits": int(policy.dac_bits),
        "xbar.dac.vmm.bits": int(policy.dac_bits),
        "xbar.device.read_noise.enable": policy.read_noise_std > 0.0,
        "xbar.device.read_noise.model": policy.read_noise_model,
        "xbar.device.read_noise.magnitude": float(policy.read_noise_std),
        "xbar.device.programming_error.enable": prog_enable,
        "xbar.device.programming_error.model": policy.write_noise_model,
        "xbar.device.programming_error.magnitude": float(policy.write_noise_std),
        "xbar.device.drift_error.enable": bool(policy.drift_enable),
        "xbar.device.drift_error.model": policy.drift_model,
        "xbar.device.nonlinear_IV.enable": bool(policy.nonlinear_iv_enable),
        "xbar.array.parasitics.enable": bool(policy.parasitics_enable and (policy.rp_row > 0 or policy.rp_col > 0)),
        "xbar.array.parasitics.Rp_row": float(policy.rp_row),
        "xbar.array.parasitics.Rp_col": float(policy.rp_col),
    }
    if policy.nonlinear_iv_enable and is_measured_write:
        cfg["xbar.device.nonlinear_IV.model"] = policy.write_noise_model

    params.update(cfg)
    return params


def map_model_to_crosssim(
    digital_model: nn.Module,
    spec: HardwareSpec,
    *,
    dac_scales: Optional[Dict[str, Dict[str, float | int]]] = None,
) -> Tuple[nn.Module, List[str]]:
    """Deep-copy `digital_model` and replace scoped `nn.Linear` layers with CrossSim `AnalogLinear`.

    Supports per-layer mixed-precision policies via `spec.layer_overrides` and
    first-class Adaptive DAC range scaling via `AdaptiveDACLinear`.
    """
    if spec.backend == "digital":
        return copy.deepcopy(digital_model), []
    if spec.backend != "crosssim":
        raise ValueError(f"Unsupported backend: {spec.backend}")

    from simulator.algorithms.dnn.torch import from_torch

    mapped = copy.deepcopy(digital_model)
    target_layers: List[Tuple[str, nn.Linear]] = [
        (name, mod)
        for name, mod in mapped.named_modules()
        if isinstance(mod, nn.Linear) and match_scope(name, spec.scope, spec.scope_patterns)
    ]

    mapped_names: List[str] = []
    for layer_name, linear_mod in target_layers:
        policy = spec.policy_for_layer(layer_name)
        params = build_crosssim_params(policy)
        analog_mod = from_torch(linear_mod, params, bias_rows=policy.bias_rows)

        if policy.dac_range_mode != "fixed":
            scale_val = 1.0
            shift_k = 0
            if policy.dac_range_mode in {"power2_layer_wise", "absmax_layer_wise"}:
                if dac_scales is None or layer_name not in dac_scales:
                    raise ValueError(
                        f"dac_range_mode='{policy.dac_range_mode}' requires calibrated scale for '{layer_name}'"
                    )
                scale_val = float(dac_scales[layer_name]["scale"])
                shift_k = int(dac_scales[layer_name].get("shift_k", 0))
            analog_mod = AdaptiveDACLinear(
                analog_mod,
                mode=policy.dac_range_mode,
                scale=scale_val,
                shift_k=shift_k,
            )

        _set_submodule(mapped, layer_name, analog_mod)
        mapped_names.append(layer_name)

    return mapped, mapped_names


def is_crosssim_analog_linear(module: nn.Module) -> bool:
    if isinstance(module, AdaptiveDACLinear):
        module = module.analog_linear
    return hasattr(module, "core") and hasattr(module.core, "core") and hasattr(module.core.core, "cores")


def mapped_analog_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return all top-level mapped AnalogLinear (or AdaptiveDACLinear) layers without duplicates."""
    found: List[Tuple[str, nn.Module]] = []
    skip_prefixes: List[str] = []
    for name, mod in model.named_modules():
        if any(name.startswith(pref) for pref in skip_prefixes):
            continue
        if isinstance(mod, AdaptiveDACLinear) and is_crosssim_analog_linear(mod):
            found.append((name, mod))
            skip_prefixes.append(name + ".")
        elif is_crosssim_analog_linear(mod):
            found.append((name, mod))
    return found


def synchronize_crosssim_model(model: nn.Module) -> None:
    """Synchronize CrossSim internal crossbar conductance arrays after state_dict reload."""
    from simulator.algorithms.dnn.torch import synchronize

    synchronize(model)
