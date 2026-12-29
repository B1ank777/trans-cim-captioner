from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class XCZU5EVFixedPointConfig:
    """Fixed-point hardware contract targeting ALINX AXU5EVB-P (XCZU5EV).

    - Digital peripheral datapath: signed INT16 (fits DSP48E2 18x25 natively)
    - Crossbar surrogate weights & DDR4/BRAM KV Cache: signed INT8 (fits 640 KB BRAM budget)
    """

    activation_bits: int = 16
    activation_frac_bits: int = 11  # Q5.11 signed INT16 => range [-16.0, +15.9995]
    weight_bits: int = 8
    kv_cache_bits: int = 8


def quantize_int16_fixed(tensor: torch.Tensor, frac_bits: int = 11) -> np.ndarray:
    """Quantize floating tensor to signed INT16 fixed-point Q(16-frac_bits).(frac_bits)."""
    scale = float(1 << frac_bits)
    q = torch.round(tensor.detach().float() * scale).clamp(-32768, 32767)
    return q.to(torch.int16).cpu().numpy()


def quantize_int8_symmetric(tensor: torch.Tensor) -> tuple[np.ndarray, float]:
    """Symmetric signed INT8 quantization for weights or KV cache storage."""
    x = tensor.detach().float()
    max_abs = float(x.abs().amax().item()) if x.numel() > 0 else 0.0
    scale = max(max_abs / 127.0, 1e-12)
    q = torch.round(x / scale).clamp(-127, 127).to(torch.int8).cpu().numpy()
    return q, scale


def write_verilog_hex(array: np.ndarray, path: Path) -> None:
    """Write a 1D/ND integer array as two's-complement hex lines for Verilog `$readmemh`."""
    flat = array.reshape(-1)
    if array.dtype == np.int16:
        mask = 0xFFFF
        width = 4
    elif array.dtype == np.int8:
        mask = 0xFF
        width = 2
    else:
        raise ValueError(f"Unsupported dtype for Verilog hex export: {array.dtype}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for val in flat.tolist():
            f.write(f"{(int(val) & mask):0{width}x}\n")


@torch.no_grad()
def export_golden_vectors(
    model: nn.Module,
    images: torch.Tensor,
    captions: torch.Tensor,
    output_dir: Path,
    *,
    layer_names: Optional[Iterable[str]] = None,
    dac_scales: Optional[Dict[str, Dict[str, float | int]]] = None,
    fp_cfg: XCZU5EVFixedPointConfig = XCZU5EVFixedPointConfig(),
) -> Dict[str, object]:
    """Run one forward pass and export INT16 activation / INT8 weight Golden Vectors (.npy + .hex)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    modules = dict(model.named_modules())

    if layer_names is None:
        selected = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    else:
        selected = list(layer_names)

    captured: Dict[str, Dict[str, torch.Tensor]] = {}
    handles = []
    for name in selected:
        if name not in modules:
            raise KeyError(f"Golden export layer not found: {name}")

        def _make_hook(lname: str):
            def _hook(_mod, inputs, output):
                captured[lname] = {
                    "input": inputs[0].detach().cpu(),
                    "output": output.detach().cpu(),
                }
            return _hook

        handles.append(modules[name].register_forward_hook(_make_hook(name)))

    model.eval()
    try:
        logits = model(images, captions)
    finally:
        for h in handles:
            h.remove()

    manifest_layers: List[Dict[str, object]] = []
    for name in selected:
        safe = name.replace(".", "_")
        layer_dir = output_dir / safe
        layer_dir.mkdir(parents=True, exist_ok=True)

        in_q = quantize_int16_fixed(captured[name]["input"], frac_bits=fp_cfg.activation_frac_bits)
        out_q = quantize_int16_fixed(captured[name]["output"], frac_bits=fp_cfg.activation_frac_bits)
        np.save(layer_dir / "input_int16.npy", in_q)
        np.save(layer_dir / "output_int16.npy", out_q)
        write_verilog_hex(in_q, layer_dir / "input_int16.hex")
        write_verilog_hex(out_q, layer_dir / "output_int16.hex")

        entry: Dict[str, object] = {
            "layer": name,
            "input_shape": list(in_q.shape),
            "output_shape": list(out_q.shape),
            "shift_k": int(dac_scales[name]["shift_k"]) if (dac_scales and name in dac_scales) else 0,
        }

        mod = modules[name]
        if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor):
            w_q, w_scale = quantize_int8_symmetric(mod.weight)
            np.save(layer_dir / "weight_int8.npy", w_q)
            write_verilog_hex(w_q, layer_dir / "weight_int8.hex")
            entry["weight_shape"] = list(w_q.shape)
            entry["weight_int8_scale"] = w_scale

        manifest_layers.append(entry)

    manifest = {
        "target_board": "ALINX_AXU5EVB_P",
        "target_device": "xczu5ev-sfvc784-2-i",
        "fixed_point_config": asdict(fp_cfg),
        "logits_shape": list(logits.shape),
        "layers": manifest_layers,
    }
    (output_dir / "golden_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest
