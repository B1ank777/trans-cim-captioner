from __future__ import annotations

"""Generate 2D (Layer Depth x Module Group) sensitivity sweep specs programmatically."""

from typing import Dict, List

from ..hardware.specs import HardwareSpec


def build_module_layer_sensitivity_specs(
    base_ideal_spec: HardwareSpec,
    *,
    perturbation: Dict[str, object],
    num_enc_layers: int = 12,
    num_dec_layers: int = 6,
) -> List[HardwareSpec]:
    """Create one targeted HardwareSpec per (layer, module_group) cell for 2D sensitivity heatmaps."""
    specs: List[HardwareSpec] = []

    def _make(name: str, pattern: str) -> HardwareSpec:
        data = base_ideal_spec.to_dict()
        data["name"] = name
        data["scope"] = "custom_regex"
        data["scope_patterns"] = [pattern]
        data.update(perturbation)
        return HardwareSpec.from_dict(data)

    specs.append(_make("enc_patch_embed", r"^encoder\.patch_embed$"))
    for i in range(num_enc_layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            specs.append(_make(f"enc_L{i:02d}_attn_{proj}", rf"^encoder\.blocks\.{i}\.attn\.{proj}$"))
        for fc in ("fc1", "fc2"):
            specs.append(_make(f"enc_L{i:02d}_ffn_{fc}", rf"^encoder\.blocks\.{i}\.ffn\.{fc}$"))

    for i in range(num_dec_layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            specs.append(_make(f"dec_L{i:02d}_self_{proj}", rf"^decoder\.layers\.{i}\.self_attn\.{proj}$"))
            specs.append(_make(f"dec_L{i:02d}_cross_{proj}", rf"^decoder\.layers\.{i}\.cross_attn\.{proj}$"))
        for fc in ("fc1", "fc2"):
            specs.append(_make(f"dec_L{i:02d}_ffn_{fc}", rf"^decoder\.layers\.{i}\.ffn\.{fc}$"))

    specs.append(_make("dec_lm_head", r"^decoder\.output_proj$"))
    return specs
