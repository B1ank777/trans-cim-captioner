from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml


VALID_SCOPES = {
    "full_transformer",
    "encoder_only",
    "decoder_only",
    "decoder_blocks_only",
    "lm_head_only",
    "custom_regex",
}

VALID_DAC_RANGE_MODES = {
    "fixed",
    "power2_layer_wise",
    "absmax_layer_wise",
    "batch_wise",
}


@dataclass
class LayerPolicy:
    """Resolved hardware parameters for a single mapped nn.Linear layer."""

    tile_rows: int = 128
    tile_cols: int = 128
    core_style: str = "BALANCED"
    bias_rows: int = 0
    rmin: float = 1.0e3
    rmax: float = 1.0e5
    vread: float = 0.1
    cell_bits: int = 0
    adc_bits: int = 0
    adc_model: str = "IdealADC"
    dac_bits: int = 0
    dac_model: str = "IdealDAC"
    dac_range_mode: str = "fixed"
    write_noise_model: str = "NormalIndependentDevice"
    write_noise_std: float = 0.0
    read_noise_model: str = "NormalProportionalDevice"
    read_noise_std: float = 0.0
    drift_enable: bool = False
    drift_model: str = "IdealDevice"
    nonlinear_iv_enable: bool = False
    parasitics_enable: bool = False
    rp_row: float = 0.0
    rp_col: float = 0.0
    use_gpu: bool = False

    def validate(self) -> None:
        if self.tile_rows <= 0 or self.tile_cols <= 0:
            raise ValueError("tile_rows and tile_cols must be positive")
        if self.rmin <= 0 or self.rmax <= self.rmin:
            raise ValueError(f"Invalid Rmin/Rmax: {self.rmin}/{self.rmax}")
        if self.dac_range_mode not in VALID_DAC_RANGE_MODES:
            raise ValueError(f"Unsupported dac_range_mode: {self.dac_range_mode}")
        if self.adc_bits < 0 or self.dac_bits < 0 or self.cell_bits < 0:
            raise ValueError("Bit widths must be non-negative")
        if self.write_noise_std < 0 or self.read_noise_std < 0:
            raise ValueError("Noise std must be non-negative")
        if self.rp_row < 0 or self.rp_col < 0:
            raise ValueError("Parasitic wire resistances must be non-negative")


@dataclass
class HardwareSpec:
    """Top-level hardware mapping specification with optional per-layer mixed-precision overrides."""

    name: str = "crosssim_ideal"
    backend: str = "crosssim"  # "digital" or "crosssim"
    scope: str = "full_transformer"
    scope_patterns: List[str] = field(default_factory=list)
    tile_rows: int = 128
    tile_cols: int = 128
    core_style: str = "BALANCED"
    bias_rows: int = 0
    rmin: float = 1.0e3
    rmax: float = 1.0e5
    vread: float = 0.1
    cell_bits: int = 0
    adc_bits: int = 0
    adc_model: str = "IdealADC"
    dac_bits: int = 0
    dac_model: str = "IdealDAC"
    dac_range_mode: str = "fixed"
    write_noise_model: str = "NormalIndependentDevice"
    write_noise_std: float = 0.0
    read_noise_model: str = "NormalProportionalDevice"
    read_noise_std: float = 0.0
    drift_enable: bool = False
    drift_model: str = "IdealDevice"
    nonlinear_iv_enable: bool = False
    parasitics_enable: bool = False
    rp_row: float = 0.0
    rp_col: float = 0.0
    use_gpu: bool = False
    # List of {"pattern": regex, "overrides": {field: value}} applied in order for mixed-precision
    layer_overrides: List[Dict[str, Any]] = field(default_factory=list)

    def base_policy(self) -> LayerPolicy:
        policy = LayerPolicy(
            tile_rows=int(self.tile_rows),
            tile_cols=int(self.tile_cols),
            core_style=str(self.core_style),
            bias_rows=int(self.bias_rows),
            rmin=float(self.rmin),
            rmax=float(self.rmax),
            vread=float(self.vread),
            cell_bits=int(self.cell_bits),
            adc_bits=int(self.adc_bits),
            adc_model=str(self.adc_model),
            dac_bits=int(self.dac_bits),
            dac_model=str(self.dac_model),
            dac_range_mode=str(self.dac_range_mode),
            write_noise_model=str(self.write_noise_model),
            write_noise_std=float(self.write_noise_std),
            read_noise_model=str(self.read_noise_model),
            read_noise_std=float(self.read_noise_std),
            drift_enable=bool(self.drift_enable),
            drift_model=str(self.drift_model),
            nonlinear_iv_enable=bool(self.nonlinear_iv_enable),
            parasitics_enable=bool(self.parasitics_enable),
            rp_row=float(self.rp_row),
            rp_col=float(self.rp_col),
            use_gpu=bool(self.use_gpu),
        )
        policy.validate()
        return policy

    def policy_for_layer(self, layer_name: str) -> LayerPolicy:
        data = asdict(self.base_policy())
        for rule in self.layer_overrides:
            pattern = str(rule["pattern"])
            if re.search(pattern, layer_name):
                for key, value in rule.get("overrides", {}).items():
                    if key not in data:
                        raise KeyError(f"Unknown LayerPolicy override key: {key}")
                    data[key] = value
        policy = LayerPolicy(**data)
        policy.validate()
        return policy

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareSpec":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        spec = cls(**filtered)
        if spec.scope not in VALID_SCOPES:
            raise ValueError(f"Unsupported scope: {spec.scope}")
        spec.base_policy().validate()
        return spec


def load_hardware_spec(path: Path) -> HardwareSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return HardwareSpec.from_dict(raw)


def match_scope(
    layer_name: str,
    scope: str,
    scope_patterns: Optional[Sequence[str]] = None,
) -> bool:
    """Determine whether a named nn.Linear falls inside the requested mapping scope."""
    if scope == "full_transformer":
        return layer_name.startswith("encoder.") or layer_name.startswith("decoder.")
    if scope == "encoder_only":
        return layer_name.startswith("encoder.")
    if scope == "decoder_only":
        return layer_name.startswith("decoder.")
    if scope == "decoder_blocks_only":
        return layer_name.startswith("decoder.layers.")
    if scope == "lm_head_only":
        return layer_name == "decoder.output_proj"
    if scope == "custom_regex":
        if not scope_patterns:
            raise ValueError("scope='custom_regex' requires non-empty scope_patterns")
        return any(re.search(pat, layer_name) is not None for pat in scope_patterns)
    raise ValueError(f"Unknown scope: {scope}")


def layer_module_group(layer_name: str) -> str:
    """Group mapped layer names for paper tables and 2D sensitivity heatmaps."""
    if layer_name == "encoder.patch_embed":
        return "enc_patch_embed"
    if layer_name == "decoder.output_proj":
        return "lm_head"
    if layer_name.startswith("encoder.blocks."):
        if ".attn." in layer_name:
            return "enc_self_attn"
        if ".ffn." in layer_name:
            return "enc_ffn"
    if layer_name.startswith("decoder.layers."):
        if ".self_attn." in layer_name:
            return "dec_self_attn"
        if ".cross_attn." in layer_name:
            return "dec_cross_attn"
        if ".ffn." in layer_name:
            return "dec_ffn"
    return "other"
