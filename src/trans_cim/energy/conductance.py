from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch.nn as nn

from ..hardware.crosssim_mapper import mapped_analog_layers
from ..hardware.dac_scaling import AdaptiveDACLinear
from ..hardware.specs import layer_module_group


@dataclass
class ExtractedTile:
    """Physical conductance and resistance representation of one CrossSim crossbar tile."""

    tile_id: str
    layer_name: str
    group: str
    polarity: str  # "pos", "neg", or "offset"
    core_row: int
    core_col: int
    out_features: int
    in_features: int
    g_physical: np.ndarray  # [out, in] in Siemens
    r_physical: np.ndarray  # [out, in] in Ohms

    @property
    def conductance_by_input(self) -> np.ndarray:
        """Sum of conductances along output columns for each input row: shape [in_features]."""
        return self.g_physical.sum(axis=0)


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "get"):
        return np.asarray(arr.get(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def raw_matrix_to_physical_conductance(g_raw: np.ndarray, r_on: float, r_off: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert normalized CrossSim matrix in [0, 1] to physical conductance (S) and resistance (Ohm)."""
    g_on = 1.0 / float(r_on)
    g_off = 1.0 / float(r_off)
    g_phys = np.clip(g_raw, 0.0, 1.0) * (g_on - g_off) + g_off
    r_phys = 1.0 / np.maximum(g_phys, 1e-30)
    return g_phys, r_phys


def extract_model_tiles(model: nn.Module) -> List[ExtractedTile]:
    """Extract all physical CrossSim tiles from a mapped ViTCaptioner (supports BALANCED & OFFSET)."""
    tiles: List[ExtractedTile] = []

    for layer_name, mod in mapped_analog_layers(model):
        analog = mod.analog_linear if isinstance(mod, AdaptiveDACLinear) else mod
        wrapper = analog.core.core
        params = analog.params
        r_on = float(params.xbar.device.Rmin)
        r_off = float(params.xbar.device.Rmax)
        group = layer_module_group(layer_name)

        for r_idx, row_cores in enumerate(wrapper.cores):
            for c_idx, tile_core in enumerate(row_cores):
                if hasattr(tile_core, "core_pos") and hasattr(tile_core, "core_neg"):
                    pairs = [("pos", tile_core.core_pos.matrix), ("neg", tile_core.core_neg.matrix)]
                else:
                    pairs = [("offset", tile_core.core.matrix)]

                for pol, raw_mat in pairs:
                    g_raw = _to_numpy(raw_mat)
                    g_phys, r_phys = raw_matrix_to_physical_conductance(g_raw, r_on, r_off)
                    out_f, in_f = g_phys.shape
                    tiles.append(
                        ExtractedTile(
                            tile_id=f"{layer_name}__r{r_idx}c{c_idx}_{pol}",
                            layer_name=layer_name,
                            group=group,
                            polarity=pol,
                            core_row=r_idx,
                            core_col=c_idx,
                            out_features=int(out_f),
                            in_features=int(in_f),
                            g_physical=g_phys,
                            r_physical=r_phys,
                        )
                    )
    return tiles
