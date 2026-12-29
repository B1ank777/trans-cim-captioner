from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..data.vocab import FixedSizeWordVocab
from ..models.factory import ModelConfig, build_captioner_from_config
from .crosssim_mapper import map_model_to_crosssim, synchronize_crosssim_model
from .specs import HardwareSpec

CHECKPOINT_SCHEMA_VERSION = "transcim_v1"


def save_captioner_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    model_config: ModelConfig,
    vocab: FixedSizeWordVocab,
    hardware_spec: Optional[HardwareSpec] = None,
    dac_scales: Optional[Dict[str, Dict[str, float | int]]] = None,
    epoch: Optional[int] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a unified, self-describing checkpoint (digital or CrossSim mapped)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "kind": "digital" if (hardware_spec is None or hardware_spec.backend == "digital") else "crosssim",
        "model_config": model_config.to_dict(),
        "vocab": vocab.to_dict(),
        "hardware_spec": None if hardware_spec is None else hardware_spec.to_dict(),
        "dac_scales": dac_scales,
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "metadata": dict(extra_metadata or {}),
    }
    torch.save(payload, path)


def load_captioner_checkpoint(
    path: Path,
    *,
    device: torch.device,
    override_use_gpu: Optional[bool] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a unified `transcim_v1` checkpoint, rebuilding CrossSim cores & synchronizing automatically."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    version = payload.get("schema_version")
    if version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version: {version!r}")

    model_cfg = ModelConfig.from_dict(payload["model_config"])
    model = build_captioner_from_config(model_cfg, override_pretrained=False)

    kind = payload.get("kind", "digital")
    if kind == "digital":
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, payload

    hw_dict = dict(payload["hardware_spec"])
    if override_use_gpu is not None:
        hw_dict["use_gpu"] = bool(override_use_gpu)
    else:
        hw_dict["use_gpu"] = bool(device.type == "cuda" and hw_dict.get("use_gpu", False))

    spec = HardwareSpec.from_dict(hw_dict)
    dac_scales = payload.get("dac_scales")
    model.to(device)
    mapped_model, _ = map_model_to_crosssim(model, spec, dac_scales=dac_scales)
    mapped_model.load_state_dict(payload["state_dict"])
    synchronize_crosssim_model(mapped_model)
    mapped_model.to(device)
    mapped_model.eval()
    return mapped_model, payload
