from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

from .captioner import ViTCaptioner
from .decoder import HardwareFriendlyDecoder
from .vit_encoder import ViTSmallEncoder


@dataclass
class ModelConfig:
    name: str = "vit_small_dec6"
    encoder: Dict[str, Any] = field(
        default_factory=lambda: {
            "timm_name": "vit_small_patch16_224",
            "pretrained": False,
            "img_size": 224,
            "patch_size": 16,
            "d_model": 384,
            "num_layers": 12,
            "num_heads": 6,
            "ffn_dim": 1536,
            "dropout": 0.1,
            "freeze_backbone": True,
        }
    )
    decoder: Dict[str, Any] = field(
        default_factory=lambda: {
            "d_model": 384,
            "num_layers": 6,
            "num_heads": 6,
            "ffn_dim": 1536,
            "dropout": 0.1,
            "activation": "relu",
            "norm_first": True,
            "max_len": 30,
        }
    )
    vocab: Dict[str, Any] = field(
        default_factory=lambda: {
            "vocab_size": 8192,
            "min_freq": 5,
            "pad_id": 0,
            "bos_id": 1,
            "eos_id": 2,
            "unk_id": 3,
        }
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "encoder": dict(self.encoder),
            "decoder": dict(self.decoder),
            "vocab": dict(self.vocab),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        return cls(
            name=str(data.get("name", "vit_small_dec6")),
            encoder=dict(data["encoder"]),
            decoder=dict(data["decoder"]),
            vocab=dict(data["vocab"]),
        )


def load_model_config(path: Path) -> ModelConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ModelConfig.from_dict(raw)


def build_captioner_from_config(
    cfg: ModelConfig,
    *,
    override_pretrained: bool | None = None,
) -> ViTCaptioner:
    enc_cfg = dict(cfg.encoder)
    if override_pretrained is not None:
        enc_cfg["pretrained"] = bool(override_pretrained)

    encoder = ViTSmallEncoder(
        img_size=int(enc_cfg.get("img_size", 224)),
        patch_size=int(enc_cfg.get("patch_size", 16)),
        d_model=int(enc_cfg.get("d_model", 384)),
        num_layers=int(enc_cfg.get("num_layers", 12)),
        num_heads=int(enc_cfg.get("num_heads", 6)),
        ffn_dim=int(enc_cfg.get("ffn_dim", 1536)),
        dropout=float(enc_cfg.get("dropout", 0.1)),
        pretrained=bool(enc_cfg.get("pretrained", False)),
        timm_name=str(enc_cfg.get("timm_name", "vit_small_patch16_224")),
        freeze_backbone=bool(enc_cfg.get("freeze_backbone", True)),
    )
    dec_cfg = cfg.decoder
    vocab_cfg = cfg.vocab
    decoder = HardwareFriendlyDecoder(
        vocab_size=int(vocab_cfg.get("vocab_size", 8192)),
        d_model=int(dec_cfg.get("d_model", 384)),
        num_layers=int(dec_cfg.get("num_layers", 6)),
        num_heads=int(dec_cfg.get("num_heads", 6)),
        ffn_dim=int(dec_cfg.get("ffn_dim", 1536)),
        dropout=float(dec_cfg.get("dropout", 0.1)),
        activation=str(dec_cfg.get("activation", "relu")),
        norm_first=bool(dec_cfg.get("norm_first", True)),
        max_len=int(dec_cfg.get("max_len", 30)),
        pad_id=int(vocab_cfg.get("pad_id", 0)),
    )
    return ViTCaptioner(encoder=encoder, decoder=decoder)
