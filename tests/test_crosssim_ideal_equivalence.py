from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from trans_cim.data.vocab import FixedSizeWordVocab
from trans_cim.eval.numerical import compare_logits
from trans_cim.hardware.checkpoint import load_captioner_checkpoint, save_captioner_checkpoint
from trans_cim.hardware.crosssim_mapper import map_model_to_crosssim, mapped_analog_layers
from trans_cim.hardware.specs import HardwareSpec
from trans_cim.models.captioner import ViTCaptioner
from trans_cim.models.decoder import HardwareFriendlyDecoder
from trans_cim.models.factory import ModelConfig, build_captioner_from_config, load_model_config
from trans_cim.models.vit_encoder import ViTSmallEncoder


def test_full_vit_small_dec6_134_layers_and_tile_alignment() -> None:
    cfg = load_model_config(Path("configs/models/vit_small_dec6.yaml"))
    model = build_captioner_from_config(cfg, override_pretrained=False)
    counts = model.count_static_linears()
    assert counts == {"encoder": 73, "decoder_blocks": 60, "lm_head": 1, "total": 134}

    # Verify 100% tile alignment with 64x64 and 128x128 crossbars
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            assert mod.in_features % 64 == 0 and mod.in_features % 128 == 0, f"{name} in_features={mod.in_features}"
            assert mod.out_features % 64 == 0 and mod.out_features % 128 == 0, f"{name} out_features={mod.out_features}"

    # Verify exact >>3 scaling (1 / sqrt(64) = 0.125)
    assert model.encoder.blocks[0].attn.scale == 0.125
    assert model.decoder.layers[0].self_attn.scale == 0.125


def test_crosssim_ideal_mapping_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(123)
    mini_cfg = ModelConfig(
        name="mini_test",
        encoder={
            "img_size": 32,
            "patch_size": 16,
            "d_model": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "pretrained": False,
            "freeze_backbone": False,
        },
        decoder={
            "d_model": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "activation": "relu",
            "norm_first": True,
            "max_len": 12,
        },
        vocab={"vocab_size": 64, "min_freq": 1, "pad_id": 0, "bos_id": 1, "eos_id": 2, "unk_id": 3},
    )
    digital = build_captioner_from_config(mini_cfg, override_pretrained=False)
    digital.eval()

    spec = HardwareSpec(
        name="ideal_full",
        backend="crosssim",
        scope="full_transformer",
        tile_rows=64,
        tile_cols=64,
        adc_bits=0,
        dac_bits=0,
    )
    mapped, mapped_names = map_model_to_crosssim(digital, spec)
    mapped.eval()
    assert len(mapped_names) == digital.count_static_linears()["total"]
    assert len(mapped_analog_layers(mapped)) == len(mapped_names)

    images = torch.randn(2, 3, 32, 32)
    captions = torch.tensor([[1, 5, 9, 12, 2], [1, 8, 4, 2, 0]], dtype=torch.long)
    diff = compare_logits(digital, mapped, [(images, captions)], device=torch.device("cpu"))
    assert diff["logit_mae"] < 1e-5, f"Ideal CrossSim logit MAE too high: {diff['logit_mae']}"
    assert diff["encoder_memory_cosine"] > 0.999999

    # Test unified checkpoint save/reload with CrossSim core synchronization
    vocab = FixedSizeWordVocab(target_size=64, min_freq=1).build(["a cat on a mat"])
    ckpt_path = tmp_path / "mapped_ideal.pt"
    save_captioner_checkpoint(
        ckpt_path,
        model=mapped,
        model_config=mini_cfg,
        vocab=vocab,
        hardware_spec=spec,
    )
    reloaded, payload = load_captioner_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert payload["schema_version"] == "transcim_v1"
    diff_reload = compare_logits(digital, reloaded, [(images, captions)], device=torch.device("cpu"))
    assert diff_reload["logit_mae"] < 1e-5
