from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from trans_cim.hardware.fpga_export import XCZU5EVFixedPointConfig, export_golden_vectors
from trans_cim.models.factory import ModelConfig, build_captioner_from_config


def _parse_signed_hex(path: Path, bits: int) -> np.ndarray:
    sign_bit = 1 << (bits - 1)
    mod = 1 << bits
    vals = []
    for line in path.read_text(encoding="utf-8").splitlines():
        v = int(line.strip(), 16)
        if v >= sign_bit:
            v -= mod
        vals.append(v)
    return np.asarray(vals, dtype=np.int16 if bits == 16 else np.int8)


def test_xczu5ev_bram_budget_invariant() -> None:
    # XCZU5EV has 5.1 Mb = 652,800 bytes BRAM (no URAM)
    bram_bytes = 640 * 1024
    self_kv_int8_bytes = 6 * 2 * 30 * 384 * 1
    cross_kv_1layer_int8_bytes = 2 * 197 * 384 * 1
    assert self_kv_int8_bytes + cross_kv_1layer_int8_bytes < bram_bytes * 0.50


def test_golden_vector_export_hex_matches_npy(tmp_path: Path) -> None:
    torch.manual_seed(5)
    mini_cfg = ModelConfig(
        name="mini_fpga",
        encoder={
            "img_size": 32,
            "patch_size": 16,
            "d_model": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "pretrained": False,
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
    model = build_captioner_from_config(mini_cfg, override_pretrained=False)
    images = torch.randn(1, 3, 32, 32)
    captions = torch.tensor([[1, 5, 10, 2]], dtype=torch.long)

    out_dir = tmp_path / "golden"
    manifest = export_golden_vectors(
        model,
        images,
        captions,
        out_dir,
        layer_names=["encoder.patch_embed", "decoder.output_proj"],
        dac_scales={"encoder.patch_embed": {"shift_k": 2, "scale": 4.0}},
        fp_cfg=XCZU5EVFixedPointConfig(),
    )
    assert manifest["target_board"] == "ALINX_AXU5EVB_P"
    assert (out_dir / "golden_manifest.json").exists()
    loaded_manifest = json.loads((out_dir / "golden_manifest.json").read_text(encoding="utf-8"))
    assert loaded_manifest["layers"][0]["shift_k"] == 2

    in_npy = np.load(out_dir / "encoder_patch_embed" / "input_int16.npy").reshape(-1)
    in_hex = _parse_signed_hex(out_dir / "encoder_patch_embed" / "input_int16.hex", bits=16)
    assert np.array_equal(in_npy, in_hex)

    w_npy = np.load(out_dir / "decoder_output_proj" / "weight_int8.npy").reshape(-1)
    w_hex = _parse_signed_hex(out_dir / "decoder_output_proj" / "weight_int8.hex", bits=8)
    assert np.array_equal(w_npy, w_hex)
