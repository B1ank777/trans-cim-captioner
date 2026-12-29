from __future__ import annotations

import timm
import torch
import torch.nn as nn

from trans_cim.models.vit_encoder import ViTSmallEncoder


def test_patch_embed_linear_matches_conv2d() -> None:
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 384, kernel_size=16, stride=16, bias=True)
    enc = ViTSmallEncoder(pretrained=False, dropout=0.0)
    with torch.no_grad():
        enc.patch_embed.weight.copy_(conv.weight.reshape(384, 768))
        enc.patch_embed.bias.copy_(conv.bias)

    x = torch.randn(2, 3, 224, 224)
    y_conv = conv(x).flatten(2).transpose(1, 2)
    y_lin = enc.patch_embed(enc.patchify(x))

    max_diff = (y_conv - y_lin).abs().max().item()
    assert max_diff < 1e-5, f"PatchEmbed Linear vs Conv2d mismatch: {max_diff}"


def test_vit_small_encoder_matches_timm_exact() -> None:
    torch.manual_seed(42)
    timm_vit = timm.create_model("vit_small_patch16_224", pretrained=False)
    timm_vit.eval()

    enc = ViTSmallEncoder(pretrained=False, dropout=0.0)
    enc.load_from_timm_model(timm_vit)
    enc.eval()

    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = timm_vit.forward_features(images)
        out = enc(images)

    assert out.shape == (2, 197, 384)
    max_diff = (ref - out).abs().max().item()
    assert max_diff < 1e-5, f"ViTSmallEncoder vs timm forward_features mismatch: {max_diff}"
