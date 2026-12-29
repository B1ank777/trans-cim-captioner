from __future__ import annotations

import torch

from trans_cim.models.captioner import ViTCaptioner
from trans_cim.models.decoder import HardwareFriendlyDecoder
from trans_cim.models.vit_encoder import ViTSmallEncoder


def _build_mini_captioner() -> ViTCaptioner:
    enc = ViTSmallEncoder(
        img_size=32,
        patch_size=16,
        d_model=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        dropout=0.0,
        pretrained=False,
    )
    dec = HardwareFriendlyDecoder(
        vocab_size=128,
        d_model=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        dropout=0.0,
        activation="relu",
        norm_first=True,
        max_len=16,
        pad_id=0,
    )
    model = ViTCaptioner(enc, dec)
    model.eval()
    return model


def test_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(7)
    model = _build_mini_captioner()
    images = torch.randn(2, 3, 32, 32)
    tokens = torch.tensor([[1, 12, 45, 9, 23, 8], [1, 7, 31, 64, 5, 19]], dtype=torch.long)

    with torch.no_grad():
        memory = model.encode_images(images)
        full_logits, _ = model.decoder(tokens, memory=memory, tgt_key_padding_mask=None, use_cache=False)

        step_logits = []
        past_kv = None
        for t in range(tokens.size(1)):
            tok_t = tokens[:, t : t + 1]
            out_t, past_kv = model.decoder(
                tok_t,
                memory=memory if past_kv is None else None,
                tgt_key_padding_mask=None,
                past_key_values=past_kv,
                use_cache=True,
            )
            step_logits.append(out_t)
        cached_logits = torch.cat(step_logits, dim=1)

    mae = (full_logits - cached_logits).abs().mean().item()
    max_err = (full_logits - cached_logits).abs().max().item()
    assert mae < 1e-5, f"KV Cache MAE too large: {mae}"
    assert max_err < 1e-4, f"KV Cache max error too large: {max_err}"


def test_greedy_and_beam_generation_with_kv_cache() -> None:
    torch.manual_seed(11)
    model = _build_mini_captioner()
    images = torch.randn(2, 3, 32, 32)

    seq_cached = model.generate_greedy(images=images, bos_id=1, eos_id=2, max_len=10, use_cache=True)
    seq_nocache = model.generate_greedy(images=images, bos_id=1, eos_id=2, max_len=10, use_cache=False)
    assert torch.equal(seq_cached, seq_nocache), "KV Cache greedy tokens differ from no-cache greedy!"

    beam_seq = model.generate_beam(images=images, bos_id=1, eos_id=2, beam_size=3, max_len=10)
    assert beam_seq.shape[0] == 2
    assert beam_seq.shape[1] <= 10
    assert (beam_seq[:, 0] == 1).all()
