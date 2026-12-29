from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import HardwareFriendlyDecoder, LayerKVCache
from .vit_encoder import ViTSmallEncoder


class ViTCaptioner(nn.Module):
    """End-to-end 100% homogeneous Transformer image captioner (ViT-Small + 6L Decoder)."""

    def __init__(
        self,
        encoder: ViTSmallEncoder,
        decoder: HardwareFriendlyDecoder,
    ) -> None:
        super().__init__()
        if encoder.d_model != decoder.d_model:
            raise ValueError(
                f"Encoder d_model ({encoder.d_model}) must match decoder d_model ({decoder.d_model})"
            )
        self.encoder = encoder
        self.decoder = decoder

    @property
    def pad_id(self) -> int:
        return self.decoder.pad_id

    @property
    def max_len(self) -> int:
        return self.decoder.max_len

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def decode_step(
        self,
        input_ids: torch.Tensor,
        memory: Optional[torch.Tensor],
        past_key_values: Optional[List[LayerKVCache]] = None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[LayerKVCache]]]:
        return self.decoder(
            input_ids=input_ids,
            memory=memory,
            tgt_key_padding_mask=None,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        memory = self.encode_images(images)
        logits, _ = self.decoder(input_ids=captions, memory=memory, use_cache=False)
        return logits

    def count_static_linears(self) -> Dict[str, int]:
        counts = {"encoder": 0, "decoder_blocks": 0, "lm_head": 0, "total": 0}
        for name, mod in self.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            counts["total"] += 1
            if name.startswith("encoder."):
                counts["encoder"] += 1
            elif name == "decoder.output_proj":
                counts["lm_head"] += 1
            elif name.startswith("decoder.layers."):
                counts["decoder_blocks"] += 1
        return counts

    @torch.no_grad()
    def generate_greedy(
        self,
        images: Optional[torch.Tensor] = None,
        *,
        memory: Optional[torch.Tensor] = None,
        bos_id: int = 1,
        eos_id: int = 2,
        max_len: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Batch greedy decoding with KV Cache (accepts either images or precomputed memory)."""
        self.eval()
        if memory is None:
            if images is None:
                raise ValueError("Either images or memory must be provided")
            memory = self.encode_images(images)

        bsz = memory.size(0)
        device = memory.device
        limit = int(max_len or self.max_len)
        if limit > self.max_len:
            raise ValueError(f"max_len ({limit}) exceeds model.max_len ({self.max_len})")

        tokens = torch.full((bsz, 1), bos_id, device=device, dtype=torch.long)
        finished = torch.zeros(bsz, device=device, dtype=torch.bool)
        past_kv: Optional[List[LayerKVCache]] = None

        for _ in range(limit - 1):
            step_input = tokens[:, -1:] if (use_cache and past_kv is not None) else tokens
            logits, past_kv = self.decoder(
                input_ids=step_input,
                memory=None if (use_cache and past_kv is not None) else memory,
                tgt_key_padding_mask=None,
                past_key_values=past_kv if use_cache else None,
                use_cache=use_cache,
            )
            next_ids = logits[:, -1, :].argmax(dim=-1)
            next_ids = torch.where(finished, torch.full_like(next_ids, eos_id), next_ids)
            tokens = torch.cat([tokens, next_ids[:, None]], dim=1)
            finished |= next_ids.eq(eos_id)
            if bool(finished.all()):
                break
        return tokens

    @torch.no_grad()
    def generate_beam(
        self,
        images: Optional[torch.Tensor] = None,
        *,
        memory: Optional[torch.Tensor] = None,
        bos_id: int = 1,
        eos_id: int = 2,
        beam_size: int = 3,
        max_len: Optional[int] = None,
        length_penalty: float = 0.6,
    ) -> torch.Tensor:
        """Beam search decoding with KV Cache (single-image or batched)."""
        self.eval()
        if memory is None:
            if images is None:
                raise ValueError("Either images or memory must be provided")
            memory = self.encode_images(images)

        bsz = memory.size(0)
        device = memory.device
        limit = int(max_len or self.max_len)
        results: List[torch.Tensor] = []

        for b in range(bsz):
            mem_b = memory[b : b + 1]  # [1, S, D]
            # First step: expand from 1 to beam_size
            bos = torch.full((1, 1), bos_id, device=device, dtype=torch.long)
            logits, past_kv = self.decoder(bos, memory=mem_b, use_cache=True)
            log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # [1, V]
            top_scores, top_ids = log_probs.topk(beam_size, dim=-1)  # [1, K]

            seqs = torch.cat([bos.expand(beam_size, 1), top_ids.transpose(0, 1)], dim=1)  # [K, 2]
            scores = top_scores.squeeze(0)  # [K]
            finished = seqs[:, -1].eq(eos_id)

            assert past_kv is not None
            beam_kv: List[LayerKVCache] = [
                (
                    sk.expand(beam_size, -1, -1, -1).contiguous(),
                    sv.expand(beam_size, -1, -1, -1).contiguous(),
                    ck.expand(beam_size, -1, -1, -1).contiguous() if ck is not None else None,
                    cv.expand(beam_size, -1, -1, -1).contiguous() if cv is not None else None,
                )
                for sk, sv, ck, cv in past_kv
            ]

            for _ in range(limit - 2):
                if bool(finished.all()):
                    break
                step_in = seqs[:, -1:]
                logits, next_kv = self.decoder(step_in, memory=None, past_key_values=beam_kv, use_cache=True)
                step_log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # [K, V]
                # Freeze finished beams on eos_id with 0 additional log-prob
                if bool(finished.any()):
                    step_log_probs[finished] = float("-inf")
                    step_log_probs[finished, eos_id] = 0.0

                cand_scores = scores[:, None] + step_log_probs  # [K, V]
                vocab_size = step_log_probs.size(-1)
                flat_scores, flat_idx = cand_scores.view(-1).topk(beam_size)
                beam_indices = flat_idx // vocab_size
                token_indices = flat_idx % vocab_size

                seqs = torch.cat([seqs[beam_indices], token_indices[:, None]], dim=1)
                scores = flat_scores
                finished = finished[beam_indices] | token_indices.eq(eos_id)

                assert next_kv is not None
                beam_kv = [
                    (
                        sk[beam_indices],
                        sv[beam_indices],
                        ck[beam_indices] if ck is not None else None,
                        cv[beam_indices] if cv is not None else None,
                    )
                    for sk, sv, ck, cv in next_kv
                ]

            lengths = (seqs.ne(eos_id).sum(dim=1).clamp_min(1).float()) ** length_penalty
            best_idx = int((scores / lengths).argmax().item())
            results.append(seqs[best_idx])

        max_out = max(r.size(0) for r in results)
        padded = torch.full((bsz, max_out), fill_value=eos_id, device=device, dtype=torch.long)
        for i, seq in enumerate(results):
            padded[i, : seq.size(0)] = seq
        return padded
