from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def evaluate_teacher_forcing(
    model: nn.Module,
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    pad_id: int = 0,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    steps = 0

    for idx, (images, captions) in enumerate(batches, start=1):
        if max_batches > 0 and idx > max_batches:
            break
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        logits = model(images, captions[:, :-1])
        targets = captions[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        total_loss += float(loss.item())

        preds = logits.argmax(dim=-1)
        mask = targets.ne(pad_id)
        total_correct += int((preds.eq(targets) & mask).sum().item())
        total_tokens += int(mask.sum().item())
        steps += 1

    return {
        "loss": total_loss / max(steps, 1),
        "token_acc": total_correct / max(total_tokens, 1),
        "batches": float(steps),
    }


@torch.no_grad()
def compare_logits(
    ref_model: nn.Module,
    test_model: nn.Module,
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, float]:
    """Compare logits and visual memory representations between digital and analog models."""
    ref_model.eval()
    test_model.eval()
    total_mae = 0.0
    total_mse = 0.0
    max_err = 0.0
    total_mem_cos = 0.0
    steps = 0

    for idx, (images, captions) in enumerate(batches, start=1):
        if max_batches > 0 and idx > max_batches:
            break
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        inp = captions[:, :-1]

        mem_ref = ref_model.encode_images(images)
        mem_tst = test_model.encode_images(images)
        cos = F.cosine_similarity(mem_ref.reshape(-1, mem_ref.size(-1)), mem_tst.reshape(-1, mem_tst.size(-1)), dim=-1)
        total_mem_cos += float(cos.mean().item())

        logits_ref, _ = ref_model.decoder(inp, memory=mem_ref, use_cache=False)
        logits_tst, _ = test_model.decoder(inp, memory=mem_tst, use_cache=False)

        diff = logits_ref - logits_tst
        abs_diff = diff.abs()
        total_mae += float(abs_diff.mean().item())
        total_mse += float(diff.square().mean().item())
        max_err = max(max_err, float(abs_diff.max().item()))
        steps += 1

    return {
        "logit_mae": total_mae / max(steps, 1),
        "logit_rmse": (total_mse / max(steps, 1)) ** 0.5,
        "logit_max_error": max_err,
        "encoder_memory_cosine": total_mem_cos / max(steps, 1),
        "batches": float(steps),
    }
