from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from tqdm import tqdm

from ..data.vocab import FixedSizeWordVocab
from ..models.captioner import ViTCaptioner


@torch.no_grad()
def precompute_visual_memory(
    model: ViTCaptioner,
    image_loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Cache visual encoder outputs on CPU for fast `decoder_only` sweeps."""
    model.eval()
    cache: Dict[int, torch.Tensor] = {}
    for image_ids, images in tqdm(image_loader, desc="cache-encoder", leave=False):
        mem = model.encode_images(images.to(device, non_blocking=True)).cpu()
        for img_id, feat in zip(image_ids.tolist(), mem):
            cache[int(img_id)] = feat
    return cache


@torch.no_grad()
def generate_captions_dataset(
    model: ViTCaptioner,
    image_loader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    vocab: FixedSizeWordVocab,
    *,
    device: torch.device,
    decoding: str = "greedy",
    beam_size: int = 3,
    max_len: int = 30,
    cached_memory: Optional[Dict[int, torch.Tensor]] = None,
    output_json: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """Run KV-Cache caption generation over an image DataLoader."""
    model.eval()
    predictions: List[Dict[str, object]] = []

    for image_ids, images in tqdm(image_loader, desc=f"gen-{decoding}", leave=False):
        ids_list = [int(i) for i in image_ids.tolist()]
        if cached_memory is not None:
            memory = torch.stack([cached_memory[i] for i in ids_list], dim=0).to(device, non_blocking=True)
            img_arg = None
        else:
            memory = None
            img_arg = images.to(device, non_blocking=True)

        if decoding == "greedy":
            tokens = model.generate_greedy(
                images=img_arg,
                memory=memory,
                bos_id=vocab.bos_id,
                eos_id=vocab.eos_id,
                max_len=max_len,
                use_cache=True,
            )
        elif decoding == "beam":
            tokens = model.generate_beam(
                images=img_arg,
                memory=memory,
                bos_id=vocab.bos_id,
                eos_id=vocab.eos_id,
                beam_size=beam_size,
                max_len=max_len,
            )
        else:
            raise ValueError(f"Unsupported decoding mode: {decoding}")

        for img_id, row in zip(ids_list, tokens.detach().cpu().tolist()):
            predictions.append({"image_id": img_id, "caption": vocab.decode(row)})

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
    return predictions


def evaluate_pycoco_metrics(
    gt_annotation_json: Path,
    pred_json: Path,
    image_ids: List[int],
) -> Dict[str, float]:
    """Compute standard COCO metrics (BLEU-1..4, METEOR, ROUGE_L, CIDEr, SPICE)."""
    from pycocotools.coco import COCO
    from pycocoevalcap.eval import COCOEvalCap

    coco = COCO(str(gt_annotation_json))
    coco_res = coco.loadRes(str(pred_json))
    coco_eval = COCOEvalCap(coco, coco_res)
    coco_eval.params["image_id"] = image_ids
    coco_eval.evaluate()
    return {str(k): float(v) for k, v in coco_eval.eval.items()}
