from __future__ import annotations

import argparse
import json
import math
from functools import partial
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.dataset import CocoKarpathyDataset, build_image_transform, caption_collate_fn
from ..data.karpathy_splits import load_karpathy_split
from ..data.vocab import FixedSizeWordVocab
from ..hardware.checkpoint import save_captioner_checkpoint
from ..models.factory import build_captioner_from_config, load_model_config


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    for images, captions in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        inputs = captions[:, :-1]
        targets = captions[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images, inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss.item())
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_id: int,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    tokens = 0
    for images, captions in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        logits = model(images, captions[:, :-1])
        targets = captions[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        total_loss += float(loss.item())

        preds = logits.argmax(dim=-1)
        mask = targets.ne(pad_id)
        correct += int((preds.eq(targets) & mask).sum().item())
        tokens += int(mask.sum().item())
    return total_loss / max(len(loader), 1), correct / max(tokens, 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Two-stage baseline trainer for ViTCaptioner (RTX 4090 friendly)")
    p.add_argument("--model-config", type=Path, default=Path("configs/models/vit_small_dec6.yaml"))
    p.add_argument("--coco-root", type=Path, required=True)
    p.add_argument("--karpathy-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("runs/baseline_vit_small_dec6"))
    p.add_argument("--stage1-epochs", type=int, default=10, help="Frozen ViT encoder epochs")
    p.add_argument("--stage2-epochs", type=int, default=6, help="Unfrozen joint fine-tuning epochs")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--lr-stage1", type=float, default=3e-4)
    p.add_argument("--lr-encoder-stage2", type=float, default=1e-5)
    p.add_argument("--lr-decoder-stage2", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    model_cfg = load_model_config(args.model_config)
    train_samples = load_karpathy_split(args.karpathy_json, split="train", include_restval_in_train=True)
    val_samples = load_karpathy_split(args.karpathy_json, split="val", include_restval_in_train=False)

    vocab = FixedSizeWordVocab(
        target_size=int(model_cfg.vocab["vocab_size"]),
        min_freq=int(model_cfg.vocab.get("min_freq", 5)),
    ).build(cap for s in train_samples for cap in s.captions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(args.output_dir / "vocab_8192.json")

    max_len = int(model_cfg.decoder["max_len"])
    train_loader = DataLoader(
        CocoKarpathyDataset(
            args.coco_root,
            train_samples,
            vocab,
            transform=build_image_transform(224, is_train=True),
            max_len=max_len,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=partial(caption_collate_fn, pad_id=vocab.pad_id),
    )
    val_loader = DataLoader(
        CocoKarpathyDataset(
            args.coco_root,
            val_samples,
            vocab,
            transform=build_image_transform(224, is_train=False),
            max_len=max_len,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=partial(caption_collate_fn, pad_id=vocab.pad_id),
    )

    model = build_captioner_from_config(model_cfg).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    history = []
    best_val_loss = math.inf
    global_epoch = 0

    for stage_idx, (epochs, unfreeze_enc) in enumerate(
        [(args.stage1_epochs, False), (args.stage2_epochs, True)], start=1
    ):
        if epochs <= 0:
            continue
        model.encoder.set_trainable(unfreeze_enc)
        if not unfreeze_enc:
            optimizer = AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=args.lr_stage1,
                weight_decay=args.weight_decay,
            )
        else:
            optimizer = AdamW(
                [
                    {"params": model.encoder.parameters(), "lr": args.lr_encoder_stage2},
                    {"params": model.decoder.parameters(), "lr": args.lr_decoder_stage2},
                ],
                weight_decay=args.weight_decay,
            )
        total_steps = max(epochs * len(train_loader), 1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        for _ in range(epochs):
            global_epoch += 1
            tr_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, scaler, device, use_amp, args.grad_clip)
            val_loss, val_acc = validate_epoch(model, val_loader, criterion, device, vocab.pad_id)
            rec = {"stage": stage_idx, "epoch": global_epoch, "train_loss": tr_loss, "val_loss": val_loss, "val_acc": val_acc}
            history.append(rec)
            print(json.dumps(rec))

            save_captioner_checkpoint(
                args.output_dir / f"checkpoint_epoch_{global_epoch:02d}.pt",
                model=model,
                model_config=model_cfg,
                vocab=vocab,
                epoch=global_epoch,
                extra_metadata=rec,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_captioner_checkpoint(
                    args.output_dir / "best_digital_baseline.pt",
                    model=model,
                    model_config=model_cfg,
                    vocab=vocab,
                    epoch=global_epoch,
                    extra_metadata=rec,
                )

    (args.output_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
