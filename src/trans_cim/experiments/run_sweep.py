from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ..data.dataset import CocoKarpathyDataset, build_image_transform
from ..data.karpathy_splits import load_karpathy_split, select_eval_subset
from ..data.vocab import FixedSizeWordVocab
from ..eval.caption_eval import (
    evaluate_pycoco_metrics,
    generate_captions_dataset,
    precompute_visual_memory,
)
from ..eval.stats import aggregate_seed_metrics
from ..hardware.checkpoint import load_captioner_checkpoint, save_captioner_checkpoint
from ..hardware.crosssim_mapper import map_model_to_crosssim
from ..hardware.specs import HardwareSpec, load_hardware_spec
from ..models.factory import ModelConfig


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_sweep_override(base_spec: HardwareSpec, param: str, value: Any, extra: Optional[Dict[str, Any]] = None) -> HardwareSpec:
    """Apply a single sweep value cleanly onto a copy of `base_spec` without hidden mutations."""
    data = copy.deepcopy(base_spec.to_dict())
    if extra:
        data.update(extra)
    if param == "tile_size":
        data["tile_rows"] = int(value)
        data["tile_cols"] = int(value)
    elif param == "rp_ohm":
        data["rp_row"] = float(value)
        data["rp_col"] = float(value)
        data["parasitics_enable"] = float(value) > 0.0
    else:
        if param not in data:
            raise KeyError(f"Unknown HardwareSpec sweep parameter: {param}")
        data[param] = value
    return HardwareSpec.from_dict(data)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified YAML-driven sweep runner (replaces 18 legacy test_* scripts)")
    p.add_argument("--sweep-config", type=Path, required=True)
    p.add_argument("--baseline-checkpoint", type=Path, required=True)
    p.add_argument("--coco-root", type=Path, required=True)
    p.add_argument("--karpathy-json", type=Path, required=True)
    p.add_argument("--gt-annotation-json", type=Path, required=True)
    p.add_argument("--dac-scales-json", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    sweep_cfg = yaml.safe_load(args.sweep_config.read_text(encoding="utf-8"))
    base_spec = load_hardware_spec(Path(sweep_cfg["base_hardware_config"]))
    if args.use_gpu:
        base_spec.use_gpu = True

    dac_scales = (
        json.loads(args.dac_scales_json.read_text(encoding="utf-8"))
        if args.dac_scales_json is not None
        else None
    )

    digital_model, payload = load_captioner_checkpoint(args.baseline_checkpoint, device=device)
    model_cfg = ModelConfig.from_dict(payload["model_config"])
    vocab = FixedSizeWordVocab.from_dict(payload["vocab"])

    eval_split_name = str(sweep_cfg.get("eval_split", "val"))
    split_key = "test" if "test" in eval_split_name else "val"
    samples = load_karpathy_split(args.karpathy_json, split=split_key, include_restval_in_train=False)
    subset = select_eval_subset(samples, limit=int(sweep_cfg.get("limit", 500)))
    image_ids = subset["image_ids"]

    eval_loader = DataLoader(
        CocoKarpathyDataset(
            args.coco_root,
            subset["samples"],
            vocab,
            transform=build_image_transform(224, is_train=False),
            eval_image_only=True,
        ),
        batch_size=int(sweep_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config_resolved.yaml").write_text(yaml.safe_dump(sweep_cfg, sort_keys=False), encoding="utf-8")

    decoding = str(sweep_cfg.get("decoding", "greedy"))
    beam_size = int(sweep_cfg.get("beam_size", 3))
    save_weights = bool(sweep_cfg.get("save_mapped_weights", False))

    # Digital baseline reference evaluated on the exact same subset
    set_all_seeds(0)
    base_pred = args.output_dir / "predictions" / "digital_baseline.json"
    generate_captions_dataset(
        digital_model,
        eval_loader,
        vocab,
        device=device,
        decoding=decoding,
        beam_size=beam_size,
        max_len=int(model_cfg.decoder["max_len"]),
        output_json=base_pred,
    )
    base_metrics = evaluate_pycoco_metrics(args.gt_annotation_json, base_pred, image_ids)
    all_rows: List[Dict[str, Any]] = [
        {
            "sweep": "baseline",
            "condition_group": "digital_baseline",
            "condition": "digital_baseline",
            "seed": 0,
            "metrics": base_metrics,
        }
    ]

    cached_encoder_mem = None
    for sweep in sweep_cfg["sweeps"]:
        sweep_name = str(sweep["name"])
        param = str(sweep["parameter"])
        extra = sweep.get("extra_overrides")
        seeds = [int(s) for s in sweep.get("seeds", [42])]

        for val in sweep["values"]:
            cond_group = f"{sweep_name}__{val}"
            spec = apply_sweep_override(base_spec, param, val, extra)
            if spec.scope == "decoder_only" and cached_encoder_mem is None:
                cached_encoder_mem = precompute_visual_memory(digital_model, eval_loader, device=device)

            for seed in seeds:
                cond_id = f"{cond_group}__seed-{seed}"
                pred_file = args.output_dir / "predictions" / f"{cond_id}.json"
                if args.skip_existing and pred_file.exists():
                    metrics = evaluate_pycoco_metrics(args.gt_annotation_json, pred_file, image_ids)
                else:
                    set_all_seeds(seed)
                    mapped_model, mapped_layers = map_model_to_crosssim(digital_model, spec, dac_scales=dac_scales)
                    mapped_model.to(device).eval()

                    if save_weights:
                        save_captioner_checkpoint(
                            args.output_dir / "checkpoints" / f"{cond_id}.pt",
                            model=mapped_model,
                            model_config=model_cfg,
                            vocab=vocab,
                            hardware_spec=spec,
                            dac_scales=dac_scales,
                            extra_metadata={"condition": cond_id, "seed": seed, "mapped_layers": len(mapped_layers)},
                        )

                    generate_captions_dataset(
                        mapped_model,
                        eval_loader,
                        vocab,
                        device=device,
                        decoding=decoding,
                        beam_size=beam_size,
                        max_len=int(model_cfg.decoder["max_len"]),
                        cached_memory=cached_encoder_mem if spec.scope == "decoder_only" else None,
                        output_json=pred_file,
                    )
                    metrics = evaluate_pycoco_metrics(args.gt_annotation_json, pred_file, image_ids)
                    del mapped_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                all_rows.append(
                    {
                        "sweep": sweep_name,
                        "parameter": param,
                        "value": val,
                        "condition_group": cond_group,
                        "condition": cond_id,
                        "seed": seed,
                        "hardware_spec": spec.to_dict(),
                        "metrics": metrics,
                    }
                )

    summary = {
        "experiment_name": sweep_cfg.get("experiment_name", "sweep"),
        "num_images": subset["count"],
        "image_ids_sha256_16": subset["image_ids_sha256_16"],
        "results": all_rows,
        "aggregated": aggregate_seed_metrics(all_rows),
    }
    (args.output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
