from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt

from .style import configure_publication_style


def plot_sweep_summary(summary_json: Path, output_dir: Path, formats: List[str]) -> List[Path]:
    """Read `metrics_summary.json` produced by `run_sweep.py` and render dual-metric figures."""
    doc = json.loads(summary_json.read_text(encoding="utf-8"))
    results = doc["results"]
    baseline = next((r["metrics"] for r in results if r["condition"] == "digital_baseline"), None)

    sweeps: Dict[str, List[Dict[str, Any]]] = {}
    for row in results:
        if row["condition"] == "digital_baseline":
            continue
        sweeps.setdefault(str(row["sweep"]), []).append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    configure_publication_style()

    for sweep_name, rows in sweeps.items():
        # Group by value across seeds
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        order: List[str] = []
        for r in rows:
            key = str(r["value"])
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(r["metrics"])

        x_pos = list(range(len(order)))
        b4_mean = [sum(m.get("Bleu_4", 0.0) for m in grouped[k]) / len(grouped[k]) for k in order]
        cider_mean = [sum(m.get("CIDEr", 0.0) for m in grouped[k]) / len(grouped[k]) for k in order]

        fig, ax1 = plt.subplots(figsize=(4.4, 2.8), constrained_layout=True)
        ax2 = ax1.twinx()
        ax1.plot(x_pos, b4_mean, marker="o", color="#0072B2", linewidth=1.8, label="BLEU-4")
        ax2.plot(x_pos, cider_mean, marker="s", color="#D55E00", linewidth=1.8, label="CIDEr")
        if baseline:
            ax1.axhline(baseline.get("Bleu_4", 0.0), color="#0072B2", linestyle="--", alpha=0.45)
            ax2.axhline(baseline.get("CIDEr", 0.0), color="#D55E00", linestyle="--", alpha=0.45)

        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(order, rotation=20, ha="right")
        ax1.set_ylabel("BLEU-4", color="#0072B2")
        ax2.set_ylabel("CIDEr", color="#D55E00")
        ax1.set_title(sweep_name)
        ax1.grid(True, alpha=0.25)

        for fmt in formats:
            out_path = output_dir / f"{sweep_name}.{fmt}"
            fig.savefig(out_path, bbox_inches="tight")
            saved.append(out_path)
        plt.close(fig)

    return saved


def main() -> None:
    p = argparse.ArgumentParser(description="Generate publication figures strictly from metrics JSON.")
    p.add_argument("--summary-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--formats", type=str, default="png,pdf")
    args = p.parse_args()
    formats = [f.strip().lstrip(".") for f in args.formats.split(",") if f.strip()]
    saved = plot_sweep_summary(args.summary_json, args.output_dir, formats)
    print(f"Saved {len(saved)} figure files to {args.output_dir}")


if __name__ == "__main__":
    main()
