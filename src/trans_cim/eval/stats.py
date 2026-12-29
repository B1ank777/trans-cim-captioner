from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np


def aggregate_seed_metrics(records: List[Dict[str, Any]], group_key: str = "condition_group") -> List[Dict[str, Any]]:
    """Aggregate multi-seed evaluation rows into mean/std summaries per condition group."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = str(row.get(group_key, row.get("condition", "default")))
        buckets[key].append(row)

    summary: List[Dict[str, Any]] = []
    for key, rows in buckets.items():
        metric_names = sorted({m for r in rows for m in r.get("metrics", {}).keys()})
        agg_metrics: Dict[str, Dict[str, float]] = {}
        for m in metric_names:
            vals = [float(r["metrics"][m]) for r in rows if m in r.get("metrics", {})]
            arr = np.asarray(vals, dtype=np.float64)
            agg_metrics[m] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "n": float(arr.size),
            }
        summary.append(
            {
                group_key: key,
                "num_seeds": len(rows),
                "seeds": [r.get("seed") for r in rows],
                "metrics": agg_metrics,
            }
        )
    return summary
