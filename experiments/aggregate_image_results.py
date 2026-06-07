"""Aggregate per-seed image-experiment results into mean +/- std tables.

Reads ``<name>_seed{0..N}.json`` for the MNIST-SROIQ and Pizzaiolo-SROIQ
benchmarks and writes ``<name>_multiseed.json`` with per-metric mean and
std, plus a short printed summary for the paper tables.

Run:
    owl2dl_nesy/.venv/bin/python sroiq-nesy/experiments/aggregate_image_results.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / n
    return m, math.sqrt(v)


def aggregate(prefix: str, methods: list[str], metrics: list[str]):
    seeds = sorted(RESULTS.glob(f"{prefix}_seed*.json"))
    if not seeds:
        print(f"[skip] no seed files for {prefix}")
        return None
    runs = [json.loads(p.read_text()) for p in seeds]
    agg = {"prefix": prefix, "n_seeds": len(runs), "seeds": [r["seed"] for r in runs]}
    for k in ("n_atoms", "sdd_size", "model_count"):
        if k in runs[0]:
            agg[k] = runs[0][k]
    for method in methods:
        agg[method] = {}
        for metric in metrics:
            vals = [r[method][metric] for r in runs if method in r and metric in r[method]]
            if vals:
                m, s = _mean_std(vals)
                agg[method][metric] = {"mean": m, "std": s}
    out = RESULTS / f"{prefix}_multiseed.json"
    out.write_text(json.dumps(agg, indent=2))
    print(f"\n=== {prefix} ({len(runs)} seeds, sdd={agg.get('sdd_size')}, atoms={agg.get('n_atoms')}) ===")
    header = "method".ljust(13) + "".join(m.ljust(16) for m in metrics)
    print(header)
    for method in methods:
        if not agg[method]:
            continue
        row = method.ljust(13)
        for metric in metrics:
            cell = agg[method].get(metric)
            row += (f"{cell['mean']:.3f}±{cell['std']:.3f}" if cell else "-").ljust(16)
        print(row)
    print(f"wrote {out}")
    return agg


if __name__ == "__main__":
    aggregate("mnist_sroiq", ["independent", "wmc"],
              ["property_acc", "digit_acc", "latent_acc", "violation", "mean_wmc"])
    aggregate("pizzaiolo_sroiq", ["independent", "wmc"],
              ["pizza_acc", "topping_acc", "property_acc", "latent_acc", "violation", "mean_wmc"])
