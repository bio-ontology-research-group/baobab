"""Aggregate per-seed result files into mean +/- std ``*_multiseed.json`` tables.

Covers the three paper benchmarks:

* ``mnist_rs``  -- MNIST-SROIQ, two regimes per file (``grounded`` / ``rs``),
  each with ``independent`` / ``wmc`` methods (paper Table 1);
* ``pf``        -- Pizzaiolo two-topping role-based fragment (paper Table 2);
* ``mdj``       -- MNIST-Disjunction with ``independent`` / ``deepproblog`` /
  ``justwmc`` / ``anchored`` methods (paper Table 3).

Seed files are searched first under ``experiments/results/`` (fresh runs),
then under the repository-root ``results/`` (the committed reference runs).
The aggregate is written as ``<prefix>_multiseed.json`` next to the seed
files it was computed from.

Run:
    python experiments/aggregate_image_results.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEARCH_DIRS = [HERE / "results", HERE.parent / "results"]

# canonical multiseed filenames used by the committed reference results
OUT_NAMES = {"pf": "pizza_frag", "mdj": "mnist_disjunction",
             "pizza_sroiq": "pizza"}


def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / n
    return m, math.sqrt(v)


def _agg_methods(runs, methods, out):
    """Aggregate ``{method: {metric: value}}`` dicts across runs into *out*."""
    for method in methods:
        metrics = sorted({k for r in runs if method in r for k in r[method]})
        slot = {}
        for metric in metrics:
            vals = [r[method][metric] for r in runs
                    if method in r and metric in r[method]]
            if vals:
                m, s = _mean_std(vals)
                slot[metric] = {"mean": m, "std": s}
        if slot:
            out[method] = slot


def _print_block(title, block):
    methods = [k for k, v in block.items() if isinstance(v, dict)
               and v and all(isinstance(x, dict) and "mean" in x for x in v.values())]
    if not methods:
        return
    metrics = sorted({m for meth in methods for m in block[meth]})
    print(f"--- {title}")
    print("method".ljust(14) + "".join(m.ljust(18) for m in metrics))
    for meth in methods:
        row = meth.ljust(14)
        for metric in metrics:
            cell = block[meth].get(metric)
            row += (f"{cell['mean']:.3f}±{cell['std']:.3f}" if cell else "-").ljust(18)
        print(row)


def aggregate(prefix: str, methods: list[str], regimes: list[str] | None = None):
    for d in SEARCH_DIRS:
        seeds = sorted(d.glob(f"{prefix}_seed*.json"))
        if seeds:
            break
    else:
        print(f"[skip] no {prefix}_seed*.json under "
              + " or ".join(str(d) for d in SEARCH_DIRS))
        return None
    runs = [json.loads(p.read_text()) for p in seeds]
    agg = {"prefix": prefix, "n_seeds": len(runs),
           "seeds": [r.get("seed") for r in runs]}
    for k in ("n_atoms", "sdd_size", "model_count", "n_rs", "bayes_nll",
              "digit_sdd", "gender_sdd", "epochs"):
        if k in runs[0]:
            agg[k] = runs[0][k]
    print(f"\n=== {prefix} ({len(runs)} seeds) ===")
    if regimes:
        for regime in regimes:
            agg[regime] = {}
            _agg_methods([r[regime] for r in runs if regime in r],
                         methods, agg[regime])
            _print_block(regime, agg[regime])
    else:
        _agg_methods(runs, methods, agg)
        _print_block(prefix, agg)
    out = seeds[0].parent / f"{OUT_NAMES.get(prefix, prefix)}_multiseed.json"
    out.write_text(json.dumps(agg, indent=2))
    print(f"wrote {out}")
    return agg


if __name__ == "__main__":
    aggregate("mnist_rs", ["independent", "wmc"], regimes=["grounded", "rs"])
    aggregate("pf", ["independent", "wmc"])
    aggregate("mdj", ["independent", "deepproblog", "justwmc", "anchored"])
    aggregate("pizza_sroiq", ["independent", "wmc"])
