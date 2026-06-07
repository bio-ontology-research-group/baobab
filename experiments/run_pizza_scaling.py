"""Pizza scaling: compile the Pizzaiolo SROIQ ontology over a growing finite
domain and record the compiled-circuit size and compile time vs |Delta|.

The Pizzaiolo TBox is concept-heavy and (apart from the shared class axioms)
per-individual independent, so the grounded CNF and its SDD grow close to
linearly in the number of pizza individuals -- this is the scaling claim:
the same pipeline that compiles one pizza compiles a scene of many at modest
cost.  No training here; this is a pure compile-time measurement.

Run::

    PYTHONPATH=sroiq-nesy:baobab baobab/.venv/bin/python \
        sroiq-nesy/experiments/run_pizza_scaling.py \
        --sizes 1 2 4 8 16 32 --out sroiq-nesy/experiments/results/pizza_scaling.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from baobab.sroiq import dlclauses as dlc
from baobab.sroiq.compile_sdd import compile_to_sdd
from baobab.sroiq.grounding import ground
from baobab.sroiq.normalisation import normalise
from baobab.sroiq.owl_loader import load_ontology

ONTO = Path(__file__).resolve().parent / "ontologies" / "pizzaiolo_sroiq.ofn"
RESULTS = Path(__file__).resolve().parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onto", default=str(ONTO))
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--out", default=str(RESULTS / "pizza_scaling.json"))
    args = ap.parse_args()

    o = load_ontology(Path(args.onto)).ontology
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    empty_abox = type(abox)() if not isinstance(abox, list) else []

    rows = []
    for n in args.sizes:
        inds = tuple(f"p{i}" for i in range(n))
        t0 = time.time()
        circ = compile_to_sdd(ground(ctx, empty_abox, inds, hooks=hooks))
        dt = time.time() - t0
        try:
            mc = float(circ.model_count())
        except Exception:
            mc = float("nan")
        row = {"n_individuals": n, "n_atoms": len(circ.atom_order),
               "sdd_size": circ.size(), "model_count": mc, "compile_s": dt}
        rows.append(row)
        print(f"|D|={n:4} atoms={len(circ.atom_order):6} sdd={circ.size():8} "
              f"models={mc:.2e} compile={dt:.2f}s", flush=True)

    out = {"onto": Path(args.onto).name, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
