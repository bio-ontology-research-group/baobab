# Neuro-Symbolic Learning over OWL 2 DL

Code, ontologies, reference results, and a mechanised Lean 4 development for the paper
*"Neuro-Symbolic Learning over OWL 2 DL via Consequence-Based Compilation to
Differentiable Circuits."*

A `SROIQ` (OWL 2 DL) ontology with a finite ABox is normalised into DL-clauses; the
propositional `ALCHOQ` core is saturated under a consequence-based calculus; and the
`SROIQ`-specific extensions (nominals, qualified number restrictions, inverse /
transitive / symmetric / asymmetric / reflexive / irreflexive / functional roles,
disjoint roles, role chains, local reflexivity) are materialised through a *ground-time
hook* channel. The resulting CNF is compiled to a Sentential Decision Diagram (SDD); its
evidence-conditioned weighted model count (WMC) is a differentiable training signal for a
perception network under partial ABox supervision.

## Layout

```
moose/                 Python package (compiler + differentiable-WMC training layer)
  sroiq/               SROIQ normalisation, DL-clauses, consequence-based saturation,
                       ground-time hooks, grounding, SDD compilation, OWL loader,
                       credal / mixture-of-UCI losses, metrics, perception
                       (pizza.owl is bundled here as package data)
  nesy/                differentiable WMC layer + SDD compiler used by the trainers
experiments/           benchmark drivers + ontologies (kinship.ofn, disjunction.ofn, ...)
results/               reference outputs of the three paper experiments (*_rerun.json)
lean/                  Lean 4 development (ELKSDD/), foundation-only audited proofs
```

> The package import root is `moose`; this is an internal module name only and carries
> no identifying information.

## Install

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e .          # torch, pysdd, py-horned-owl, numpy
```

## Reproduce the paper experiments

Each driver compiles the SDD once, trains the Independent / WMC (and, where applicable,
BEARS-WMC / JustWMC) variants, and writes a JSON result file under
`experiments/results/`. The committed `results/*_rerun.json` match the paper tables.

```sh
export PYTHONPATH=$PWD

# Table 1 — Pizza-SROIQ (latent pizza-class recovery from topping evidence)
python experiments/run_pizza_sroiq.py
#   Independent: pizza_class=0.250 latent=0.338 violation=1.000
#   WMC        : pizza_class=0.750 latent=0.531 violation=0.000

# Table 2 — Kinship-SROIQ (every distinctive SROIQ role-axiom shape)
python experiments/run_kinship_sroiq.py
#   Independent latent=0.526 (viol 1.0) ; WMC=0.842 (viol 0.0)
#   BEARS-WMC mean=0.845 best-of-K=0.947 ; nominal cell: BEARS-mean 0.52 vs oracle 1.00

# Table 3 — Disjunction-SROIQ (RS-genuine; mixture-of-UCI beats single-WMC)
python experiments/run_disjunction_sroiq.py
#   WMC: latent_nll=20.13 (confidently wrong) ; JustWMC: 7.71 (calibrated) ; both mode_acc=1.00
```

Auxiliary drivers: `run_chain_sroiq.py` (isolated role-chain compile) and
`run_sroiq_t1_atmost.py` (qualified at-most cardinality study).

The BEARS-mean and JustWMC numbers depend on the diversity term breaking encoder symmetry
and show some run-to-run variance; the committed `results/` are the reference run, and the
deterministic Independent / WMC columns reproduce exactly.

## Lean 4 development

`lean/ELKSDD/` contains the foundation-only mechanisation referenced in the paper: `ALC`
syntax/semantics with a sound-and-complete classical calculus (Lindenbaum canonical
model), `ALCHOQ` saturation, per-hook soundness for the `SROIQ` role-axiom shapes,
polynomial-degree grounding bounds, an encoding of the Tena Cucala context-structure
calculus, and the WMC–DISPONTE world-sum correspondence. Every audited theorem reports
only `{propext, Classical.choice, Quot.sound}` under `#print axioms` — no `sorry`, no
user axioms.

```sh
cd lean
lake exe cache get        # fetch Mathlib build cache
lake build                # toolchain pinned in lean-toolchain
```

## Notes

* The pedagogical Pizza ontology is bundled (`moose/sroiq/pizza.owl`); no external
  reasoner is required to reproduce any experiment here.
* HermiT (a reference hypertableau OWL 2 DL reasoner) is discussed in the paper as a
  future scaling path but is **not** required for any experiment in this repository.
