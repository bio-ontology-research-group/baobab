# Baobab: Neuro-Symbolic Learning over OWL 2 DL

Code, ontologies, reference results, and a mechanised Lean 4 development for the paper
*"Baobab: Neuro-Symbolic Learning over OWL 2 DL via Consequence-Based Compilation to
Differentiable Circuits."*

**Baobab** compiles a `SROIQ` (OWL 2 DL) ontology with a finite ABox into a Sentential
Decision Diagram (SDD): the ontology is normalised into DL-clauses; the propositional
`ALCHOQ` core is saturated under a consequence-based calculus; and the `SROIQ`-specific
extensions (nominals, qualified number restrictions, inverse / transitive / symmetric /
asymmetric / reflexive / irreflexive / functional roles, disjoint roles, role chains,
local reflexivity) are instantiated over the active domain by finite-domain grounding. The
SDD's evidence-conditioned weighted model count (WMC) is a differentiable training signal
for a perception network under partial ABox supervision.

## Layout

```
baobab/                 Python package (compiler + differentiable-WMC training layer)
  sroiq/               SROIQ normalisation, DL-clauses, consequence-based saturation,
                       finite-domain grounding, SDD compilation, OWL loader
                       (pizza.owl is bundled here as package data)
  nesy/                differentiable WMC layer + image/feature perception encoders
  data/                Pizzaiolo dataset loader
  ontologies/el/       deterministic Pizzaiolo type/topping/property profiles
el_to_sdd.py           EL ontology helper imported by the Pizzaiolo profiles
experiments/           benchmark drivers + ontologies (*.ofn) + metrics
results/               reference 5-seed outputs of every paper table (*_multiseed.json)
lean/                  Lean 4 development (ELKSDD/), foundation-only audited proofs
```

## Install

Requires Python >= 3.11.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e .          # torch, torchvision, pysdd, py-horned-owl, numpy, pillow
export PYTHONPATH=$PWD
```

## Data (image experiments only)

* **MNIST** is fetched automatically by `torchvision` on first run. To use a local copy,
  point `MNIST_DIR` at a directory containing `MNIST/raw/`.
* **Pizzaiolo** (Bourguin & Lewandowski 2023, CC-BY-4.0) is not redistributed here.
  Download the dataset zip from <https://doi.org/10.5281/zenodo.10165941>, unzip it, and
  point `PIZZAIOLO_DIR` at the resulting `pizzaiolo_dataset/` (the directory containing
  `csv/` and `images/`), or place that folder at the repository root.

## Reproduce the paper experiments

Each driver compiles the SDD once, trains the Independent / WMC (and, where applicable,
BEARS-WMC / JustWMC) variants over five seeds, and writes a JSON result file under
`experiments/results/`. The committed `results/*_multiseed.json` are the reference runs
behind the paper tables; aggregate them with
`python experiments/aggregate_image_results.py`.

### Real-image perception (paper Table, Section 6.1)

```sh
# MNIST-SROIQ — real MNIST digits (0-4) through a CNN over a succ(a,b) ABox.
# The ontology exercises EVERY distinctive SROIQ feature. Two regimes per run:
#   grounded (#RS=1): succ + Number + 50% parity revealed -> digits recovered.
#   under-determined (#RS=5): succ + Number only -> 5 cyclic relabelings, a
#                             real-image reasoning shortcut the constraint can't break.
for s in 0 1 2 3 4; do
  python experiments/run_mnist_sroiq.py --seed $s \
    --out experiments/results/mnist_rs_seed$s.json
done
#   grounded  Independent: digit 0.16  WMC: digit 0.99 viol 0.02 ECE 0.00
#   under-det Independent: digit 0.20  WMC: digit 0.19 viol 0.82 ECE 0.14 (#RS=5)

# Pizza-fragment — real ResNet on Pizzaiolo images through a genuine ROLE-BASED
# SROIQ fragment (hasTopping + Veg/NonVeg/Spicy defined by exists/forall/complement).
# The full shipped Pizzaiolo OWL ontology (hasTopping, 90 existentials) does NOT
# compile to an SDD; this 2-topping fragment compiles via the grounder's domain/range
# role pruning + equality gating + closed-qualified-existential biconditional.
for s in 0 1 2 3; do
  python experiments/run_pizza_frag.py --seed $s --epochs 5 \
    --out experiments/results/pf_seed$s.json
done
#   Independent: topping 0.95  property 0.42 (chance)  violation 0.97
#   WMC        : topping 0.92  property 0.90           violation 0.07
```

### MNIST-Disjunction — reasoning-shortcut calibration (paper Table 3)

```sh
# RS-genuine on real images: three individuals, real MNIST digits recovered through
# a 114-atom digit circuit, plus an image-free gender attribute whose latents admit
# four equiprobable Theta-consistent modes (#RS=4) under a 69-atom gender circuit.
for s in 0 1 2 3 4; do
  python experiments/run_mnist_disjunction.py --seed $s --epochs 20 \
    --out experiments/results/mdj_seed$s.json
done
#   digit accuracy 0.99 on every method; gender latent NLL (Bayes-optimal 4.16):
#   Independent 6.93 ; single-WMC (SL / conditioned DPL) 6.36 ; learned-mixture
#   JustWMC 7.02 +/- 0.46 (mode-collapsed, TV 0.99)
#   justification-anchored JustWMC 4.17, mode-coverage TV 0.02 (Bayes-optimal, no
#   seed variance)

# Synthetic single-individual Pizza control (appendix).
python experiments/run_pizza_sroiq.py
#   Independent pizza 0.45 latent 0.43 (viol 1.0) ; WMC pizza 0.75 latent 0.59 (viol 0.0)
```

### DeepProbLog size comparison (paper Table 8)

```sh
# Per-axiom encoding analysis on the MNIST-SROIQ ontology: 12 of 52 axioms (23%)
# leave ProbLog's Horn fragment. Prints the markdown and LaTeX tables.
python -m baobab.nesy.sroiq_deepproblog_iface
```

Auxiliary drivers: `run_chain_sroiq.py` (isolated role-chain compile at three
individuals), `run_disjunction_multiseed.py` (the synthetic feature-vector precursor
of MNIST-Disjunction), and `run_sroiq_t1_atmost.py` (a qualified at-most cardinality
study not used in the paper).

The BEARS-mean and learned-mixture JustWMC numbers depend on the diversity term breaking
encoder symmetry and are seed-dependent (the disjunction learned mixture especially so);
the committed `results/` are the reference runs, and the deterministic Independent / WMC /
anchored-JustWMC columns reproduce closely.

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

* The pedagogical Pizza ontology is bundled (`baobab/sroiq/pizza.owl`); no external
  reasoner is required to reproduce any experiment here.
* The compiler stays in the grounding-covered, function-free fragment on every benchmark,
  so grounding alone is faithful and the bounded saturation is provably unnecessary; the
  full disjunctive context calculus is a separate development.
