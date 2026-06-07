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

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e .          # torch, torchvision, pysdd, py-horned-owl, numpy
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

# Pizzaiolo-SROIQ — synthetically rendered pizza images through a frozen ResNet-18 + linear head;
# concept-axis SROIQ (complement, genuine disjunction); the larger real ontology (26 classes).
for s in 0 1 2 3 4; do
  python experiments/run_pizzaiolo_sroiq.py --seed $s --encoder resnet \
    --out experiments/results/pizzaiolo_sroiq_seed$s.json
done
#   Independent: topping 0.45  property 0.46  latent 0.45  violation 1.00
#   WMC        : topping 1.00  property 1.00  latent 1.00  violation 0.00

# Pizza scaling — SDD size + compile time vs |Delta| (concept-axis individuals
# are independent; monolithic compile blows up, per-individual compile is linear).
python experiments/run_pizza_scaling.py --sizes 1 2 3
#   |D|=1 sdd~0.9k 0.1s ; |D|=2 sdd~5.5k 1s ; |D|=3 sdd~41k 88s
```

### Reasoning-shortcut calibration benchmark

```sh
# Disjunction-SROIQ — RS-genuine: latents admit four equiprobable consistent modes.
python experiments/run_disjunction_multiseed.py
#   latent NLL (Bayes-optimal 4.16): Independent 6.94 ; Semantic Loss / DeepProbLog 17.2
#   learned mixture (JustWMC) 13.4 +/- 9.3 (unstable) ; BEARS 7.6
#   justification-anchored JustWMC 4.17 (stable, Bayes-optimal)

# Synthetic single-individual Pizza control (appendix).
python experiments/run_pizza_sroiq.py
#   Independent pizza 0.45 latent 0.43 (viol 1.0) ; WMC pizza 0.75 latent 0.59 (viol 0.0)
```

Auxiliary drivers: `run_chain_sroiq.py` (isolated role-chain compile at three
individuals), `gen_pizzaiolo_ontology.py` (regenerates `pizzaiolo_sroiq.ofn` from the
dataset profiles), and `run_sroiq_t1_atmost.py` (a qualified at-most cardinality study not
used in the paper).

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
