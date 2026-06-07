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
                       ground-time hooks, grounding, SDD compilation, OWL loader
                       (pizza.owl is bundled here as package data)
  nesy/                differentiable WMC layer + image/feature perception encoders
  data/                Pizzaiolo dataset loader
  ontologies/el/       deterministic Pizzaiolo type/topping/property profiles
el_to_sdd.py           EL ontology helper imported by the Pizzaiolo profiles
experiments/           benchmark drivers + ontologies (*.ofn) + metrics
results/               reference 5-seed outputs of every paper table (*_multiseed.json)
lean/                  Lean 4 development (ELKSDD/), foundation-only audited proofs
```

> The package import root is `moose`; this is an internal module name only and carries
> no identifying information.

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
# MNIST-SROIQ — real MNIST digits (0-4) through a CNN over a succ(a,b) ABox;
# role-axis SROIQ (universal/inverse/transitive/functional/qualified-cardinality/...).
for s in 0 1 2 3 4; do
  python experiments/run_mnist_sroiq.py --seed $s \
    --out experiments/results/mnist_sroiq_seed$s.json
done
#   Independent: digit 0.19 (chance 0.20)  latent 0.39  violation 0.80
#   WMC        : digit 0.99               latent 1.00  violation 0.02

# Pizzaiolo-SROIQ — real pizza photographs through a frozen ResNet-18 + linear head;
# concept-axis SROIQ (complement, genuine disjunction).
for s in 0 1 2 3 4; do
  python experiments/run_pizzaiolo_sroiq.py --seed $s --encoder resnet \
    --out experiments/results/pizzaiolo_sroiq_seed$s.json
done
#   Independent: topping 0.45  property 0.46  latent 0.45  violation 1.00
#   WMC        : topping 1.00  property 1.00  latent 1.00  violation 0.00
```

### Feature-coverage and reasoning-shortcut benchmarks

```sh
# Kinship-SROIQ — every distinctive SROIQ role-axiom shape in one ABox.
python experiments/run_kinship_sroiq.py
#   Independent latent 0.48 (viol 1.0) ; WMC 0.84 (viol 0.0)
#   BEARS-WMC mean 0.77 / best-of-K 0.98 ; JustWMC mix 0.84 / oracle 0.93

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

* The pedagogical Pizza ontology is bundled (`moose/sroiq/pizza.owl`); no external
  reasoner is required to reproduce any experiment here.
* The compiler stays in the hook-covered, function-free fragment on every benchmark, so
  grounding alone is faithful and the bounded saturation is provably unnecessary; the full
  disjunctive context calculus is a separate development.
