# baobab.sroiq

The SROIQ (OWL 2 DL) compiler: ontology to DL-clauses to consequence-based
saturation to finite-domain grounding to SDD. The repository-root README
documents installation and the experiment drivers; this file maps the modules.

## Modules

| Module | Purpose |
|---|---|
| `syntax.py` | SROIQ concept / role / axiom dataclasses, smart constructors, pretty-printing. |
| `owl_loader.py` | OWL loader (`py-horned-owl`): maps every supported OWL 2 DL axiom kind to `syntax.py`. |
| `normalisation.py` | NNF + structural transformation to DL-clauses; nominals and qualified number restrictions map to fresh names plus deferred grounding records. |
| `dlclauses.py` | DL-clause language with concept / role / equality atoms and structured auxiliary constants. |
| `cb_saturation.py` | Guarded consequence-based saturation (hyperresolution with MGU matching; tautology / variable / role-atom / term-depth guards). |
| `grounding.py` | Saturated clauses to propositional CNF over the active domain; grounding hooks for nominals, cardinality, role characteristics, chains, equality; opt-in refinements (domain/range role typing, equality skip, closed qualified existential). |
| `compile_sdd.py` | SDD backend (wraps `baobab.grounding.circuit.compile_theory`). |
| `credal_loss.py` | Credal-set partial-supervision loss: semantic loss + KL spread against uniform-on-`K_e`. |
| `tena_cucala.py` | Reference encoding of the Tena Cucala context-structure calculus. |
| `pizza_subset.py` | Curated SROIQ subset of the bundled `pizza.owl` used by the synthetic control. |
| `demo.py` | One-shot pipeline demonstration: parse, normalise, saturate, ground, compile, marginals. |
| `train_demo.py` | End-to-end training demo on the canonical disjunction case at two lambda values, showing collapse vs spread. |

## Lean formalisation

The matching Lean development lives in `../../lean/ELKSDD/` (see
`lean/README.md`): ALC syntax/semantics with a sound-and-complete calculus,
ALCHOQ saturation soundness, per-hook SROIQ soundness lemmas,
polynomial-degree grounding bounds, the WMC-DISPONTE correspondence, and the
model-count-preservation lemmas for the optional grounding refinements
(`lean/GroundingRefinements.lean`).
