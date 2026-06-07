# owl2dl_nesy.sroiq

Extension of the EL++-targeted owl2dl_nesy to **OWL 2 DL**. First-paper scope is
**ALCHOQ** (full Boolean connectives + role hierarchy + nominals + qualified
number restrictions). Inverse roles + the full SR features are deferred to a
follow-up.

See `../../../SROIQ-PLAN.md` for the strategic plan and §11 for the
resolutions of the design questions.

## Modules

| Module | Status | Purpose |
|---|---|---|
| `syntax.py` | done | ALCHOQ concept / axiom dataclasses, smart constructors, pretty-printing. |
| `dlclauses.py` | done | DL-clause language with concept / role / equality atoms and structured auxiliary constants. |
| `normalisation.py` | partial | NNF + structural transformation. ALC subset covered; nominals + cardinality emit `NotImplementedError`. |
| `cb_saturation.py` | skeleton | Init + Hyper + Elim rules; propositional ALC subset. Needs Pred/Succ/Eq/Join for the full ALCH calculus. |
| `grounding.py` | partial | Saturated clauses → propositional CNF over a finite ABox. No equality / function-term grounding yet. |
| `compile_sdd.py` | done | SDD backend (wraps `owl2dl_nesy.grounding.circuit.compile_theory`). |
| `compile_d4.py` | not started | d-DNNF backend via D4. Required for the full ALCHOQ target. |
| `credal_loss.py` | done | Credal-set partial-supervision loss per `SROIQ-PLAN.md` §11.4 — semantic loss + KL spread against uniform-on-K_e. |
| `demo.py` | done | One-shot pipeline demonstration: parse → normalise → saturate → ground → SDD → marginals. |
| `train_demo.py` | done | End-to-end training demo on the canonical disjunction case at two λ values, showing collapse vs spread. |

## Tests

```sh
cd owl2dl_nesy
python3 -m pytest tests/sroiq/ -v
```

The end-to-end test in `tests/sroiq/test_end_to_end.py` runs an ALC ontology
through the whole stack: parse → normalise → CB-saturate → ground → SDD
compile → WMC.

## Lean formalisation

The matching Lean module is `proofs/lean-elk-sdd/ELKSDD/ALC.lean`. It
defines the ALC syntax and Tarskian semantics, plus the basic dualities
(double negation, de Morgan, ∃/∀ duality). The saturation calculus and
SDD bridge are scheduled for follow-up commits — see the file header.

## Paper

The parallel paper lives in `../paper-sroiq/`. Skeleton only at this
stage — section headings and `\todo` notes.
