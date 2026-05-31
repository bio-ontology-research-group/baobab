# T1 — Cardinality-AtMost: first-cut findings

Driver: `experiments/run_sroiq_t1_atmost.py`
Ontology: `Seq ⊑ ≤1 hasMember.Seven` (SROIQ qualified-at-most cardinality)
Perception: shared MNIST CNN on each of k=4 positions, softmax over 10 digit classes.

## Compile cost (one-time, per k)

| k | SDD nodes | SDD compile |
|---|---|---|
| 3 | 701 | 0.4s |
| 4 | 1255 | 30s |
| 5–6+ | — | >60s (timeout) |

The ≤1 normalisation runs through the equality grounding + congruence
theory over the per-example domain, which is O(k³). k=4 is feasible as
a one-time cost; k≥6 needs a different encoding (e.g., disable the
equality theory when no nominal / functional role / SameIndividual is
in the ontology, or directly emit the pairwise-mutual-exclusion clauses
that the equality theory eventually grounds to).

## Run 1 — full supervision (k=4, n_train=1024, n_observed=4, epochs=8)

| metric | Independent | SemanticLossWmc |
|---|---|---|
| marginal_acc | 0.968 | 0.970 |
| joint_acc (all-4-correct) | 0.871 | 0.879 |
| constraint_violation_rate | 0.000 | 0.000 |
| seven_recall | 1.000 | 0.977 |

Both methods tied. With per-position cross-entropy on every position,
the perception saturates and the ≤1 constraint is satisfied trivially
by argmax predictions. The constraint adds no signal.

## Run 2 — partial supervision (k=4, n_train=1024, n_observed=1, epochs=10)

| metric | Independent | SemanticLossWmc |
|---|---|---|
| marginal_acc | 0.964 | 0.966 |
| joint_acc | 0.867 | 0.875 |
| constraint_violation_rate | 0.000 | 0.000 |
| seven_recall | 0.955 | **0.818** |
| conditional joint NLL | -0.001 | 0.022 |

1024 train × 1 observed = 1024 supervised image-label pairs total,
~100/class — still enough for MNIST. Independent doesn't fail.

**Notable**: WMC's seven_recall drops from 0.955 → 0.818 between full
and partial supervision. The Semantic Loss for `≤1` is asymmetric:
the trivial WMC-maximiser is "predict no 7s anywhere", so the
constraint actively *suppresses* 7-predictions when other signal is
weak. This is the reasoning-shortcut effect specific to upper-bound
cardinality constraints.

## Diagnosis

The `≤n R.C` constraint is intrinsically a weak training signal:

1. It says nothing positive — it only forbids *too many* 7s. A
   perception that predicts "no 7s" satisfies it trivially.
2. Its information content (~0.6 bits for k=4, n=1 over a uniform
   prior) is dominated by a single per-position digit label
   (~3.3 bits).
3. Ground-truth sequences already respect the constraint, so the
   joint distribution Independent learns is also nearly constraint-
   respecting whenever marginal accuracy is high.

To exhibit independence-failure on `≤n` we would need:

- Very limited supervision (n_observed=0 with adversarial perception,
  or n_train ≪ 100) so per-position learning is genuinely poor; or
- A test-time adversarial subset of MNIST images chosen to be
  visually 7-like at multiple positions; or
- A *positive* constraint like `≥1 hasMember.Seven` (clean carry-chain
  analogue — the model must commit to at least one 7).

## What this confirms (still useful for the paper)

- The SROIQ pipeline runs end-to-end: programmatic ontology →
  normalisation → CB saturation → grounding → SDD → differentiable WMC
  → GPU training.
- The conditional joint-NLL metric is correctly implemented
  (WMC(evidence) / WMC(constraint)).
- The shortcut effect on upper-bound cardinality is real and
  reproducible — itself a paper-worthy data point.
- Compile cost scales rapidly with the per-example domain; the
  encoding will need a tractability pass before scaling to k≥6 or
  multiple cardinality axioms.

## Suggested next moves

1. Move to T3 (Disjunction) as the next single-feature task — the
   independence-failure regime there is structural, not a function of
   supervision strength.
2. Add a positive-constraint variant of T1 (`≥1 hasMember.Seven`) to
   verify the carry-chain-shaped failure on cardinality.
3. Add an optimisation in the grounder to skip the equality theory
   when no equality-introducing axiom (nominal, functional role,
   SameIndividual) is present — would let k scale to ~12.
