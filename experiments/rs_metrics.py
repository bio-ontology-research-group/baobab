"""Reasoning-shortcut (RS) and calibration metrics for the SROIQ NeSy benchmarks.

These are the diagnostics the recent reasoning-shortcut literature reports, so
that our independence-vs-joint claims are measured the way reviewers expect:

  * **Expected Calibration Error (ECE)** -- Guo et al. (ICML 2017).  We report
    *concept* ECE (over the latent concept atoms), which BEARS (Marconato et al.,
    UAI 2024) identifies as the key RS-awareness signal: an independent model is
    over-confident on RS-affected concepts, so it has high concept ECE even when
    label accuracy is perfect.
  * **Concept collapse Cls(C)** -- rsbench (Bortolotti et al., NeurIPS 2024 D&B):
    ``1 - p/m`` where ``p`` is the number of ground-truth concepts that ever
    receive a prediction and ``m`` is the confusion-matrix dimension.  High
    collapse = the extractor blends distinct concepts, a hallmark of the
    independence assumption.
  * **#RS (count of reasoning shortcuts)** -- Marconato et al. (NeurIPS 2023),
    Thm 2 / rsbench ``countrss``: the number of distinct deterministic concept
    completions that still satisfy the knowledge given the observed evidence.
    We compute it exactly on the compiled SDD by clamping the evidence and
    enumerating the projected latent assignments.
  * **Mode-coverage / joint-distribution TV** -- the direct operationalisation
    of the impossibility result of van Krieken et al. (NeSy 2025): a factorised
    (independent) model provably cannot place mass on more than (essentially) one
    valid concept completion.  We measure total-variation distance between the
    model's predicted joint over the latent atoms and the uniform distribution
    over the Theta-consistent modes.

All functions are pure (no global state) and take plain Python / torch inputs so
they can be reused across run_disjunction / run_kinship / run_pizza / run_chain.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    *,
    n_bins: int = 10,
) -> float:
    """Equal-width binned ECE (Guo et al., 2017).

    ``confidences[i]`` is the model's confidence in its prediction for item
    ``i`` (a probability in [0, 1]); ``correct[i]`` is whether that prediction
    was right.  Returns the weighted average gap between confidence and
    accuracy across the ``n_bins`` confidence bins.
    """
    n = len(confidences)
    if n == 0:
        return 0.0
    bin_tot = [0] * n_bins
    bin_correct = [0.0] * n_bins
    bin_conf = [0.0] * n_bins
    for c, ok in zip(confidences, correct):
        # clamp to [0, 1]; bin index in [0, n_bins-1]
        c = min(max(float(c), 0.0), 1.0)
        b = min(int(c * n_bins), n_bins - 1)
        bin_tot[b] += 1
        bin_correct[b] += 1.0 if ok else 0.0
        bin_conf[b] += c
    ece = 0.0
    for b in range(n_bins):
        if bin_tot[b] == 0:
            continue
        acc = bin_correct[b] / bin_tot[b]
        conf = bin_conf[b] / bin_tot[b]
        ece += (bin_tot[b] / n) * abs(acc - conf)
    return ece


def binary_atom_ece(
    atom_probs: Mapping[str, float],
    ground_truth: Mapping[str, bool],
    *,
    n_bins: int = 10,
) -> float:
    """Concept ECE over a set of binary latent atoms for a single example.

    For each atom the prediction is ``p > 0.5`` with confidence ``max(p, 1-p)``;
    it is correct iff it matches ``ground_truth``.  Aggregate across atoms.
    """
    confs: list[float] = []
    oks: list[bool] = []
    for name, p in atom_probs.items():
        if name not in ground_truth:
            continue
        pred = p > 0.5
        confs.append(max(p, 1.0 - p))
        oks.append(pred == ground_truth[name])
    return expected_calibration_error(confs, oks, n_bins=n_bins)


# ---------------------------------------------------------------------------
# Concept collapse  (rsbench Cls(C) = 1 - p/m)
# ---------------------------------------------------------------------------

def concept_collapse(confusion: Sequence[Sequence[float]]) -> float:
    """Collapse from an ``m x m`` concept confusion matrix.

    ``confusion[g][p]`` counts examples whose ground-truth concept is ``g`` and
    whose predicted concept is ``p``.  ``Cls = 1 - (#distinct predicted columns
    that are ever used) / m`` (rsbench).  0 = no collapse, ->1 = everything maps
    to a few predicted concepts.
    """
    m = len(confusion)
    if m == 0:
        return 0.0
    used_pred = set()
    for g in range(m):
        for p in range(m):
            if confusion[g][p] > 0:
                used_pred.add(p)
    return 1.0 - len(used_pred) / m


# ---------------------------------------------------------------------------
# #RS -- count of deterministic concept completions consistent with evidence
# ---------------------------------------------------------------------------

def count_reasoning_shortcuts(
    circuit,
    evidence: Mapping[str, bool],
    latent_atoms: Sequence[str],
) -> int:
    """Number of distinct Theta-consistent completions of ``latent_atoms``
    under the hard ``evidence``, computed exactly on the compiled SDD.

    This is the a-priori RS count (Marconato 2023 Thm 2 / rsbench countrss):
    how many deterministic ways the latent concepts can be set so the knowledge
    and the observed evidence are both satisfied.  ``>1`` means the task admits
    reasoning shortcuts; an independent model must commit to one of them.
    """
    latent = list(latent_atoms)
    seen: set[tuple[bool, ...]] = set()
    for model in circuit.models():
        if any(model.get(a) != v for a, v in evidence.items()):
            continue
        seen.add(tuple(bool(model[a]) for a in latent))
    return len(seen)


def enumerate_valid_modes(
    circuit,
    evidence: Mapping[str, bool],
    latent_atoms: Sequence[str],
) -> list[tuple[bool, ...]]:
    """Like :func:`count_reasoning_shortcuts` but returns the actual list of
    distinct latent completions (used by the mode-coverage metric)."""
    latent = list(latent_atoms)
    seen: set[tuple[bool, ...]] = set()
    for model in circuit.models():
        if any(model.get(a) != v for a, v in evidence.items()):
            continue
        seen.add(tuple(bool(model[a]) for a in latent))
    return sorted(seen)


# ---------------------------------------------------------------------------
# Mode coverage  --  joint distribution vs uniform-over-valid-modes
# ---------------------------------------------------------------------------

def _assignment_prob_factorised(
    marginals: Mapping[str, float],
    assignment: Sequence[bool],
    latent_atoms: Sequence[str],
) -> float:
    """Probability a factorised (independent) model assigns to one full
    latent assignment = product of per-atom Bernoulli marginals."""
    p = 1.0
    for atom, v in zip(latent_atoms, assignment):
        m = marginals[atom]
        p *= m if v else (1.0 - m)
    return p


def mode_coverage_tv(
    marginals: Mapping[str, float],
    valid_modes: Sequence[Sequence[bool]],
    latent_atoms: Sequence[str],
) -> float:
    """Total-variation distance between a factorised model's joint over the
    latent atoms and the uniform distribution over ``valid_modes``.

    TV = 1/2 ( sum_{valid m} | p_model(m) - 1/M |  +  mass_model(invalid) ),
    where ``mass_model(invalid) = 1 - sum_{valid m} p_model(m)``.  A perfectly
    mode-covering model scores 0; a model that collapses onto a single valid
    mode (the best an independent model can do, van Krieken 2025) scores
    ``1 - 1/M``.
    """
    M = len(valid_modes)
    if M == 0:
        return 1.0
    target = 1.0 / M
    valid_mass = 0.0
    diff = 0.0
    for mode in valid_modes:
        p = _assignment_prob_factorised(marginals, mode, latent_atoms)
        valid_mass += p
        diff += abs(p - target)
    invalid_mass = max(0.0, 1.0 - valid_mass)
    return 0.5 * (diff + invalid_mass)


def mode_coverage_tv_mixture(
    component_marginals: Sequence[Mapping[str, float]],
    weights: Sequence[float],
    valid_modes: Sequence[Sequence[bool]],
    latent_atoms: Sequence[str],
) -> float:
    """Mode-coverage TV for a mixture model: the joint over latent atoms is
    ``sum_k w_k * prod_j Bernoulli(marginals_k[j])``.  This lets a mixture of
    factorised heads (our JustWMC / SPL-style model) represent mass on several
    modes, which a single factorised model cannot."""
    M = len(valid_modes)
    if M == 0:
        return 1.0
    target = 1.0 / M
    valid_mass = 0.0
    diff = 0.0
    for mode in valid_modes:
        p = 0.0
        for w, marg in zip(weights, component_marginals):
            p += w * _assignment_prob_factorised(marg, mode, latent_atoms)
        valid_mass += p
        diff += abs(p - target)
    invalid_mass = max(0.0, 1.0 - valid_mass)
    return 0.5 * (diff + invalid_mass)


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------

def mean_std(values: Iterable[float]) -> tuple[float, float]:
    """Sample mean and (population) standard deviation."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        return (float("nan"), float("nan"))
    mu = sum(xs) / n
    if n == 1:
        return (mu, 0.0)
    var = sum((x - mu) ** 2 for x in xs) / n
    return (mu, math.sqrt(var))


def aggregate_seeds(per_seed: Sequence[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Given a list of ``{metric: value}`` dicts (one per seed), return
    ``{metric: {"mean": .., "std": .., "n": ..}}`` for every metric key."""
    if not per_seed:
        return {}
    keys = set()
    for d in per_seed:
        keys.update(d.keys())
    out: dict[str, dict[str, float]] = {}
    for k in sorted(keys):
        vals = [d[k] for d in per_seed if k in d and d[k] is not None]
        mu, sd = mean_std(vals)
        out[k] = {"mean": mu, "std": sd, "n": len(vals)}
    return out
