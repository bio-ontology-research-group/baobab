"""Disjunction-SROIQ benchmark — RS-genuine test of mixture-of-UCI.

Goal.  A SROIQ task where the *deployable* (marginal) prediction
of JustWMC measurably outperforms single-WMC.  The kinship
benchmark of `run_kinship_sroiq.py` is over-determining --- single
WMC and JustWMC-mix coincide on the per-feature axes there.  This
benchmark is designed so that the latent concept atoms admit *two*
Theta-consistent completions of equal a-priori plausibility, with
correlations between atoms within each mode that a factorised
(UCI) perception fundamentally cannot represent.

Setup.  See `experiments/ontologies/disjunction.ofn`.  Given an
``Animal(a)`` observation, exactly two completions of the latent
concept atoms `(Mammal, Bird, Pet, Wild)` are consistent:

    Mode A: ( Mammal=T, Bird=F, Pet=T, Wild=F )
    Mode B: ( Mammal=F, Bird=T, Pet=F, Wild=T )

Training data is balanced 50/50 between modes; supervision is
``Animal(a) = T`` only.  The features carry NO information about
which mode the example is in --- the perception is left to model
the marginal mode distribution.

Predictions.

  * **Single-WMC** is forced to commit to a single point estimate.
    Either it picks one mode (then it lives on a Theta-consistent
    assignment, WMC=1, but is wrong half the time --- NLL=infinity),
    or it learns the factorised uniform (μ=0.5 on each of the four
    latent atoms; calibrated marginals but the *joint* product
    places 0.0625 mass on each of 16 corners, of which only 2
    are Theta-consistent, so WMC=0.125 and NLL=-log(0.0625)~2.77).

  * **JustWMC** can encode the true mixture exactly: two heads
    pin the two modes deterministically, the categorical pi spreads
    50/50.  Joint mass lies entirely on the 2 Theta-consistent
    modes, WMC=1, NLL=-log(0.5)=0.69.

Metrics.

  * `joint_wmc`: WMC of the predicted distribution under Theta.
    1.0 if all mass is Theta-consistent; <1 means some mass leaks
    onto inconsistent corners.

  * `latent_nll`: average per-example negative log-likelihood of
    the latent ground-truth, taken over (Mammal, Bird, Pet, Wild).
    Lower is better; 0.69=log(2) is the optimum for a calibrated
    mixture over 2 modes.

  * `joint_brier`: Brier score against the true latent marginals
    (0.5 on each axis); 0 if the perception matches; positive
    otherwise.

Run::

    .venv/bin/python experiments/run_disjunction_sroiq.py
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from owl2dl_nesy.nesy.wmc_layer import WmcLayer
from owl2dl_nesy.sroiq import dlclauses as dlc
from owl2dl_nesy.sroiq.compile_sdd import compile_to_sdd
from owl2dl_nesy.sroiq.grounding import ground
from owl2dl_nesy.sroiq.normalisation import normalise
from owl2dl_nesy.sroiq.owl_loader import load_ontology

ONTOLOGY_PATH = Path(__file__).resolve().parent / "ontologies" / "disjunction.ofn"
DOMAIN: tuple[str, ...] = ("a", "b", "c")

# RS-relevant latent atoms: gender of the married couple (a, b) is
# coupled by Male ⊑ ∀marriedTo.Female; gender of c is independent.
# Four Theta-consistent modes (AM, AF, BM, BF).
LATENT_GENDER: tuple[str, ...] = (
    "Male(a)", "Female(a)", "Male(b)", "Female(b)", "Male(c)", "Female(c)",
)

# SROIQ-derived (deterministic) latent atoms — pinned by the
# observed evidence through inverse, hierarchy, and transitivity.
LATENT_DERIVED: tuple[str, ...] = (
    "hasParent(c,a)", "hasParent(c,b)",
    "hasAncestor(c,a)", "hasAncestor(c,b)",
)

LATENT_NAMES: tuple[str, ...] = LATENT_GENDER + LATENT_DERIVED

# Mode index: (a-gender, c-gender) ∈ {Male, Female}^2.
#   Mode AM = ( Male(a), Female(a)=F, Male(b)=F, Female(b)=T,
#                  Male(c)=T, Female(c)=F )
#   Mode AF = ( Male(a),                              Female(b),
#                  Female(c) )
#   Mode BM = ( Female(a), Male(b),     Male(c) )
#   Mode BF = ( Female(a), Male(b),     Female(c) )
# Derived atoms are the same in every mode:
#   hasParent(c,a) = T, hasParent(c,b) = T
#   hasAncestor(c,a) = T, hasAncestor(c,b) = T
_DERIVED_VALUES = {
    "hasParent(c,a)": True, "hasParent(c,b)": True,
    "hasAncestor(c,a)": True, "hasAncestor(c,b)": True,
}

def _build_mode(a_male: bool, c_male: bool) -> dict[str, bool]:
    return {
        "Male(a)":   a_male,    "Female(a)": not a_male,
        "Male(b)": not a_male,  "Female(b)":     a_male,
        "Male(c)":   c_male,    "Female(c)": not c_male,
        **_DERIVED_VALUES,
    }

MODES: dict[str, dict[str, bool]] = {
    "AM": _build_mode(a_male=True,  c_male=True),
    "AF": _build_mode(a_male=True,  c_male=False),
    "BM": _build_mode(a_male=False, c_male=True),
    "BF": _build_mode(a_male=False, c_male=False),
}


@dataclass
class Bundle:
    circuit: object
    wmc: WmcLayer
    atom_order: list[str]
    atom_to_idx: dict[str, int]
    latent_indices: list[int]
    feature_size: int


def build_circuit(verbose: bool = True) -> Bundle:
    t0 = time.time()
    o = load_ontology(ONTOLOGY_PATH).ontology
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    theory = ground(ctx, abox, DOMAIN, hooks=hooks)
    circuit = compile_to_sdd(theory)
    wmc = WmcLayer(circuit=circuit)
    atoms = list(circuit.atom_order)
    atom_to_idx = {a: i for i, a in enumerate(atoms)}
    latent_indices = [atom_to_idx[n] for n in LATENT_NAMES]
    if verbose:
        print(
            f"disjunction: atoms={len(atoms)} sdd={circuit.size()} "
            f"mc={circuit.model_count()} compile={time.time()-t0:.2f}s",
            flush=True,
        )
    # We give the perception 2 noisy bits as "features" --- they
    # carry no information about the mode, so the perception must
    # rely on the constraint to constrain its joint output.  This
    # is the worst-case scenario for IA-mismatch.
    return Bundle(
        circuit=circuit,
        wmc=wmc,
        atom_order=atoms,
        atom_to_idx=atom_to_idx,
        latent_indices=latent_indices,
        feature_size=2,
    )


@dataclass
class Example:
    features: torch.Tensor
    label: dict[str, bool]     # observed evidence (ABox)
    truth: dict[str, bool]     # full ground truth (mode-dependent)
    mode: str                  # 'AM' | 'AF' | 'BM' | 'BF'


# Observed evidence: Person + the three role assertions in the ABox.
_OBSERVED = {
    "Person(a)": True, "Person(b)": True, "Person(c)": True,
    "marriedTo(a,b)": True, "marriedTo(b,a)": True,   # symmetric closure
    "hasChild(a,c)": True, "hasChild(b,c)": True,
}


def make_example(rng: random.Random) -> Example:
    mode = rng.choice(list(MODES.keys()))
    feats = torch.tensor([rng.random(), rng.random()], dtype=torch.float32)
    truth = dict(_OBSERVED)
    truth.update(MODES[mode])
    label = dict(_OBSERVED)
    return Example(features=feats, label=label, truth=truth, mode=mode)


def make_dataset(n: int, seed: int) -> list[Example]:
    rng = random.Random(seed)
    return [make_example(rng) for _ in range(n)]


class Encoder(nn.Module):
    def __init__(self, in_dim: int, n_atoms: int, hidden: int = 32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_atoms),
        )

    def forward(self, x):
        return self.body(x)


class MixtureEncoder(nn.Module):
    """K-head mixture-of-UCI encoder; identical structure to the
    one used in `run_kinship_sroiq.py`."""

    def __init__(self, in_dim: int, n_atoms: int, K: int, hidden: int = 32):
        super().__init__()
        self.K = K
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, n_atoms) for _ in range(K)])
        self.selector = nn.Linear(hidden, K)

    def forward(self, x):
        h = self.body(x)
        logits = [head(h) for head in self.heads]
        pi_logits = self.selector(h)
        return logits, pi_logits


def _collate(examples: list[Example], bundle: Bundle):
    B = len(examples)
    n_atoms = len(bundle.atom_order)
    features = torch.stack([ex.features for ex in examples])
    target = torch.zeros(B, n_atoms)
    mask = torch.zeros(B, n_atoms)
    for b, ex in enumerate(examples):
        for name, v in ex.label.items():
            if name not in bundle.atom_to_idx:
                continue
            idx = bundle.atom_to_idx[name]
            target[b, idx] = 1.0 if v else 0.0
            mask[b, idx] = 1.0
    return features, target, mask


def _wmc_loss_for_batch(logits, batch_examples, bundle: Bundle) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    eps = torch.finfo(probs.dtype).tiny
    total = torch.tensor(0.0)
    for b, ex in enumerate(batch_examples):
        ev = {name: v for name, v in ex.label.items()
              if name in bundle.atom_to_idx}
        if ev:
            w = bundle.wmc.wmc_with_evidence(probs[b], ev)
        else:
            w = bundle.wmc(probs[b])
        total = total + (-torch.log(w.clamp_min(eps)))
    return total / max(len(batch_examples), 1)


def _just_wmc_loss_for_batch(
    logits_list, pi_logits, batch_examples, bundle: Bundle
) -> torch.Tensor:
    K = len(logits_list)
    probs_list = [torch.sigmoid(l) for l in logits_list]
    pi = torch.softmax(pi_logits, dim=-1)
    eps = torch.finfo(probs_list[0].dtype).tiny
    total = torch.tensor(0.0)
    for b, ex in enumerate(batch_examples):
        ev = {name: v for name, v in ex.label.items()
              if name in bundle.atom_to_idx}
        wmc_per_k = []
        for k in range(K):
            if ev:
                w = bundle.wmc.wmc_with_evidence(probs_list[k][b], ev)
            else:
                w = bundle.wmc(probs_list[k][b])
            wmc_per_k.append(w)
        wmc_stack = torch.stack(wmc_per_k)
        mixture_wmc = (pi[b] * wmc_stack).sum()
        total = total + (-torch.log(mixture_wmc.clamp_min(eps)))
    return total / max(len(batch_examples), 1)


def train_independent(bundle, train, *, epochs=40, batch=32, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    model = Encoder(in_dim=bundle.feature_size, n_atoms=len(bundle.atom_order))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0; n = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            feats, tgt, mask = _collate(batch_examples, bundle)
            logits = model(feats)
            loss = (bce(logits, tgt) * mask).sum() / mask.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item() * feats.shape[0]; n += feats.shape[0]
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"   ep {ep+1:>3}/{epochs}: loss={ep_loss/n:.4f}", flush=True)
    return model


def train_wmc(bundle, train, *, epochs=40, batch=32, lr=1e-2, sl_weight=1.0, seed=0):
    torch.manual_seed(seed)
    model = Encoder(in_dim=bundle.feature_size, n_atoms=len(bundle.atom_order))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0; n = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            feats, tgt, mask = _collate(batch_examples, bundle)
            logits = model(feats)
            label_term = (bce(logits, tgt) * mask).sum() / mask.sum().clamp_min(1.0)
            sl_term = _wmc_loss_for_batch(logits, batch_examples, bundle)
            loss = label_term + sl_weight * sl_term
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item() * feats.shape[0]; n += feats.shape[0]
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"   ep {ep+1:>3}/{epochs}: loss={ep_loss/n:.4f}", flush=True)
    return model


def _bernoulli_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    q = q.clamp(eps, 1.0 - eps)
    return p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (torch.log1p(-p) - torch.log1p(-q))


def train_just_wmc(bundle, train, *, K=4, epochs=40, batch=32, lr=1e-2,
                   sl_weight=1.0, diversity_weight: float = 0.5, seed=0):
    """JustWMC training with a BEARS-style KL-from-mean diversity term.

    The bare mixture loss `-log Σ_k π_k · WMC(...)` is permutation-
    invariant in the heads --- collapsed mixtures (all heads
    identical) achieve the same loss as fully-diverse ones.  The
    diversity term `-μ · (1/K) Σ_k KL(p_k || sg(p̄))` (Marconato
    et al. 2024) pushes each head away from the ensemble mean and
    breaks the symmetry, so the heads can land on distinct
    Θ-consistent modes when the data admits several.
    """
    torch.manual_seed(seed)
    model = MixtureEncoder(
        in_dim=bundle.feature_size,
        n_atoms=len(bundle.atom_order),
        K=K,
    )
    for k, head in enumerate(model.heads):
        head.weight.data.add_(torch.randn_like(head.weight.data) * 0.5 * (k + 1))
        head.bias.data.add_(torch.randn_like(head.bias.data) * 0.5 * (k + 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0; n = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            feats, tgt, mask = _collate(batch_examples, bundle)
            logits_list, pi_logits = model(feats)
            pi = torch.softmax(pi_logits, dim=-1)
            probs_list = [torch.sigmoid(l) for l in logits_list]
            # Per-head BCE weighted by π.
            label_term = torch.tensor(0.0)
            for k in range(K):
                lk_per_atom = bce(logits_list[k], tgt) * mask
                lk = lk_per_atom.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
                label_term = label_term + (pi[:, k] * lk).sum()
            label_term = label_term / feats.shape[0]
            # Mixture-WMC term.
            sl_term = _just_wmc_loss_for_batch(logits_list, pi_logits, batch_examples, bundle)
            # Diversity: push each head away from the running mean.
            mean_probs = torch.stack(probs_list).mean(dim=0).detach()
            diversity = torch.tensor(0.0)
            for k in range(K):
                diversity = diversity + _bernoulli_kl(probs_list[k], mean_probs).mean()
            diversity = diversity / K
            loss = label_term + sl_weight * sl_term - diversity_weight * diversity
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item() * feats.shape[0]; n += feats.shape[0]
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"   ep {ep+1:>3}/{epochs}: loss={ep_loss/n:.4f}", flush=True)
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class Metrics:
    n: int
    joint_wmc: float       # WMC of predicted joint distribution (1.0 = on-constraint)
    latent_nll: float      # mean -log p(latent_GT | x) per example
    joint_brier: float     # mean (predicted_prob_marginal - 0.5)^2 over latent atoms
    mode_accuracy: float   # how often argmax(latent) corresponds to a valid mode
    correct_mode_match: float  # how often argmax matches the GT mode


# True marginal of each latent atom over the four equiprobable modes.
TRUE_MARGINAL: dict[str, float] = {n: 0.5 for n in LATENT_GENDER}
TRUE_MARGINAL.update({n: 1.0 for n in LATENT_DERIVED})


def _marginal_brier(pred_probs: torch.Tensor, bundle: Bundle) -> float:
    """Brier of predicted marginals against the ground-truth marginals
    (0.5 on RS atoms, 1.0 on SROIQ-derived deterministic atoms)."""
    total = 0.0
    for name in LATENT_NAMES:
        p = pred_probs[bundle.atom_to_idx[name]].item()
        total += (p - TRUE_MARGINAL[name]) ** 2
    return total / len(LATENT_NAMES)


def _latent_nll(pred_probs: torch.Tensor, ex: Example, bundle: Bundle, eps: float = 1e-7) -> float:
    """-log p(latent_GT | x) under the predicted Bernoulli marginals."""
    total = 0.0
    for name in LATENT_NAMES:
        idx = bundle.atom_to_idx[name]
        p = float(pred_probs[idx].clamp(eps, 1.0 - eps).item())
        v = ex.truth[name]
        total -= math.log(p) if v else math.log(max(1.0 - p, eps))
    return total


def _is_valid_mode(latent_argmax: dict[str, bool]) -> bool:
    """True if the argmax assignment matches one of the four modes."""
    return any(all(latent_argmax[n] == v for n, v in mode.items())
               for mode in MODES.values())


def _match_gt_mode(latent_argmax: dict[str, bool], gt_mode: str) -> bool:
    return all(latent_argmax[n] == v for n, v in MODES[gt_mode].items())


def _joint_wmc(pred_probs: torch.Tensor, bundle: Bundle) -> float:
    """WMC of the predicted distribution under Theta."""
    return bundle.wmc(pred_probs.unsqueeze(0)).item()


def evaluate_independent_or_wmc(model: Encoder, bundle: Bundle, examples: list[Example]) -> Metrics:
    model.eval()
    nll_total = 0.0; brier_total = 0.0; wmc_total = 0.0
    valid_count = 0; gt_match_count = 0
    with torch.no_grad():
        for ex in examples:
            logits = model(ex.features.unsqueeze(0))[0]
            probs = torch.sigmoid(logits)
            nll_total += _latent_nll(probs, ex, bundle)
            brier_total += _marginal_brier(probs, bundle)
            wmc_total += _joint_wmc(probs, bundle)
            argmax = {n: probs[bundle.atom_to_idx[n]].item() > 0.5 for n in LATENT_NAMES}
            if _is_valid_mode(argmax):
                valid_count += 1
            if _match_gt_mode(argmax, ex.mode):
                gt_match_count += 1
    n = len(examples)
    return Metrics(
        n=n,
        joint_wmc=wmc_total / n,
        latent_nll=nll_total / n,
        joint_brier=brier_total / n,
        mode_accuracy=valid_count / n,
        correct_mode_match=gt_match_count / n,
    )


def evaluate_just_wmc(model: MixtureEncoder, bundle: Bundle, examples: list[Example]) -> Metrics:
    model.eval()
    nll_total = 0.0; brier_total = 0.0; wmc_total = 0.0
    valid_count = 0; gt_match_count = 0
    with torch.no_grad():
        for ex in examples:
            x = ex.features.unsqueeze(0)
            logits_list, pi_logits = model(x)
            pi = torch.softmax(pi_logits, dim=-1)[0]
            probs_list = [torch.sigmoid(l)[0] for l in logits_list]
            # Mixture marginal: Σ_k π_k * p_k
            mix_probs = torch.stack(probs_list) * pi.unsqueeze(-1)
            mix_probs = mix_probs.sum(dim=0)
            nll_total += _latent_nll(mix_probs, ex, bundle)
            brier_total += _marginal_brier(mix_probs, bundle)
            # WMC of the MIXTURE distribution: Σ_k π_k · WMC(p_k)
            wmc_per_k = [bundle.wmc(p.unsqueeze(0)).item() for p in probs_list]
            mix_wmc = sum(pi[k].item() * w for k, w in enumerate(wmc_per_k))
            wmc_total += mix_wmc
            argmax = {n: mix_probs[bundle.atom_to_idx[n]].item() > 0.5 for n in LATENT_NAMES}
            if _is_valid_mode(argmax):
                valid_count += 1
            if _match_gt_mode(argmax, ex.mode):
                gt_match_count += 1
    n = len(examples)
    return Metrics(
        n=n,
        joint_wmc=wmc_total / n,
        latent_nll=nll_total / n,
        joint_brier=brier_total / n,
        mode_accuracy=valid_count / n,
        correct_mode_match=gt_match_count / n,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _log(name: str, m: Metrics, secs: float) -> None:
    print(
        f"   {name:>14}: train {secs:5.1f}s | joint_wmc={m.joint_wmc:.3f}  "
        f"latent_nll={m.latent_nll:.3f}  brier={m.joint_brier:.3f}  "
        f"mode_acc={m.mode_accuracy:.3f}  gt_match={m.correct_mode_match:.3f}",
        flush=True,
    )


def main(out_path: str | Path = "experiments/results/disjunction_sroiq.json") -> dict:
    bundle = build_circuit()
    train = make_dataset(n=32, seed=0)
    eval_ = make_dataset(n=64, seed=42)
    from collections import Counter
    mode_counts = Counter(e.mode for e in eval_)
    print(f"   eval mode distribution: {dict(mode_counts)}", flush=True)

    print("==> Independent", flush=True)
    t0 = time.time()
    m_ind = train_independent(bundle, train, seed=0)
    e_ind = evaluate_independent_or_wmc(m_ind, bundle, eval_)
    _log("Independent", e_ind, time.time() - t0)

    print("==> WMC", flush=True)
    t0 = time.time()
    m_wmc = train_wmc(bundle, train, seed=0)
    e_wmc = evaluate_independent_or_wmc(m_wmc, bundle, eval_)
    _log("WMC", e_wmc, time.time() - t0)

    print("==> JustWMC (K=4)", flush=True)
    t0 = time.time()
    m_just = train_just_wmc(bundle, train, K=4, seed=0)
    e_just = evaluate_just_wmc(m_just, bundle, eval_)
    _log("JustWMC", e_just, time.time() - t0)

    out = {
        "n_atoms": len(bundle.atom_order),
        "sdd_size": bundle.circuit.size(),
        "model_count": bundle.circuit.model_count(),
        "independent": e_ind.__dict__,
        "wmc": e_wmc.__dict__,
        "just_wmc": e_just.__dict__,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)
    return out


if __name__ == "__main__":
    main()
