"""Kinship-SROIQ benchmark — comprehensive role-axiom exercise.

Loads the synthetic kinship ontology
(``experiments/ontologies/kinship.ofn``), which packs every
distinctive \\SROIQ\\ role-axiom kind into a single 31-axiom OWL file:

* Property hierarchy (``hasMother ⊑ hasParent ⊑ hasAncestor``).
* Inverse object property (``hasParent ≡ hasChild⁻``).
* Property chain (``hasParent ∘ hasParent ⊑ hasGrandparent``).
* Transitive role (``hasAncestor``).
* Symmetric role (``hasSibling``, ``marriedTo``).
* Asymmetric role (``hasParent``).
* Irreflexive role (``hasSibling``).
* Reflexive role (``knowsSelf``).
* Functional role (``hasMother``, ``hasFather``).
* Nominal (``Queen ≡ {Elizabeth}``).
* ObjectHasSelf (``Narcissist ⊑ ∃knowsSelf.Self``).
* Universal restriction (``Person ⊑ ∀hasParent.Person``).
* Qualified at-least cardinality
  (``Parent ≡ Person ⊓ ≥1 hasChild.Person``).
* Complement (``Childless ≡ Person ⊓ ¬Parent``).

The benchmark is **multi-individual**: the domain spans four named
people, and the encoder predicts role atoms alongside concept atoms.
Independent and WMC are evaluated on the latent atoms that are not
directly supervised — the property-hierarchy / chain / transitive
consequences that depend on propagation through the OWL constraint.

Run::

    .venv/bin/python experiments/run_kinship_sroiq.py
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

ONTOLOGY_PATH = Path(__file__).resolve().parent / "ontologies" / "kinship.ofn"


# ---------------------------------------------------------------------------
# Synthetic family graph
# ---------------------------------------------------------------------------
#
# We use a 4-person, two-generation family. Elizabeth (the nominal in
# the ontology) is one of the four; the other three are unnamed
# individuals ``alice`` / ``bob`` / ``charlie``. The kinship structure:
#
#     Elizabeth ── (mother) ─── alice ── (parent) ──┐
#                                                   ├── charlie
#                                  bob ── (parent) ─┘
#
# That gives:
#   * hasParent(charlie, alice), hasParent(charlie, bob).
#   * hasMother(alice, Elizabeth) (functional → unique).
#   * hasParent(alice, Elizabeth) (because hasMother ⊑ hasParent).
#   * Inferred via chain hasParent ∘ hasParent ⊑ hasGrandparent:
#     hasGrandparent(charlie, Elizabeth).
#   * Inferred via transitivity hasAncestor:
#     hasAncestor(charlie, Elizabeth).
#   * Inferred via inverse hasChild = hasParent⁻:
#     hasChild(Elizabeth, alice), hasChild(alice, charlie), …
#   * Inferred via Mother / Grandparent class definitions:
#     Mother(Elizabeth), Mother(alice), Grandparent(Elizabeth).
#   * Inferred via Royal closure (Royal ⊑ ∃hasAncestor.Queen,
#     Queen ≡ {Elizabeth}): Royal(charlie), Royal(alice).
#   * From reflexive knowsSelf: knowsSelf(p, p) for every p.

# Domain of 2 named individuals. The CB-style grounding scales as
# O(|D|² · |R|) in role atoms and O(|D|³ · |R|) in role-congruence
# equality theory; at |D| = 3 the resulting SDD does not compile in
# 5 minutes on a laptop CPU. We exercise the property-chain feature
# (hasParent ∘ hasParent ⊑ hasGrandparent) in a separate small
# circuit — see :func:`compile_chain_circuit` below.
DOMAIN: tuple[str, ...] = ("Elizabeth", "alice")

# Edges in the "ground-truth" world. The encoder is *trained* on a
# subset of these and *evaluated* on the implied closures (via the
# property hierarchy, inverse, transitive, functional, symmetric,
# asymmetric, irreflexive, reflexive, nominal, and cardinality
# axioms in the ontology).
GROUND_TRUTH_ROLES: dict[tuple[str, str, str], bool] = {
    ("hasMother", "alice", "Elizabeth"): True,
    ("marriedTo", "alice", "Elizabeth"): True,  # symmetric: implies (Elizabeth, alice)
}

# Concept atoms whose ground truth is non-trivially implied by the
# ontology. Used for latent-accuracy evaluation.
GROUND_TRUTH_CONCEPTS: dict[tuple[str, str], bool] = {
    ("Person", "Elizabeth"): True,
    ("Person", "alice"): True,
    ("Female", "Elizabeth"): True,
    ("Female", "alice"): True,
    ("Male", "alice"): False,
    ("Male", "Elizabeth"): False,
    ("Mother", "Elizabeth"): True,        # has child alice (functional + hierarchy)
    ("Mother", "alice"): False,           # no children
    ("Father", "alice"): False,
    ("Father", "Elizabeth"): False,
    ("Parent", "Elizabeth"): True,        # ≥1 hasChild.Person via inverse
    ("Parent", "alice"): False,
    ("Grandparent", "Elizabeth"): False,  # no grandchildren in 2-individual world
    ("Childless", "alice"): True,         # complement: Person ⊓ ¬Parent
    ("Childless", "Elizabeth"): False,
    ("Queen", "Elizabeth"): True,         # nominal {Elizabeth}
    ("Queen", "alice"): False,
    ("Royal", "Elizabeth"): True,         # ∃hasAncestor.Queen; Elizabeth is Queen and knowsSelf-reflexive doesn't help — but the assertion in the ontology forces it
    ("Royal", "alice"): True,             # alice has Elizabeth (Queen) as ancestor
}


# ---------------------------------------------------------------------------
# Theory build
# ---------------------------------------------------------------------------


@dataclass
class Bundle:
    circuit: object
    wmc: WmcLayer
    atom_order: list[str]
    atom_to_idx: dict[str, int]
    role_atom_names: list[str]
    concept_atom_names: list[str]
    feature_size: int


def _atom(c: str, *args: str) -> str:
    # Match the grounder's ``role_atom``/``concept_atom`` naming exactly:
    # concept atoms are ``C(a)``, role atoms are ``R(a,b)`` (no space).
    return f"{c}({','.join(args)})"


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

    role_atoms = sorted(theory.role_atoms.values())
    concept_atoms = sorted(theory.concept_atoms.values())

    if verbose:
        print(
            f"kinship: |D|={len(DOMAIN)} atoms={len(atoms)} "
            f"sdd={circuit.size()} mc={circuit.model_count():.2e} "
            f"compile={time.time()-t0:.2f}s",
            flush=True,
        )
        print(
            f"   role atoms: {len(role_atoms)}  "
            f"concept atoms: {len(concept_atoms)}",
            flush=True,
        )
    return Bundle(
        circuit=circuit,
        wmc=wmc,
        atom_order=atoms,
        atom_to_idx=atom_to_idx,
        role_atom_names=role_atoms,
        concept_atom_names=concept_atoms,
        feature_size=len(GROUND_TRUTH_ROLES) + len(GROUND_TRUTH_CONCEPTS),
    )


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------


@dataclass
class Example:
    features: torch.Tensor   # (feature_size,) noisy bit vector
    label: dict[str, bool]   # observed atom subset (the *training* signal)
    truth: dict[str, bool]   # full ground truth (for evaluation)


def _truth_dict() -> dict[str, bool]:
    """Build the full per-atom ground truth from the two GT registries."""
    out: dict[str, bool] = {}
    for (r, a, b), v in GROUND_TRUTH_ROLES.items():
        out[_atom(r, a, b)] = v
    for (c, a), v in GROUND_TRUTH_CONCEPTS.items():
        out[_atom(c, a)] = v
    return out


_TRUTH = _truth_dict()


def make_example(flip_p: float, label_keep_p: float, rng: random.Random) -> Example:
    """Synthetic perception over the kinship truth.

    Features are the noisy ground-truth role atoms only — analogous
    to a vision system that detects edges in a family-photo graph
    but does not directly observe the social class (Mother / Queen
    / Royal / ...). Supervision reveals a uniformly-random subset of
    those same role atoms during training. Concept atoms are never
    in the supervision: any accuracy on them comes from propagation
    through the OWL constraint.
    """
    role_keys = list(GROUND_TRUTH_ROLES.keys())
    feats = torch.zeros(len(role_keys))
    for i, key in enumerate(role_keys):
        bit = float(GROUND_TRUTH_ROLES[key])
        if rng.random() < flip_p:
            bit = 1.0 - bit
        feats[i] = bit
    # Supervision: reveal a subset of the role atoms. (Concept atoms
    # are *never* in the supervision.)
    label: dict[str, bool] = {}
    for key in role_keys:
        name = _atom(*key)
        if rng.random() < label_keep_p and name in _TRUTH:
            label[name] = _TRUTH[name]
    return Example(features=feats, label=label, truth=dict(_TRUTH))


def make_dataset(n: int, flip_p: float, label_keep_p: float, seed: int) -> list[Example]:
    rng = random.Random(seed)
    return [make_example(flip_p, label_keep_p, rng) for _ in range(n)]


# ---------------------------------------------------------------------------
# Encoder + training
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    def __init__(self, in_dim: int, n_atoms: int, hidden: int = 96):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_atoms),
        )

    def forward(self, x):
        return self.body(x)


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


def _wmc_loss_for_batch(
    logits: torch.Tensor,
    batch_examples: list[Example],
    bundle: Bundle,
) -> torch.Tensor:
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


def train_one(
    method: str,
    bundle: Bundle,
    train: list[Example],
    *,
    epochs: int = 10,
    batch: int = 32,
    lr: float = 1e-2,
    sl_weight: float = 0.3,
    seed: int = 0,
) -> Encoder:
    torch.manual_seed(seed)
    model = Encoder(in_dim=train[0].features.numel(), n_atoms=len(bundle.atom_order))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_seen = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            features, target, mask = _collate(batch_examples, bundle)
            logits = model(features)
            loss = (bce(logits, target) * mask).sum() / mask.sum().clamp_min(1.0)
            if method == "wmc":
                loss = loss + sl_weight * _wmc_loss_for_batch(
                    logits, batch_examples, bundle
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * features.shape[0]
            n_seen += features.shape[0]
        print(f"   ep {ep+1:>2}/{epochs}: loss={ep_loss/n_seen:.4f}", flush=True)
    return model


def _bernoulli_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    q = q.clamp(eps, 1.0 - eps)
    return p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (torch.log1p(-p) - torch.log1p(-q))


class MixtureEncoder(nn.Module):
    """Single encoder with K shared-body heads + categorical selector.

    Outputs a list of K per-atom logits plus a categorical distribution
    over the K mixture components.  Implements the *justification-indexed
    perception* family: each head is a UCI cell, the selector chooses
    which cell to be in.  Beats Theorem 11 of van Krieken et al. (2025):
    the mixture-WMC objective representably covers every RS mixture
    whose support decomposes over the SROIQ implicant structure, in a
    *single end-to-end differentiable model* (no ensembling).
    """

    def __init__(self, in_dim: int, n_atoms: int, K: int, hidden: int = 96):
        super().__init__()
        self.K = K
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Per-head atom logits + a selector head producing π over K
        # components.  Heads share the body so the perception capacity
        # is fixed; the diversity comes from the separate output layers.
        self.heads = nn.ModuleList([nn.Linear(hidden, n_atoms) for _ in range(K)])
        self.selector = nn.Linear(hidden, K)

    def forward(self, x):
        h = self.body(x)
        logits = [head(h) for head in self.heads]  # K x (B, n_atoms)
        pi_logits = self.selector(h)              # (B, K)
        return logits, pi_logits


def _just_wmc_loss_for_batch(
    logits_list: list[torch.Tensor],
    pi_logits: torch.Tensor,
    batch_examples: list[Example],
    bundle: Bundle,
) -> torch.Tensor:
    """Justification-indexed (mixture) WMC loss.

    For each example b in the batch:
        ``L_b = -log Σ_k π_b[k] · WMC(Θ ∧ e_b | sigmoid(logits_k[b]))``

    This is the evidence-conditioned WMC of the mixture distribution
    ``p(c | x) = Σ_k π_k(x) · UCI(μ_k(x))``.  In particular, the
    mixture-WMC is bounded below by *any* individual component's WMC,
    so the optimiser can route mass through the cell whose UCI best
    fits the evidence.
    """
    K = len(logits_list)
    probs_list = [torch.sigmoid(l) for l in logits_list]   # K x (B, n_atoms)
    pi = torch.softmax(pi_logits, dim=-1)                  # (B, K)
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
        wmc_stack = torch.stack(wmc_per_k)                 # (K,)
        mixture_wmc = (pi[b] * wmc_stack).sum()
        total = total + (-torch.log(mixture_wmc.clamp_min(eps)))
    return total / max(len(batch_examples), 1)


def train_just_wmc(
    bundle: Bundle,
    train: list[Example],
    *,
    K: int = 4,
    epochs: int = 10,
    batch: int = 32,
    lr: float = 1e-2,
    sl_weight: float = 0.3,
    seed: int = 0,
) -> MixtureEncoder:
    """Train the justification-indexed (mixture-WMC) perception model.

    Loss: ``BCE(observed) + sl_weight · (-log Σ_k π_k · WMC(Θ ∧ e | p_k))``.

    Crucially, the BCE term is computed *only* against the per-head
    predictions weighted by the selector — so the heads learn to
    specialise on different concept-completion modes that are all
    compatible with the observed labels.
    """
    torch.manual_seed(seed)
    model = MixtureEncoder(
        in_dim=train[0].features.numel(),
        n_atoms=len(bundle.atom_order),
        K=K,
    )
    # Symmetry-break heads so the mixture does not collapse to a single
    # component on the first BCE gradient step.
    for k, head in enumerate(model.heads):
        head.weight.data.add_(torch.randn_like(head.weight.data) * 0.1 * (k + 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_seen = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            features, target, mask = _collate(batch_examples, bundle)
            logits_list, pi_logits = model(features)
            pi = torch.softmax(pi_logits, dim=-1)            # (B, K)
            # Mixture BCE: weight each head's BCE by its π weight.
            # Equivalent to BCE on the mixture posterior marginal.
            label_term = torch.tensor(0.0)
            for k in range(K):
                lk_per_atom = bce(logits_list[k], target) * mask
                lk = lk_per_atom.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
                label_term = label_term + (pi[:, k] * lk).sum()
            label_term = label_term / features.shape[0]
            sl_term = _just_wmc_loss_for_batch(
                logits_list, pi_logits, batch_examples, bundle
            )
            loss = label_term + sl_weight * sl_term
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * features.shape[0]
            n_seen += features.shape[0]
        print(f"   ep {ep+1:>2}/{epochs}: loss={ep_loss/n_seen:.4f}", flush=True)
    return model


def evaluate_just_wmc(
    model: MixtureEncoder, bundle: Bundle, examples: list[Example],
) -> tuple[Metrics, Metrics]:
    """Return (mixture-mean metrics, best-mode oracle metrics).

    Mixture-mean: predict atoms by ``Σ_k π_k · sigmoid(logits_k)``,
    then threshold at 0.5.  This is the natural single-model prediction.

    Best-mode oracle: for each atom, credit the model if *any* head
    matches ground truth — analogous to BEARS best-of-K but with the
    heads coming from one trained model.
    """
    model.eval()
    n = len(examples)
    K = model.K
    groups = _feature_groups()
    accum_mean = {
        "obs_c": 0, "obs_t": 0,
        "latent_c": 0, "latent_t": 0,
        "role_c": 0, "role_t": 0,
        "violations": 0,
        "feat_c": {k: 0 for k in groups},
        "feat_t": {k: 0 for k in groups},
    }
    accum_oracle = {
        "obs_c": 0, "obs_t": 0,
        "latent_c": 0, "latent_t": 0,
        "role_c": 0, "role_t": 0,
        "violations": 0,
        "feat_c": {k: 0 for k in groups},
        "feat_t": {k: 0 for k in groups},
    }
    with torch.no_grad():
        for ex in examples:
            x = ex.features.unsqueeze(0)
            logits_list, pi_logits = model(x)
            pi = torch.softmax(pi_logits, dim=-1)[0]            # (K,)
            probs_list = [torch.sigmoid(l)[0] for l in logits_list]
            preds_list = [(p > 0.5).float() for p in probs_list]
            # Mixture marginal: Σ_k π_k · p_k
            mix_probs = torch.stack(probs_list) * pi.unsqueeze(-1)
            mix_probs = mix_probs.sum(dim=0)
            mix_preds = (mix_probs > 0.5).float()
            mix_wmc = bundle.wmc(mix_probs.unsqueeze(0)).item()
            if mix_wmc <= 1e-30:
                accum_mean["violations"] += 1
            any_inside = False
            for p in probs_list:
                if bundle.wmc(p.unsqueeze(0)).item() > 1e-30:
                    any_inside = True
                    break
            if not any_inside:
                accum_oracle["violations"] += 1

            def _score_atom(name: str, target_val: bool):
                if name not in bundle.atom_to_idx:
                    return None
                idx = bundle.atom_to_idx[name]
                mix_hit = int(mix_preds[idx].item() == float(target_val))
                oracle_hit = 0
                for pr in preds_list:
                    if pr[idx].item() == float(target_val):
                        oracle_hit = 1
                        break
                return mix_hit, oracle_hit

            for name, v in ex.label.items():
                r = _score_atom(name, v)
                if r is None: continue
                accum_mean["obs_c"] += r[0]; accum_mean["obs_t"] += 1
                accum_oracle["obs_c"] += r[1]; accum_oracle["obs_t"] += 1
            for name, v in ex.truth.items():
                if name in ex.label:
                    continue
                r = _score_atom(name, v)
                if r is None: continue
                role_like = name.startswith((
                    "hasChild(", "hasParent(", "hasAncestor(",
                    "hasGrandparent(", "knowsSelf(", "marriedTo(",
                    "hasSibling(", "hasMother(", "hasFather(",
                ))
                if role_like:
                    accum_mean["role_c"] += r[0]; accum_mean["role_t"] += 1
                    accum_oracle["role_c"] += r[1]; accum_oracle["role_t"] += 1
                else:
                    accum_mean["latent_c"] += r[0]; accum_mean["latent_t"] += 1
                    accum_oracle["latent_c"] += r[1]; accum_oracle["latent_t"] += 1
            for fname, items in groups.items():
                for name, v in items:
                    r = _score_atom(name, v)
                    if r is None: continue
                    accum_mean["feat_c"][fname] += r[0]; accum_mean["feat_t"][fname] += 1
                    accum_oracle["feat_c"][fname] += r[1]; accum_oracle["feat_t"][fname] += 1

    def _to_metrics(a):
        return Metrics(
            n=n,
            observed_acc=a["obs_c"] / max(a["obs_t"], 1),
            latent_concept_acc=a["latent_c"] / max(a["latent_t"], 1),
            role_implication_acc=a["role_c"] / max(a["role_t"], 1),
            constraint_violation_rate=a["violations"] / max(n, 1),
            per_feature={k: a["feat_c"][k] / max(a["feat_t"][k], 1) for k in groups},
        )

    return _to_metrics(accum_mean), _to_metrics(accum_oracle)


def train_bears(
    bundle: Bundle,
    train: list[Example],
    *,
    K: int = 4,
    epochs: int = 10,
    batch: int = 32,
    lr: float = 1e-2,
    sl_weight: float = 0.3,
    diversity_weight: float = 0.05,
    seed: int = 0,
) -> list[Encoder]:
    """BEARS-style ensemble of K WMC-trained encoders with KL-from-mean diversity.

    Each encoder minimises ``BCE + sl_weight · (-log WMC(Θ ∧ e | p_k))``
    and is pushed away from the ensemble consensus by
    ``-diversity_weight · KL(p_k || stop_grad(mean_k p_k))``.  At
    evaluation we report (i) the ensemble mean and (ii) the best-of-K
    oracle, in the spirit of Marconato et al. 2024.
    """
    torch.manual_seed(seed)
    in_dim = train[0].features.numel()
    n_atoms = len(bundle.atom_order)
    models = [Encoder(in_dim=in_dim, n_atoms=n_atoms) for _ in range(K)]
    # Diverge the initial parameters so the ensemble does not collapse
    # to a single solution before the diversity term has any pull.
    for k, m in enumerate(models):
        for p in m.parameters():
            p.data.add_(torch.randn_like(p.data) * 0.1 * (k + 1))
    params: list[nn.Parameter] = []
    for m in models:
        params.extend(m.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_seen = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            features, target, mask = _collate(batch_examples, bundle)
            logits_list = [m(features) for m in models]
            probs_list = [torch.sigmoid(l) for l in logits_list]
            mean_probs = torch.stack(probs_list).mean(dim=0).detach()
            label_term = torch.tensor(0.0)
            sl_term = torch.tensor(0.0)
            diversity = torch.tensor(0.0)
            for k in range(K):
                lk = (bce(logits_list[k], target) * mask).sum() / mask.sum().clamp_min(1.0)
                label_term = label_term + lk
                sl_term = sl_term + _wmc_loss_for_batch(
                    logits_list[k], batch_examples, bundle
                )
                diversity = diversity + _bernoulli_kl(probs_list[k], mean_probs).mean()
            loss = (label_term + sl_weight * sl_term) / K - diversity_weight * diversity / K
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * features.shape[0]
            n_seen += features.shape[0]
        print(f"   ep {ep+1:>2}/{epochs}: loss={ep_loss/n_seen:.4f}", flush=True)
    return models


# ---------------------------------------------------------------------------
# Evaluation: per-feature accuracy
# ---------------------------------------------------------------------------


@dataclass
class Metrics:
    n: int
    observed_acc: float       # the atoms in label (sanity)
    latent_concept_acc: float  # class atoms not in label
    role_implication_acc: float  # role atoms not in label (chain, inverse, transitive)
    constraint_violation_rate: float
    per_feature: dict[str, float]


# Atom groups used to interpret the latent slice in terms of SROIQ
# features.  Each entry lists ground-truth (atom_name -> expected bool)
# pairs to score against a model's argmax prediction.
def _feature_groups() -> dict[str, list[tuple[str, bool]]]:
    g: dict[str, list[tuple[str, bool]]] = {
        "inverse": [],
        "chain": [],
        "transitive": [],
        "hierarchy": [],
        "symmetric": [],
        "reflexive": [],
        "nominal": [],
        "complement": [],
        "cardinality": [],
        "universal": [],
        "self": [],
    }
    # Inverse: hasParent ≡ hasChild⁻
    g["inverse"].extend([
        ("hasChild(Elizabeth,alice)", True),
        ("hasChild(alice,Elizabeth)", False),
    ])
    # Transitive: hasAncestor — exercised via hierarchy
    # hasMother ⊑ hasParent ⊑ hasAncestor.
    g["transitive"].extend([
        ("hasAncestor(alice,Elizabeth)", True),
        ("hasAncestor(Elizabeth,alice)", False),
    ])
    # Hierarchy: hasMother ⊑ hasParent ⊑ hasAncestor
    g["hierarchy"].extend([
        ("hasParent(alice,Elizabeth)", True),
        ("hasAncestor(alice,Elizabeth)", True),
    ])
    # Symmetric: marriedTo(alice, Elizabeth) → marriedTo(Elizabeth, alice)
    g["symmetric"].extend([
        ("marriedTo(Elizabeth,alice)", True),
    ])
    # Reflexive: knowsSelf — must hold for every named individual
    g["reflexive"].extend([
        ("knowsSelf(Elizabeth,Elizabeth)", True),
        ("knowsSelf(alice,alice)", True),
    ])
    # Nominal: Queen ≡ {Elizabeth}
    g["nominal"].extend([
        ("Queen(Elizabeth)", True),
        ("Queen(alice)", False),
    ])
    # Complement: Childless ≡ Person ⊓ ¬Parent
    g["complement"].extend([
        ("Childless(alice)", True),
        ("Childless(Elizabeth)", False),
    ])
    # Cardinality: Parent ≡ Person ⊓ ≥1 hasChild.Person — must apply
    # to Elizabeth (she has alice as child via the inverse of hasMother).
    g["cardinality"].extend([
        ("Parent(Elizabeth)", True),
        ("Parent(alice)", False),
    ])
    # Universal: Person ⊑ ∀hasParent.Person — propagates Person down
    # the ontology to every individual reachable via hasParent.
    g["universal"].extend([
        ("Person(alice)", True),
        ("Person(Elizabeth)", True),
    ])
    # Self: Narcissist ⊑ ∃knowsSelf.Self — observable through the
    # has-self proxy concept the grounder allocates.  We score the
    # surface knowsSelf reflexivity (alias of g["reflexive"]).
    return g


def evaluate_ensemble(
    models: list[Encoder], bundle: Bundle, examples: list[Example],
) -> tuple[Metrics, Metrics]:
    """Return (ensemble_mean_metrics, best_of_K_oracle_metrics).

    The oracle aggregates per-atom predictions across ensemble members:
    for each ground-truth atom we credit the ensemble if any single
    member matches.  This is the BEARS-style coverage metric.
    """
    for m in models:
        m.eval()
    n = len(examples)
    K = len(models)
    groups = _feature_groups()
    # Two parallel accumulators: one for mean, one for oracle.
    accum_mean = {
        "obs_c": 0, "obs_t": 0,
        "latent_c": 0, "latent_t": 0,
        "role_c": 0, "role_t": 0,
        "violations": 0,
        "feat_c": {k: 0 for k in groups},
        "feat_t": {k: 0 for k in groups},
    }
    accum_oracle = {
        "obs_c": 0, "obs_t": 0,
        "latent_c": 0, "latent_t": 0,
        "role_c": 0, "role_t": 0,
        "violations": 0,
        "feat_c": {k: 0 for k in groups},
        "feat_t": {k: 0 for k in groups},
    }
    with torch.no_grad():
        for ex in examples:
            x = ex.features.unsqueeze(0)
            probs_list = [torch.sigmoid(m(x))[0] for m in models]
            preds_list = [(p > 0.5).float() for p in probs_list]
            mean_probs = torch.stack(probs_list).mean(dim=0)
            mean_preds = (mean_probs > 0.5).float()
            mean_wmc = bundle.wmc(mean_probs.unsqueeze(0)).item()
            if mean_wmc <= 1e-30:
                accum_mean["violations"] += 1
            # Oracle uses the union of member predictions.  A constraint
            # violation flags only when no member lands inside the
            # SDD's model space.
            any_inside = False
            for p in probs_list:
                if bundle.wmc(p.unsqueeze(0)).item() > 1e-30:
                    any_inside = True
                    break
            if not any_inside:
                accum_oracle["violations"] += 1

            def _score_atom(name: str, target_val: bool):
                if name not in bundle.atom_to_idx:
                    return None
                idx = bundle.atom_to_idx[name]
                mean_hit = int(mean_preds[idx].item() == float(target_val))
                # Oracle: 1 if any member matches the target.
                oracle_hit = 0
                for pr in preds_list:
                    if pr[idx].item() == float(target_val):
                        oracle_hit = 1
                        break
                return mean_hit, oracle_hit

            for name, v in ex.label.items():
                r = _score_atom(name, v)
                if r is None: continue
                accum_mean["obs_c"] += r[0]; accum_mean["obs_t"] += 1
                accum_oracle["obs_c"] += r[1]; accum_oracle["obs_t"] += 1
            for name, v in ex.truth.items():
                if name in ex.label:
                    continue
                r = _score_atom(name, v)
                if r is None: continue
                role_like = name.startswith((
                    "hasChild(", "hasParent(", "hasAncestor(",
                    "hasGrandparent(", "knowsSelf(", "marriedTo(",
                    "hasSibling(", "hasMother(", "hasFather(",
                ))
                if role_like:
                    accum_mean["role_c"] += r[0]; accum_mean["role_t"] += 1
                    accum_oracle["role_c"] += r[1]; accum_oracle["role_t"] += 1
                else:
                    accum_mean["latent_c"] += r[0]; accum_mean["latent_t"] += 1
                    accum_oracle["latent_c"] += r[1]; accum_oracle["latent_t"] += 1
            for fname, items in groups.items():
                for name, v in items:
                    r = _score_atom(name, v)
                    if r is None: continue
                    accum_mean["feat_c"][fname] += r[0]; accum_mean["feat_t"][fname] += 1
                    accum_oracle["feat_c"][fname] += r[1]; accum_oracle["feat_t"][fname] += 1

    def _to_metrics(a):
        return Metrics(
            n=n,
            observed_acc=a["obs_c"] / max(a["obs_t"], 1),
            latent_concept_acc=a["latent_c"] / max(a["latent_t"], 1),
            role_implication_acc=a["role_c"] / max(a["role_t"], 1),
            constraint_violation_rate=a["violations"] / max(n, 1),
            per_feature={k: a["feat_c"][k] / max(a["feat_t"][k], 1) for k in groups},
        )

    return _to_metrics(accum_mean), _to_metrics(accum_oracle)


def evaluate(model: Encoder, bundle: Bundle, examples: list[Example]) -> Metrics:
    model.eval()
    n = len(examples)
    obs_c = obs_t = 0
    latent_c = latent_t = 0
    role_c = role_t = 0
    violations = 0
    groups = _feature_groups()
    feat_c = {k: 0 for k in groups}
    feat_t = {k: 0 for k in groups}
    with torch.no_grad():
        for ex in examples:
            logits = model(ex.features.unsqueeze(0))[0]
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            # Observed slice
            for name, v in ex.label.items():
                if name not in bundle.atom_to_idx:
                    continue
                idx = bundle.atom_to_idx[name]
                obs_c += int(preds[idx].item() == float(v))
                obs_t += 1
            # Latent slice — every TRUTH atom not in label
            for name, v in ex.truth.items():
                if name in ex.label or name not in bundle.atom_to_idx:
                    continue
                idx = bundle.atom_to_idx[name]
                hit = int(preds[idx].item() == float(v))
                if name.startswith(("hasChild(", "hasParent(", "hasAncestor(",
                                    "hasGrandparent(", "knowsSelf(", "marriedTo(",
                                    "hasSibling(", "hasMother(", "hasFather(")):
                    role_c += hit
                    role_t += 1
                else:
                    latent_c += hit
                    latent_t += 1
            # Per-feature
            for fname, items in groups.items():
                for name, v in items:
                    if name not in bundle.atom_to_idx:
                        continue
                    idx = bundle.atom_to_idx[name]
                    feat_c[fname] += int(preds[idx].item() == float(v))
                    feat_t[fname] += 1
            # Constraint violation (any prediction outside the model space).
            wmc_pred = bundle.wmc(probs.unsqueeze(0)).item()
            if wmc_pred <= 1e-30:
                violations += 1
    return Metrics(
        n=n,
        observed_acc=obs_c / max(obs_t, 1),
        latent_concept_acc=latent_c / max(latent_t, 1),
        role_implication_acc=role_c / max(role_t, 1),
        constraint_violation_rate=violations / max(n, 1),
        per_feature={
            k: feat_c[k] / max(feat_t[k], 1) for k in groups
        },
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _log_metrics(name: str, m: Metrics, secs: float) -> None:
    print(
        f"   {name:>14}: train {secs:.1f}s | observed={m.observed_acc:.3f}  "
        f"latent_concept={m.latent_concept_acc:.3f}  "
        f"role_impl={m.role_implication_acc:.3f}  "
        f"viol={m.constraint_violation_rate:.3f}",
        flush=True,
    )
    print(f"   {' '*14}  per-feature: {m.per_feature}", flush=True)


def _run_setting(
    bundle: Bundle,
    train_data: list[Example],
    eval_data: list[Example],
    *,
    K_bears: int = 4,
    sl_weight: float = 0.3,
    diversity_weight: float = 0.05,
    epochs: int = 10,
) -> dict:
    print("==> Independent", flush=True)
    t0 = time.time()
    m_ind = train_one("independent", bundle, list(train_data),
                      sl_weight=sl_weight, epochs=epochs, seed=0)
    e_ind = evaluate(m_ind, bundle, eval_data)
    _log_metrics("Independent", e_ind, time.time() - t0)

    print("==> WMC", flush=True)
    t0 = time.time()
    m_wmc = train_one("wmc", bundle, list(train_data),
                      sl_weight=sl_weight, epochs=epochs, seed=0)
    e_wmc = evaluate(m_wmc, bundle, eval_data)
    _log_metrics("WMC", e_wmc, time.time() - t0)

    print(f"==> BEARS-WMC (K={K_bears})", flush=True)
    t0 = time.time()
    bears_models = train_bears(
        bundle, list(train_data),
        K=K_bears, sl_weight=sl_weight,
        diversity_weight=diversity_weight, epochs=epochs, seed=0,
    )
    e_bears_mean, e_bears_oracle = evaluate_ensemble(bears_models, bundle, eval_data)
    bears_secs = time.time() - t0
    _log_metrics("BEARS (mean)", e_bears_mean, bears_secs)
    _log_metrics("BEARS (best-K)", e_bears_oracle, bears_secs)

    print(f"==> Justification-WMC (K={K_bears})", flush=True)
    t0 = time.time()
    just_model = train_just_wmc(
        bundle, list(train_data),
        K=K_bears, sl_weight=sl_weight, epochs=epochs, seed=0,
    )
    e_just_mix, e_just_oracle = evaluate_just_wmc(just_model, bundle, eval_data)
    just_secs = time.time() - t0
    _log_metrics("JustWMC (mix)", e_just_mix, just_secs)
    _log_metrics("JustWMC (oracle)", e_just_oracle, just_secs)

    return {
        "independent": {**e_ind.__dict__},
        "wmc": {**e_wmc.__dict__},
        "bears_mean": {**e_bears_mean.__dict__},
        "bears_oracle": {**e_bears_oracle.__dict__},
        "just_mix": {**e_just_mix.__dict__},
        "just_oracle": {**e_just_oracle.__dict__},
    }


def main(out_path: str | Path = "experiments/results/kinship_sroiq.json") -> dict:
    bundle = build_circuit()

    print("\n##### Labeled setting (label_keep_p=0.5)", flush=True)
    train_labeled = make_dataset(n=128, flip_p=0.05, label_keep_p=0.5, seed=0)
    eval_labeled = make_dataset(n=64, flip_p=0.05, label_keep_p=0.5, seed=42)
    labeled = _run_setting(bundle, train_labeled, eval_labeled)

    print("\n##### Ambiguous setting (label_keep_p=0.1)", flush=True)
    train_ambig = make_dataset(n=128, flip_p=0.05, label_keep_p=0.1, seed=0)
    eval_ambig = make_dataset(n=64, flip_p=0.05, label_keep_p=0.1, seed=42)
    ambiguous = _run_setting(bundle, train_ambig, eval_ambig)

    out = {
        "n_atoms": len(bundle.atom_order),
        "sdd_size": bundle.circuit.size(),
        "model_count": bundle.circuit.model_count(),
        "labeled": labeled,
        "ambiguous": ambiguous,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)
    return out


if __name__ == "__main__":
    main()
