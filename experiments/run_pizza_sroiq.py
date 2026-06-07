"""Pizza-SROIQ benchmark — "A case for NeSy over OWL".

Loads the standard pedagogical Pizza ontology
(``third_party/hermit-reasoner/examples/ontologies/pizza.owl``),
projects it to a SROIQ-rich 28-concept subset (see
:mod:`owl2dl_nesy.sroiq.pizza_subset`), compiles the per-individual SDD,
and trains a small MLP encoder under two regimes:

* **Independent** — per-atom binary cross-entropy on the *observed*
  topping atoms only.
* **WMC** — Independent + the Semantic-Loss term
  :math:`-\\log\\mathrm{WMC}(\\Theta \\wedge \\mathrm{evidence})`.

The training supervision reveals only the 16 topping atoms.
Evaluation reports accuracy on:

* the observed topping atoms (a sanity check that perception fits),
* the four latent **pizza-class** atoms
  (``Margherita``, ``Capricciosa``, ``AmericanHot``, ``FourSeasons``),
* the latent **derived** atoms (``MeatyPizza``, ``CheeseyPizza``,
  ``RealItalianPizza``, ``InterestingPizza``, …).

Pizza-class atoms and derived-class atoms receive **no direct gradient**
under Independent. They can only be recovered by propagating topping
evidence through the OWL constraint — exactly the "useful NeSy with
just OWL" claim. WMC should win latent accuracy; Independent should
match the lower bound of "predict 0.5 with no signal" on those atoms.

Perception is intentionally a fake: each "image" is the true topping
vector with a per-bit flip rate. A real image encoder slotting into
the same loop is a drop-in change at :func:`make_features`. The
deliberately small dataset (default 256 train / 64 eval) keeps the
demo runnable on a laptop CPU.

Run::

    .venv/bin/python experiments/run_pizza_sroiq.py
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
from owl2dl_nesy.sroiq.pizza_subset import load_pizza_subset


# ---------------------------------------------------------------------------
# Per-pizza topping profiles
# ---------------------------------------------------------------------------
#
# These are read off the existential ``∃hasTopping.X`` axioms in the
# standard pizza.owl for each named pizza in the subset. The driver
# verifies them against the loaded ontology at runtime so a stale
# profile here cannot silently break the experiment.

PIZZA_TOPPINGS: dict[str, frozenset[str]] = {
    "Margherita": frozenset({
        "TomatoTopping", "MozzarellaTopping",
    }),
    "Capricciosa": frozenset({
        "AnchoviesTopping", "OliveTopping", "MozzarellaTopping",
        "TomatoTopping", "CaperTopping", "HamTopping",
    }),
    "AmericanHot": frozenset({
        "PeperoniSausageTopping", "MozzarellaTopping",
        "TomatoTopping", "JalapenoPepperTopping",
    }),
    "FourSeasons": frozenset({
        "CaperTopping", "MushroomTopping", "PeperoniSausageTopping",
        "TomatoTopping", "AnchoviesTopping", "OliveTopping",
        "MozzarellaTopping",
    }),
}

PIZZA_NAMES = tuple(sorted(PIZZA_TOPPINGS.keys()))

TOPPING_NAMES = (
    "AnchoviesTopping", "CaperTopping", "CheeseTopping", "HamTopping",
    "JalapenoPepperTopping", "MeatTopping", "MozzarellaTopping",
    "MushroomTopping", "OliveTopping", "PeperoniSausageTopping",
    "TomatoTopping", "VegetableTopping",
)

# Concept atoms we *evaluate* on. The pizza-class atoms and the
# derived-class atoms are entirely latent during training — they get
# *no* direct supervision.
LATENT_NAMES = (
    "Margherita", "Capricciosa", "AmericanHot", "FourSeasons",
    "NamedPizza", "Pizza", "MeatyPizza", "CheeseyPizza",
    "RealItalianPizza", "InterestingPizza", "NonVegetarianPizza",
)


# ---------------------------------------------------------------------------
# Theory build + circuit compilation
# ---------------------------------------------------------------------------


@dataclass
class TheoryBundle:
    """Everything the training loop needs from the symbolic side."""

    circuit: object
    wmc: WmcLayer
    atom_order: list[str]
    atom_to_idx: dict[str, int]
    topping_idx: list[int]
    latent_idx: list[int]


def build_circuit(verbose: bool = True) -> TheoryBundle:
    t0 = time.time()
    o = load_pizza_subset()
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    theory = ground(ctx, [], ("a",), hooks=hooks)
    circuit = compile_to_sdd(theory)
    wmc = WmcLayer(circuit=circuit)
    atoms = list(circuit.atom_order)
    atom_to_idx = {a: i for i, a in enumerate(atoms)}

    def _idx(name: str) -> int:
        # Atom encoded as "ConceptName(a)" in the grounded theory.
        return atom_to_idx[f"{name}(a)"]

    topping_idx = [_idx(t) for t in TOPPING_NAMES]
    latent_idx = [_idx(t) for t in LATENT_NAMES]

    if verbose:
        print(
            f"theory: {len(atoms)} atoms / sdd_size={circuit.size()} / "
            f"model_count={circuit.model_count():.2e} / "
            f"compile {time.time() - t0:.2f}s"
        )
    return TheoryBundle(
        circuit=circuit,
        wmc=wmc,
        atom_order=atoms,
        atom_to_idx=atom_to_idx,
        topping_idx=topping_idx,
        latent_idx=latent_idx,
    )


def verify_topping_profiles(_: TheoryBundle) -> None:
    """Sanity-check the hand-coded :data:`PIZZA_TOPPINGS` against the
    Pizza axioms. Fails loudly if the source ontology changes."""
    from owl2dl_nesy.sroiq import syntax as sx
    o = load_pizza_subset()
    expected: dict[str, set[str]] = {p: set() for p in PIZZA_NAMES}
    for ax in o.axioms:
        if not isinstance(ax, sx.SubClassOf):
            continue
        if not isinstance(ax.sub, sx.ConceptName):
            continue
        if ax.sub.name not in PIZZA_NAMES:
            continue
        sup = ax.sup
        if (
            isinstance(sup, sx.Exists)
            and isinstance(sup.role, str)
            and sup.role == "hasTopping"
            and isinstance(sup.filler, sx.ConceptName)
        ):
            expected[ax.sub.name].add(sup.filler.name)
    for p, observed in expected.items():
        declared = PIZZA_TOPPINGS[p]
        if observed != declared:
            raise RuntimeError(
                f"{p}: ontology says hasTopping={sorted(observed)} but "
                f"PIZZA_TOPPINGS says {sorted(declared)}"
            )


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------


@dataclass
class Example:
    """One training example.

    ``features`` is the noisy topping vector the encoder consumes
    (here the "image"). ``label`` is the **observed** ground-truth
    topping vector — a denoised version with one realistic detail:
    we restrict supervision to a uniform random subset of topping
    atoms (the rest are masked). Pizza-class atoms are never in the
    label.
    """

    features: torch.Tensor
    label: dict[str, bool]
    truth: dict[str, bool]


def make_features(truth: dict[str, bool], flip_p: float, rng: random.Random) -> torch.Tensor:
    """Noisy topping vector: each topping bit flips with probability ``flip_p``.

    The 12 toppings in :data:`TOPPING_NAMES` are stacked in their
    declaration order. Pizza-class atoms are *not* part of the input
    — they are exactly the things we are asking NeSy to infer.
    """
    out = torch.zeros(len(TOPPING_NAMES))
    for i, t in enumerate(TOPPING_NAMES):
        bit = float(truth.get(t, False))
        if rng.random() < flip_p:
            bit = 1.0 - bit
        out[i] = bit
    return out


def sample_truth(rng: random.Random) -> tuple[str, dict[str, bool]]:
    """Pick a pizza, build the deterministic atom dict.

    The dict spans the topping atoms plus the four pizza-class atoms.
    The other derived atoms in :data:`LATENT_NAMES` (``Pizza``,
    ``NamedPizza``, ``MeatyPizza``, …) are *implied* by the ontology
    and we pull their gold value from the explicit topping profile
    (e.g. ``CheeseyPizza ≡ Pizza ⊓ ∃hasTopping.CheeseTopping``).
    """
    p = rng.choice(PIZZA_NAMES)
    toppings = PIZZA_TOPPINGS[p]
    truth: dict[str, bool] = {t: (t in toppings) for t in TOPPING_NAMES}
    # Mark the pizza class.
    for q in PIZZA_NAMES:
        truth[q] = (q == p)
    # Implied: every named pizza is a NamedPizza and a Pizza.
    truth["NamedPizza"] = True
    truth["Pizza"] = True
    # MeatyPizza ≡ Pizza ⊓ ∃hasTopping.MeatTopping. The four pizzas in
    # the subset that contain Ham / PeperoniSausage qualify under the
    # ontology's MeatTopping ⊒ {HamTopping, PeperoniSausageTopping}
    # subsumptions; check via the explicit topping set.
    truth["MeatyPizza"] = any(
        t in toppings for t in ("HamTopping", "PeperoniSausageTopping")
    )
    truth["CheeseyPizza"] = "MozzarellaTopping" in toppings
    truth["RealItalianPizza"] = False  # no ∃hasCountryOfOrigin.{Italy} for these four
    truth["InterestingPizza"] = len(toppings) >= 3
    truth["NonVegetarianPizza"] = truth["MeatyPizza"]
    return p, truth


def make_dataset(
    n: int, flip_p: float, label_keep_p: float, seed: int
) -> list[Example]:
    """Construct ``n`` examples. ``label_keep_p`` is the per-topping
    probability that a topping atom is *revealed* in the label (the
    rest are masked, like missing-at-random supervision)."""
    rng = random.Random(seed)
    out: list[Example] = []
    for _ in range(n):
        _, truth = sample_truth(rng)
        feats = make_features(truth, flip_p, rng)
        label: dict[str, bool] = {}
        for t in TOPPING_NAMES:
            if rng.random() < label_keep_p:
                label[t] = truth[t]
        out.append(Example(features=feats, label=label, truth=truth))
    return out


# ---------------------------------------------------------------------------
# Encoder + training
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    """Tiny MLP: noisy topping vector → per-atom logit over all theory atoms."""

    def __init__(self, in_dim: int, n_atoms: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_atoms),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def _collate(
    examples: list[Example], bundle: TheoryBundle
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack a list of examples into (features, target, mask) tensors
    of shapes ``(B, in_dim)``, ``(B, n_atoms)``, ``(B, n_atoms)``."""
    B = len(examples)
    n_atoms = len(bundle.atom_order)
    features = torch.stack([ex.features for ex in examples])
    target = torch.zeros(B, n_atoms)
    mask = torch.zeros(B, n_atoms)
    for b, ex in enumerate(examples):
        for name, value in ex.label.items():
            idx = bundle.atom_to_idx[f"{name}(a)"]
            target[b, idx] = 1.0 if value else 0.0
            mask[b, idx] = 1.0
    return features, target, mask


def train_one(
    method: str,
    bundle: TheoryBundle,
    train: list[Example],
    *,
    epochs: int = 10,
    batch: int = 32,
    lr: float = 1e-2,
    sl_weight: float = 0.3,
    seed: int = 0,
    log_every: int = 1,
) -> Encoder:
    torch.manual_seed(seed)
    model = Encoder(in_dim=len(TOPPING_NAMES), n_atoms=len(bundle.atom_order))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        n_seen = 0
        for start in range(0, len(order), batch):
            batch_idx = order[start:start + batch]
            features, target, mask = _collate(
                [train[i] for i in batch_idx], bundle
            )
            logits = model(features)
            loss_label = (bce(logits, target) * mask).sum() / mask.sum().clamp_min(1.0)
            loss = loss_label
            if method == "wmc":
                # Batched unconditional semantic loss
                # :math:`-\log\WMC(\Theta \mid p_\theta)`. We avoid the
                # per-example evidence-conditioned variant here because
                # the Pizza SDD (∼80k nodes) makes the per-example
                # ``wmc_with_evidence`` loop too slow for a 128-example
                # / 10-epoch run on a laptop. The kinship benchmark
                # uses evidence-conditioned WMC (smaller SDD, fits
                # comfortably).
                probs = torch.sigmoid(logits)
                loss = loss + sl_weight * bundle.wmc.semantic_loss(probs).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * features.shape[0]
            n_seen += features.shape[0]
        if log_every and (ep + 1) % log_every == 0:
            print(
                f"   ep {ep+1:>2}/{epochs}: loss={ep_loss / max(n_seen, 1):.4f}",
                flush=True,
            )
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class Metrics:
    n_examples: int
    topping_acc: float
    pizza_class_acc: float
    latent_acc: float
    constraint_violation_rate: float
    mean_wmc: float


def evaluate(
    model: Encoder, bundle: TheoryBundle, examples: list[Example]
) -> Metrics:
    model.eval()
    topping_correct = 0
    topping_total = 0
    pizza_correct = 0
    pizza_total = 0
    latent_correct = 0
    latent_total = 0
    violations = 0
    wmc_sum = 0.0
    with torch.no_grad():
        for ex in examples:
            logits = model(ex.features.unsqueeze(0))[0]
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            # Topping accuracy on the ground-truth toppings.
            for t in TOPPING_NAMES:
                idx = bundle.atom_to_idx[f"{t}(a)"]
                topping_correct += int(preds[idx].item() == float(ex.truth[t]))
                topping_total += 1
            # Pizza-class accuracy (the four named pizzas, exactly one True).
            for p in PIZZA_NAMES:
                idx = bundle.atom_to_idx[f"{p}(a)"]
                pizza_correct += int(preds[idx].item() == float(ex.truth[p]))
                pizza_total += 1
            # Latent atom accuracy (every non-topping atom we track).
            for t in LATENT_NAMES:
                idx = bundle.atom_to_idx[f"{t}(a)"]
                latent_correct += int(preds[idx].item() == float(ex.truth[t]))
                latent_total += 1
            # Constraint check via WMC under hard MAP evidence on every
            # named-pizza atom (the encoder's commit). A 0-WMC means
            # the encoder has placed mass on a structurally impossible
            # combination.
            evidence: dict[str, bool] = {}
            for p in PIZZA_NAMES:
                idx = bundle.atom_to_idx[f"{p}(a)"]
                evidence[f"{p}(a)"] = preds[idx].item() > 0.5
            for t in TOPPING_NAMES:
                idx = bundle.atom_to_idx[f"{t}(a)"]
                evidence[f"{t}(a)"] = preds[idx].item() > 0.5
            wmc = bundle.wmc.wmc_with_evidence(probs.unsqueeze(0), evidence).item()
            if wmc <= 0.0:
                violations += 1
            wmc_sum += float(bundle.wmc(probs.unsqueeze(0)).item())
    return Metrics(
        n_examples=len(examples),
        topping_acc=topping_correct / max(topping_total, 1),
        pizza_class_acc=pizza_correct / max(pizza_total, 1),
        latent_acc=latent_correct / max(latent_total, 1),
        constraint_violation_rate=violations / max(len(examples), 1),
        mean_wmc=wmc_sum / max(len(examples), 1),
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main(out_path: str | Path = "experiments/results/pizza_sroiq.json") -> dict:
    bundle = build_circuit()
    verify_topping_profiles(bundle)

    train = make_dataset(n=128, flip_p=0.05, label_keep_p=0.5, seed=0)
    eval_data = make_dataset(n=64, flip_p=0.05, label_keep_p=0.5, seed=42)

    print("==> Independent")
    t0 = time.time()
    m_ind = train_one("independent", bundle, list(train), epochs=10, seed=0)
    e_ind = evaluate(m_ind, bundle, eval_data)
    print(
        f"   train {time.time()-t0:.1f}s | "
        f"topping={e_ind.topping_acc:.3f}  pizza={e_ind.pizza_class_acc:.3f}  "
        f"latent={e_ind.latent_acc:.3f}  viol={e_ind.constraint_violation_rate:.3f}  "
        f"WMC={e_ind.mean_wmc:.3e}"
    )

    print("==> WMC")
    t0 = time.time()
    m_wmc = train_one("wmc", bundle, list(train), epochs=10, seed=0)
    e_wmc = evaluate(m_wmc, bundle, eval_data)
    print(
        f"   train {time.time()-t0:.1f}s | "
        f"topping={e_wmc.topping_acc:.3f}  pizza={e_wmc.pizza_class_acc:.3f}  "
        f"latent={e_wmc.latent_acc:.3f}  viol={e_wmc.constraint_violation_rate:.3f}  "
        f"WMC={e_wmc.mean_wmc:.3e}"
    )

    out = {
        "n_atoms": len(bundle.atom_order),
        "sdd_size": bundle.circuit.size(),
        "model_count": bundle.circuit.model_count(),
        "independent": e_ind.__dict__,
        "wmc": e_wmc.__dict__,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}")
    return out


if __name__ == "__main__":
    main()
