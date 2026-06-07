"""Chain-only SROIQ benchmark — isolates the property-chain feature.

A minimal three-individual ABox where the symbolic test is: does the
encoder infer the ``hasGrandparent`` atom from two ``hasParent`` edges
purely via the property-chain axiom

    hasParent ∘ hasParent ⊑ hasGrandparent ?

The kinship ontology in :mod:`experiments.run_kinship_sroiq` would test
the same chain at ``|D| = 3``, but the |D|=3 SDD compile of the full
kinship ontology does not terminate in five minutes on a laptop CPU
(transitivity + chain + domain/range axioms together blow up
PySDD).  This driver keeps just the chain axiom + the domain/range
hooks, giving a 7,800-node SDD that compiles in 0.2\\,s.

Setup: three individuals ``a, b, c`` with the ground-truth edges
``hasParent(c,b)`` and ``hasParent(b,a)``.  The chain axiom implies
``hasGrandparent(c,a)``; an Independent baseline cannot recover this
atom without seeing supervision on it, while WMC propagates the
constraint through the chain.

Run::

    .venv/bin/python experiments/run_chain_sroiq.py
"""

from __future__ import annotations

import json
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

ONTOLOGY_PATH = Path(__file__).resolve().parent / "ontologies" / "kinship_chain.ofn"
DOMAIN = ("a", "b", "c")

# Ground-truth role atoms in the synthetic world.
GT_ROLES: dict[tuple[str, str, str], bool] = {
    ("hasParent", "c", "b"): True,
    ("hasParent", "b", "a"): True,
    ("hasParent", "c", "a"): False,    # not a direct parent
    ("hasGrandparent", "c", "a"): True,  # ← the chain inference
    ("hasGrandparent", "a", "c"): False,
}


def atom(r: str, a: str, b: str) -> str:
    return f"{r}({a},{b})"


def build_circuit() -> tuple[object, WmcLayer, dict[str, int]]:
    t0 = time.time()
    o = load_ontology(ONTOLOGY_PATH).ontology
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    theory = ground(ctx, abox, DOMAIN, hooks=hooks)
    circuit = compile_to_sdd(theory)
    print(
        f"chain: |D|={len(DOMAIN)} atoms={len(circuit.atom_order)} "
        f"sdd={circuit.size()} mc={circuit.model_count():.2e} "
        f"compile={time.time()-t0:.2f}s",
        flush=True,
    )
    return circuit, WmcLayer(circuit=circuit), {a: i for i, a in enumerate(circuit.atom_order)}


# ---------------------------------------------------------------------------


@dataclass
class Example:
    features: torch.Tensor
    label: dict[str, bool]
    truth: dict[str, bool]


def make_example(flip_p: float, label_keep_p: float, rng: random.Random) -> Example:
    """Features = noisy values of the two *direct* edges. Labels reveal
    a uniformly-random subset of these direct edges; the grandparent
    atom is *never* supervised."""
    direct = [("hasParent", "c", "b"), ("hasParent", "b", "a")]
    feats = torch.zeros(len(direct))
    for i, k in enumerate(direct):
        bit = float(GT_ROLES[k])
        if rng.random() < flip_p:
            bit = 1.0 - bit
        feats[i] = bit
    truth = {atom(*k): v for k, v in GT_ROLES.items()}
    label: dict[str, bool] = {}
    for k in direct:
        name = atom(*k)
        if rng.random() < label_keep_p:
            label[name] = truth[name]
    return Example(features=feats, label=label, truth=truth)


def make_dataset(n: int, flip_p: float, label_keep_p: float, seed: int) -> list[Example]:
    rng = random.Random(seed)
    return [make_example(flip_p, label_keep_p, rng) for _ in range(n)]


# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    def __init__(self, in_dim: int, n_atoms: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_atoms),
        )

    def forward(self, x):
        return self.body(x)


def train_one(method: str, wmc: WmcLayer, atom_to_idx: dict[str, int],
              train: list[Example], *, epochs=15, batch=32, lr=1e-2,
              sl_weight=0.5, seed=0) -> Encoder:
    torch.manual_seed(seed)
    n_atoms = len(atom_to_idx)
    model = Encoder(in_dim=train[0].features.numel(), n_atoms=n_atoms)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train))); rng.shuffle(order)
        ep_loss = 0.0; n_seen = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            features = torch.stack([ex.features for ex in batch_examples])
            target = torch.zeros(len(ids), n_atoms)
            mask = torch.zeros(len(ids), n_atoms)
            for b, ex in enumerate(batch_examples):
                for name, v in ex.label.items():
                    if name not in atom_to_idx: continue
                    idx = atom_to_idx[name]
                    target[b, idx] = 1.0 if v else 0.0
                    mask[b, idx] = 1.0
            logits = model(features)
            loss = (bce(logits, target) * mask).sum() / mask.sum().clamp_min(1.0)
            if method == "wmc":
                probs = torch.sigmoid(logits)
                eps = torch.finfo(probs.dtype).tiny
                sl_total = torch.tensor(0.0)
                for b, ex in enumerate(batch_examples):
                    ev = {name: v for name, v in ex.label.items() if name in atom_to_idx}
                    if ev:
                        w = wmc.wmc_with_evidence(probs[b], ev)
                    else:
                        w = wmc(probs[b])
                    sl_total = sl_total + (-torch.log(w.clamp_min(eps)))
                loss = loss + sl_weight * (sl_total / max(len(batch_examples), 1))
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item() * len(ids); n_seen += len(ids)
        print(f"   ep {ep+1:>2}/{epochs}: loss={ep_loss/n_seen:.4f}", flush=True)
    return model


def evaluate(model: Encoder, wmc: WmcLayer, atom_to_idx: dict[str, int],
             examples: list[Example]) -> dict:
    model.eval()
    direct_c = direct_t = 0
    chain_c = chain_t = 0
    violations = 0
    n = len(examples)
    with torch.no_grad():
        for ex in examples:
            logits = model(ex.features.unsqueeze(0))[0]
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            for name, v in ex.truth.items():
                if name not in atom_to_idx: continue
                idx = atom_to_idx[name]
                hit = int(preds[idx].item() == float(v))
                if name.startswith("hasGrandparent"):
                    chain_c += hit; chain_t += 1
                else:
                    direct_c += hit; direct_t += 1
            w = wmc(probs.unsqueeze(0)).item()
            if w <= 1e-30:
                violations += 1
    return {
        "n": n,
        "direct_acc": direct_c / max(direct_t, 1),
        "chain_acc": chain_c / max(chain_t, 1),
        "violation_rate": violations / max(n, 1),
    }


def main(out_path: str | Path = "experiments/results/chain_sroiq.json") -> dict:
    circuit, wmc, atom_to_idx = build_circuit()
    train_d = make_dataset(n=128, flip_p=0.05, label_keep_p=0.7, seed=0)
    eval_d = make_dataset(n=64, flip_p=0.05, label_keep_p=0.7, seed=42)

    print("==> Independent", flush=True)
    t0 = time.time()
    m_ind = train_one("independent", wmc, atom_to_idx, list(train_d), seed=0)
    e_ind = evaluate(m_ind, wmc, atom_to_idx, eval_d)
    print(f"   train {time.time()-t0:.1f}s | {e_ind}", flush=True)

    print("==> WMC", flush=True)
    t0 = time.time()
    m_wmc = train_one("wmc", wmc, atom_to_idx, list(train_d), seed=0)
    e_wmc = evaluate(m_wmc, wmc, atom_to_idx, eval_d)
    print(f"   train {time.time()-t0:.1f}s | {e_wmc}", flush=True)

    out = {
        "n_atoms": len(circuit.atom_order),
        "sdd_size": circuit.size(),
        "model_count": circuit.model_count(),
        "independent": e_ind,
        "wmc": e_wmc,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}", flush=True)
    return out


if __name__ == "__main__":
    main()
