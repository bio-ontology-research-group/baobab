"""T1 — Cardinality-AtMost.

SROIQ benchmark: in a k-digit MNIST sequence, *at most one* digit is a 7.
The constraint is expressed as the SROIQ axiom

    Seq ⊑ ≤1 hasMember.Seven

over a fixed sequence individual ``s`` and per-position individuals
``p0,...,p{k-1}`` connected by ``hasMember``.

What this driver demonstrates
-----------------------------
A perception encoder maps each MNIST image to per-position softmax
logits over the 10 digit classes. The probability that position ``i``
is a 7 is read off as ``softmax(logits[i])[7]`` and projected onto the
SDD variable ``Seven(p_i)``. Two methods are trained on the same data:

* ``independent`` — pure per-position cross-entropy on observed labels;
  the symbolic constraint is ignored.
* ``wmc`` — same cross-entropy *plus* a Semantic Loss term that
  maximises the WMC of the constraint under the perception
  probabilities.

The headline numbers reported at eval time:

* **constraint_violation_rate** — fraction of test sequences whose
  argmax prediction contains more than one 7.
* **joint_nll** — ``-log P(all-positions-correct | images, constraint)``.
  Computed via the WMC layer with all positions' Seven evidence fixed
  to the ground truth.
* **marginal_acc** — per-position digit accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

from owl2dl_nesy.grounding.domain import Domain
from owl2dl_nesy.nesy.perception import MnistEncoder
from owl2dl_nesy.nesy.wmc_layer import WmcLayer
from owl2dl_nesy.sroiq import syntax as sx
from owl2dl_nesy.sroiq.cb_saturation import saturate
from owl2dl_nesy.sroiq.compile_sdd import compile_to_sdd
from owl2dl_nesy.sroiq.grounding import ground
from owl2dl_nesy.sroiq.normalisation import normalise


SEVEN_CLASS = 7
N_CLASSES = 10


# ---------------------------------------------------------------------------
# Ontology / circuit
# ---------------------------------------------------------------------------


def build_t1_circuit(k: int):
    """Build ``Seq ⊑ ≤1 hasMember.Seven`` over k positions."""
    Seq = sx.ConceptName("Seq")
    Seven = sx.ConceptName("Seven")
    O = sx.Ontology()
    O.add(sx.SubClassOf(Seq, sx.AtMost(1, "hasMember", Seven)))
    O.add(sx.ConceptAssertion(Seq, "s"))
    positions = tuple(f"p{i}" for i in range(k))
    for p in positions:
        O.add(sx.RoleAssertion("hasMember", "s", p))
    tbox, abox, hooks = normalise(O)
    sat = saturate(tbox)
    domain = Domain(("s",) + positions)
    theory = ground(sat.clauses, abox, domain, hooks=hooks)
    circuit = compile_to_sdd(theory)
    return circuit, theory, positions


def seven_atom_indices(circuit, positions):
    """Atom index (0-based) for ``Seven(p_i)`` per position."""
    return [circuit.atom_to_lit[f"Seven({p})"] - 1 for p in positions]


def project_softmax_to_atoms(class_logits, seven_idxs, n_atoms):
    """Place softmax[..., 7] at the ``Seven(p_i)`` atom positions.

    ``class_logits`` has shape ``(B, k, 10)``. Atoms not in
    ``seven_idxs`` default to 0.5 (uninformed) so the WMC layer
    treats them as unconstrained by perception.
    """
    B = class_logits.shape[0]
    probs = class_logits.new_full((B, n_atoms), 0.5)
    softmax_p = F.softmax(class_logits, dim=-1)
    for i, atom_idx in enumerate(seven_idxs):
        probs[:, atom_idx] = softmax_p[:, i, SEVEN_CLASS]
    return probs


# ---------------------------------------------------------------------------
# Data: constraint-consistent MNIST sequences
# ---------------------------------------------------------------------------


def _index_mnist_by_class(dataset):
    by_class = {c: [] for c in range(N_CLASSES)}
    for i in range(len(dataset)):
        _, label = dataset[i]
        by_class[int(label)].append(i)
    return by_class


class T1Sequences(Dataset):
    """k-length MNIST sequences with at most one 7."""

    def __init__(self, mnist, k, n_sequences, p_has_seven=0.5, seed=0):
        self.k = k
        self.n = n_sequences
        self.mnist = mnist
        self.by_class = _index_mnist_by_class(mnist)
        g = torch.Generator().manual_seed(seed)

        self.labels: list[list[int]] = []
        self.indices: list[list[int]] = []
        for _ in range(n_sequences):
            labs = torch.randint(0, N_CLASSES, (k,), generator=g).tolist()
            # Enforce ≤1 seven by replacing extras with 8 (arbitrary non-7).
            sevens = [j for j, x in enumerate(labs) if x == SEVEN_CLASS]
            if len(sevens) > 1:
                keep = sevens[
                    torch.randint(0, len(sevens), (1,), generator=g).item()
                ]
                for j in sevens:
                    if j != keep:
                        labs[j] = 8
            # Maybe remove any 7 with probability (1 - p_has_seven).
            if torch.rand((), generator=g).item() >= p_has_seven:
                for j in range(k):
                    if labs[j] == SEVEN_CLASS:
                        labs[j] = 8

            idxs = []
            for c in labs:
                pool = self.by_class[c]
                ii = torch.randint(0, len(pool), (1,), generator=g).item()
                idxs.append(pool[ii])
            self.labels.append(labs)
            self.indices.append(idxs)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        imgs = torch.stack(
            [self.mnist[j][0] for j in self.indices[i]], dim=0
        )  # (k, 1, 28, 28)
        lbls = torch.tensor(self.labels[i], dtype=torch.long)
        return imgs, lbls


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class PositionalMnistEncoder(torch.nn.Module):
    """Apply a shared MNIST CNN to each position in a (B,k,1,28,28) batch."""

    def __init__(self):
        super().__init__()
        self.mnist = MnistEncoder(n_concepts=N_CLASSES)

    def forward(self, x):
        B, k, C, H, W = x.shape
        out = self.mnist(x.reshape(B * k, C, H, W))
        return out.reshape(B, k, N_CLASSES)


# ---------------------------------------------------------------------------
# Training (both methods share the same supervised cross-entropy term)
# ---------------------------------------------------------------------------


def _sample_observed_mask(B, k, n_observed, generator):
    """Boolean mask (B, k); True = position is observed in supervision.

    When ``n_observed == 0`` no positions are supervised by per-position
    labels — the constraint is the only training signal (constraint-only
    regime, where Independent has nothing to learn from).
    """
    mask = torch.zeros(B, k, dtype=torch.bool)
    if n_observed <= 0:
        return mask
    for i in range(B):
        idx = torch.randperm(k, generator=generator)[:n_observed]
        mask[i, idx] = True
    return mask


def train_one(
    method_name: str,
    circuit,
    encoder: torch.nn.Module,
    seven_idxs: list[int],
    train_loader,
    epochs: int,
    lr: float,
    device: str,
    n_observed: int,
    sem_loss_weight: float = 1.0,
    seed: int = 0,
):
    torch.manual_seed(seed)
    n_atoms = circuit.num_atoms()
    layer = WmcLayer(circuit)
    encoder = encoder.to(device)
    opt = torch.optim.Adam(encoder.parameters(), lr=lr)

    g_mask = torch.Generator().manual_seed(seed + 1000)
    history = []
    for epoch in range(epochs):
        encoder.train()
        total = 0.0
        n_batches = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            B, k = labels.shape
            logits = encoder(images)  # (B, k, 10)
            # Cross-entropy on observed positions only
            obs = _sample_observed_mask(B, k, n_observed, g_mask).to(device)
            ce_full = F.cross_entropy(
                logits.reshape(B * k, N_CLASSES),
                labels.reshape(B * k),
                reduction="none",
            ).reshape(B, k)
            if obs.any():
                ce_loss = (ce_full * obs.float()).sum() / obs.float().sum().clamp_min(1.0)
            else:
                ce_loss = logits.new_zeros(())

            if method_name == "wmc":
                # Semantic loss: maximize WMC(constraint) under perception.
                atom_probs = project_softmax_to_atoms(logits, seven_idxs, n_atoms)
                sem_losses = []
                for i in range(B):
                    wmc = layer(atom_probs[i])
                    sem_losses.append(-torch.log(wmc.clamp_min(1e-30)))
                sem_loss = torch.stack(sem_losses).mean()
                loss = ce_loss + sem_loss_weight * sem_loss
            else:
                loss = ce_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            n_batches += 1
        avg = total / max(n_batches, 1)
        history.append(avg)
        print(f"  epoch {epoch + 1}/{epochs}: train_loss={avg:.4f}")

    return history


def evaluate(
    circuit,
    encoder: torch.nn.Module,
    seven_idxs: list[int],
    eval_loader,
    device: str,
):
    encoder.eval()
    layer = WmcLayer(circuit)
    n_atoms = circuit.num_atoms()

    total_marg_correct = 0
    total_positions = 0
    total_jointly_correct = 0
    total_examples = 0
    total_constraint_violations = 0
    total_joint_nll = 0.0
    total_seven_pos_acc = 0
    total_seven_pos = 0

    with torch.no_grad():
        for images, labels in eval_loader:
            images = images.to(device)
            labels = labels.to(device)
            B, k = labels.shape
            logits = encoder(images)
            preds = logits.argmax(dim=-1)  # (B, k)

            # Marginal accuracy
            total_marg_correct += int((preds == labels).sum().item())
            total_positions += B * k

            # Joint (all positions correct)
            total_jointly_correct += int((preds == labels).all(dim=-1).sum().item())
            total_examples += B

            # Constraint-violation rate
            n_pred_sevens = (preds == SEVEN_CLASS).sum(dim=-1)
            total_constraint_violations += int((n_pred_sevens > 1).sum().item())

            # Seven-position accuracy: where the true label is 7, did we get it?
            seven_mask = labels == SEVEN_CLASS
            total_seven_pos += int(seven_mask.sum().item())
            total_seven_pos_acc += int((preds[seven_mask] == SEVEN_CLASS).sum().item())

            # Conditional joint NLL of true Seven-status:
            # -log P(seven-vector = truth | constraint) =
            #   -log [ WMC(seven-evidence) / WMC(constraint) ].
            # The denominator (under the perception probabilities) cancels
            # the marginalisation over the free atoms in the SDD.
            atom_probs = project_softmax_to_atoms(logits, seven_idxs, n_atoms)
            for i in range(B):
                probs_clean = atom_probs[i].clone()
                wmc_denom = layer(probs_clean)
                probs_evi = atom_probs[i].clone()
                for j in range(k):
                    probs_evi[seven_idxs[j]] = (
                        1.0 if labels[i, j].item() == SEVEN_CLASS else 0.0
                    )
                wmc_num = layer(probs_evi)
                num = max(float(wmc_num.item()), 1e-30)
                den = max(float(wmc_denom.item()), 1e-30)
                total_joint_nll += -(math.log(num) - math.log(den))

    return dict(
        marginal_acc=total_marg_correct / max(total_positions, 1),
        joint_acc=total_jointly_correct / max(total_examples, 1),
        constraint_violation_rate=total_constraint_violations / max(total_examples, 1),
        joint_seven_nll=total_joint_nll / max(total_examples, 1),
        seven_recall=total_seven_pos_acc / max(total_seven_pos, 1),
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--k",
        type=int,
        default=4,
        help=(
            "sequence length. SROIQ ≤n grounding pulls in propositional "
            "equality + role-congruence theory over the per-example "
            "domain, which has O(k^3) ground clauses; k=4 compiles in "
            "~30s on a laptop, k=6+ blows up. Stick to small k for the "
            "first cut and revisit the encoding before scaling."
        ),
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--n-train", type=int, default=1024)
    p.add_argument("--n-eval", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-observed", type=int, default=4)
    p.add_argument("--sem-loss-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=["independent", "wmc"])
    p.add_argument(
        "--output", type=str, default="experiments/results/t1_atmost.json"
    )
    p.add_argument("--data-root", type=str, default="./data")
    args = p.parse_args()

    if args.smoke:
        args.epochs = 2
        args.n_train = 64
        args.n_eval = 32
        args.batch_size = 16

    print(f"Building T1 circuit (k={args.k})...")
    circuit, theory, positions = build_t1_circuit(args.k)
    print(
        f"  Circuit: {circuit.num_atoms()} atoms, "
        f"{circuit.size()} SDD nodes, "
        f"{circuit.model_count()} models"
    )
    seven_idxs = seven_atom_indices(circuit, positions)

    print("Loading MNIST...")
    mnist_train = torchvision.datasets.MNIST(
        root=args.data_root,
        train=True,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )
    mnist_test = torchvision.datasets.MNIST(
        root=args.data_root,
        train=False,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )

    print(f"Building sequences: {args.n_train} train, {args.n_eval} eval...")
    train_ds = T1Sequences(mnist_train, args.k, args.n_train, seed=args.seed)
    eval_ds = T1Sequences(mnist_test, args.k, args.n_eval, seed=args.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    results = {
        "config": vars(args),
        "circuit": dict(
            atoms=circuit.num_atoms(),
            sdd_nodes=circuit.size(),
            models=circuit.model_count(),
            positions=list(positions),
        ),
    }
    for method_name in args.methods:
        print(f"\n=== Method: {method_name} ===")
        encoder = PositionalMnistEncoder()
        history = train_one(
            method_name=method_name,
            circuit=circuit,
            encoder=encoder,
            seven_idxs=seven_idxs,
            train_loader=train_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            n_observed=args.n_observed,
            sem_loss_weight=args.sem_loss_weight,
            seed=args.seed,
        )
        metrics = evaluate(circuit, encoder, seven_idxs, eval_loader, device)
        print(f"  metrics: {metrics}")
        results[method_name] = dict(history=history, **metrics)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
