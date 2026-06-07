"""MNIST-SROIQ: real-image perception through the SROIQ compilation pipeline.

Each example is a *pair* of real MNIST images ``(img_a, img_b)`` whose
digits satisfy ``digit(b) = (digit(a) + 1) mod 5`` (digits restricted to
0..4, a restricted-digit task in the style of rsbench's AddMod-K). The
successor edge ``succ(a,b)`` is asserted; the SROIQ ontology
``mnist_sroiq.ofn`` then couples the two digits through its universal,
inverse, transitive, functional, complement, disjunction, and qualified
number-restriction axioms.

The same per-image CNN (:class:`MnistEncoder`) runs once per image; its
per-concept logits are scattered into the SDD atom positions for ``a`` and
``b``. Supervision reveals a random subset of the *property* atoms
(Even/Odd/Prime/Composite) at their true values plus the structural
evidence ``succ(a,b)``, ``Number(a)``, ``Number(b)`` -- the *digit
identity is never supervised*. The encoder must recover both digits by
propagating the observed properties through the ontology.

This is the real-perception analogue of the synthetic Kinship benchmark:
it demonstrates that the SROIQ-to-SDD compilation drives a genuine image
encoder, not a hand-built feature vector (the point on which we depart
from prior DL-to-circuit compilers, which report no real perception).

Two methods:
  * ``independent`` -- BCE on revealed property atoms only (no ontology).
  * ``wmc``         -- BCE + evidence-conditioned semantic loss (eq. wmc-loss).

Usage::

    PYTHONPATH=sroiq-nesy:owl2dl_nesy owl2dl_nesy/.venv/bin/python \
        sroiq-nesy/experiments/run_mnist_sroiq.py --seed 0 --epochs 8
"""

from __future__ import annotations

import argparse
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
from owl2dl_nesy.nesy.perception import MnistEncoder

ONTO = Path(__file__).resolve().parent / "ontologies" / "mnist_sroiq.ofn"
RESULTS = Path(__file__).resolve().parent / "results"

DIGITS = ("Zero", "One", "Two", "Three", "Four")
N_DIGITS = len(DIGITS)
PROPS = ("Even", "Odd", "Prime", "Composite")
CONCEPTS = DIGITS + PROPS
INDIVIDUALS = ("a", "b")


def digit_props(d: int) -> dict[str, bool]:
    return {"Even": d % 2 == 0, "Odd": d % 2 == 1, "Prime": d in (2, 3), "Composite": d == 4}


# ---------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------
@dataclass
class Bundle:
    circuit: object
    wmc: WmcLayer
    n_atoms: int
    atom_to_idx: dict[str, int]
    concept_atom: dict[str, dict[str, int]]


def build_circuit(verbose: bool = True) -> Bundle:
    t0 = time.time()
    o = load_ontology(ONTO).ontology
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    circuit = compile_to_sdd(ground(ctx, abox, INDIVIDUALS, hooks=hooks))
    wmc = WmcLayer(circuit=circuit)
    atoms = list(circuit.atom_order)
    atom_to_idx = {a: i for i, a in enumerate(atoms)}
    concept_atom = {ind: {c: atom_to_idx[f"{c}({ind})"] for c in CONCEPTS} for ind in INDIVIDUALS}
    if verbose:
        print(f"circuit: atoms={len(atoms)} sdd={circuit.size()} "
              f"models={circuit.model_count():.2e} compile={time.time()-t0:.2f}s")
    return Bundle(circuit, wmc, len(atoms), atom_to_idx, concept_atom)


# ---------------------------------------------------------------------------
# Data -- everything precomputed into stacked tensors for speed
# ---------------------------------------------------------------------------
@dataclass
class Data:
    img_a: torch.Tensor       # (N,1,28,28)
    img_b: torch.Tensor
    tgt_a: torch.Tensor       # (N, n_concepts) BCE target (a)
    msk_a: torch.Tensor       # (N, n_concepts) BCE mask (a)
    tgt_b: torch.Tensor
    msk_b: torch.Tensor
    ev_val: torch.Tensor      # (N, n_atoms) evidence value (0/1)
    ev_msk: torch.Tensor      # (N, n_atoms) 1 where evidence is hard-clamped
    digit_a: torch.Tensor     # (N,) int
    digit_b: torch.Tensor


def _load_mnist(train: bool):
    from torchvision import datasets, transforms
    import os
    here = Path(__file__).resolve()
    candidates = [
        Path(os.environ["MNIST_DIR"]) if os.environ.get("MNIST_DIR") else None,
        here.parents[1] / "data",            # <repo>/data (standalone layout)
        here.parents[2] / "owl2dl_nesy" / "data",  # workbench layout
        Path.home() / "Public" / "data",
        Path.home() / ".cache" / "owl2dl_nesy" / "mnist",
    ]
    candidates = [c for c in candidates if c is not None]
    tf = transforms.ToTensor()
    for root in candidates:
        if (root / "MNIST" / "raw").exists():
            return datasets.MNIST(root=str(root), train=train, download=False, transform=tf)
    return datasets.MNIST(root=str(candidates[-1]), train=train, download=True, transform=tf)


def make_data(ds, n: int, keep_p: float, seed: int, bundle: Bundle) -> Data:
    rng = random.Random(seed)
    by = {d: [] for d in range(N_DIGITS)}
    for i, t in enumerate(ds.targets.tolist()):
        if t in by:
            by[t].append(i)
    nC = len(CONCEPTS)
    nA = bundle.n_atoms
    imgs_a, imgs_b = [], []
    tgt_a = torch.zeros(n, nC); msk_a = torch.zeros(n, nC)
    tgt_b = torch.zeros(n, nC); msk_b = torch.zeros(n, nC)
    ev_val = torch.zeros(n, nA); ev_msk = torch.zeros(n, nA)
    da_t = torch.zeros(n, dtype=torch.long); db_t = torch.zeros(n, dtype=torch.long)
    struct = {"succ(a,b)": True, "Number(a)": True, "Number(b)": True}
    for k in range(n):
        da = rng.randrange(N_DIGITS); db = (da + 1) % N_DIGITS
        imgs_a.append(ds[rng.choice(by[da])][0])
        imgs_b.append(ds[rng.choice(by[db])][0])
        da_t[k] = da; db_t[k] = db
        # structural evidence
        for name, v in struct.items():
            ev_val[k, bundle.atom_to_idx[name]] = 1.0 if v else 0.0
            ev_msk[k, bundle.atom_to_idx[name]] = 1.0
        # revealed properties (BCE supervision + WMC evidence)
        for ind, d, tgt, msk in (("a", da, tgt_a, msk_a), ("b", db, tgt_b, msk_b)):
            props = digit_props(d)
            for p in PROPS:
                if rng.random() < keep_p:
                    ci = CONCEPTS.index(p)
                    tgt[k, ci] = 1.0 if props[p] else 0.0
                    msk[k, ci] = 1.0
                    aidx = bundle.concept_atom[ind][p]
                    ev_val[k, aidx] = 1.0 if props[p] else 0.0
                    ev_msk[k, aidx] = 1.0
    return Data(torch.stack(imgs_a), torch.stack(imgs_b), tgt_a, msk_a, tgt_b, msk_b,
                ev_val, ev_msk, da_t, db_t)


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def _probs_from_logits(la, lb, bundle: Bundle) -> torch.Tensor:
    B = la.shape[0]
    probs = la.new_full((B, bundle.n_atoms), 0.5)
    sa, sb = torch.sigmoid(la), torch.sigmoid(lb)
    for ci, c in enumerate(CONCEPTS):
        probs[:, bundle.concept_atom["a"][c]] = sa[:, ci]
        probs[:, bundle.concept_atom["b"][c]] = sb[:, ci]
    return probs


def train_one(method: str, bundle: Bundle, d: Data, *, epochs: int, batch: int,
              lr: float, sl_weight: float, seed: int, device: str) -> MnistEncoder:
    torch.manual_seed(seed)
    enc = MnistEncoder(n_concepts=len(CONCEPTS)).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    eps = torch.finfo(torch.float32).tiny
    N = d.img_a.shape[0]
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, batch):
            idx = perm[s:s + batch]
            ia = d.img_a[idx].to(device); ib = d.img_b[idx].to(device)
            la = enc(ia); lb = enc(ib)
            ta = d.tgt_a[idx].to(device); ma = d.msk_a[idx].to(device)
            tb = d.tgt_b[idx].to(device); mb = d.msk_b[idx].to(device)
            denom = (ma.sum() + mb.sum()).clamp_min(1.0)
            loss = ((bce(la, ta) * ma).sum() + (bce(lb, tb) * mb).sum()) / denom
            if method == "wmc":
                probs = _probs_from_logits(la, lb, bundle)
                ev = d.ev_val[idx].to(device); em = d.ev_msk[idx].to(device)
                probs = probs * (1 - em) + ev * em
                w = bundle.wmc(probs)
                loss = loss + sl_weight * (-torch.log(w.clamp_min(eps))).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return enc


@dataclass
class Metrics:
    n: int; property_acc: float; digit_acc: float; latent_acc: float
    violation: float; mean_wmc: float


@torch.no_grad()
def evaluate(enc: MnistEncoder, bundle: Bundle, d: Data, device: str, batch: int = 256) -> Metrics:
    enc.eval()
    N = d.img_a.shape[0]
    digit_idx = [CONCEPTS.index(dc) for dc in DIGITS]
    prop_idx = [CONCEPTS.index(p) for p in PROPS]
    struct = ("succ(a,b)", "Number(a)", "Number(b)")
    prop_c = prop_t = dig_c = dig_t = lat_c = lat_t = viol = 0
    wmc_sum = 0.0
    for s in range(0, N, batch):
        sl = slice(s, min(s + batch, N))
        ia = d.img_a[sl].to(device); ib = d.img_b[sl].to(device)
        sa = torch.sigmoid(enc(ia)); sb = torch.sigmoid(enc(ib))
        B = sa.shape[0]
        for sig, dig in ((sa, d.digit_a[sl]), (sb, d.digit_b[sl])):
            dig = dig.to(device)
            for pi, p in zip(prop_idx, PROPS):
                pred = sig[:, pi] > 0.5
                gp = torch.tensor([digit_props(int(x))[p] for x in dig.tolist()], device=device)
                prop_c += int((pred == gp).sum()); prop_t += pred.numel()
            pred_d = torch.argmax(sig[:, digit_idx], dim=1)
            dig_c += int((pred_d == dig).sum()); dig_t += dig.numel()
            for di in range(N_DIGITS):
                pred = sig[:, digit_idx[di]] > 0.5
                truth = (dig == di)
                lat_c += int((pred == truth).sum()); lat_t += pred.numel()
        # soft predicted distribution conditioned on structural evidence
        probs = _probs_from_logits(sa, sb, bundle)
        sm = torch.zeros_like(probs)
        for name in struct:
            sm[:, bundle.atom_to_idx[name]] = 1.0
        soft = probs * (1 - sm) + sm
        wmc_sum += float(bundle.wmc(soft).sum())
        # violation: clamp the MAP digit identities (argmax one-hot for a and b)
        # plus the structural evidence, leaving every other atom free; the decode
        # is inconsistent (WMC == 0) exactly when the two decoded digits are not in
        # the successor relation the ontology forces.
        dec = probs.new_full(probs.shape, 0.5)
        for sig, ind in ((sa, "a"), (sb, "b")):
            pred_d = torch.argmax(sig[:, digit_idx], dim=1)
            for di, dc in enumerate(DIGITS):
                dec[:, bundle.concept_atom[ind][dc]] = (pred_d == di).float()
        dec = dec * (1 - sm) + sm
        w = bundle.wmc(dec)
        viol += int((w <= 0.0).sum())
    return Metrics(N, prop_c / max(prop_t, 1), dig_c / max(dig_t, 1),
                   lat_c / max(lat_t, 1), viol / max(N, 1), wmc_sum / max(N, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sl-weight", type=float, default=0.5)
    ap.add_argument("--keep-p", type=float, default=0.5)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(RESULTS / "mnist_sroiq.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    bundle = build_circuit()
    tr = _load_mnist(True); te = _load_mnist(False)
    train = make_data(tr, args.n_train, args.keep_p, args.seed, bundle)
    ev = make_data(te, args.n_eval, args.keep_p, 1000 + args.seed, bundle)

    out = {"seed": args.seed, "n_atoms": bundle.n_atoms, "sdd_size": bundle.circuit.size(),
           "model_count": bundle.circuit.model_count(), "keep_p": args.keep_p, "epochs": args.epochs}
    for method in ("independent", "wmc"):
        t0 = time.time()
        enc = train_one(method, bundle, train, epochs=args.epochs, batch=args.batch,
                        lr=args.lr, sl_weight=args.sl_weight, seed=args.seed, device=args.device)
        m = evaluate(enc, bundle, ev, args.device)
        out[method] = {"property_acc": m.property_acc, "digit_acc": m.digit_acc,
                       "latent_acc": m.latent_acc, "violation": m.violation,
                       "mean_wmc": m.mean_wmc}
        print(f"[seed {args.seed}] {method:11} {time.time()-t0:5.1f}s | "
              f"prop={m.property_acc:.3f} digit={m.digit_acc:.3f} "
              f"latent={m.latent_acc:.3f} viol={m.violation:.3f} wmc={m.mean_wmc:.2e}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
