"""Pizzaiolo-SROIQ: synthetically rendered images through the SROIQ compilation pipeline.

The Pizzaiolo dataset (Bourguin & Lewandowski 2023, CC-BY-4.0) provides
synthetically rendered pizza *images* labelled with a named type, base,
country, and a 16-topping vector. We compile a SROIQ ontology over that
exact vocabulary (``pizzaiolo_sroiq.ofn``, complement + disjunction on top
of the deterministic type->topping profiles) and drive it with a genuine
image encoder (a frozen ImageNet ResNet-18 backbone + a trainable linear
head). This is the concept-axis real-perception companion to MNIST-SROIQ:
it exercises classical complement (NonVegetarian == Pizza and not
Vegetarian) and genuine disjunction (SpicyPizza == one of four spicy
toppings) on real pixels.

Supervision reveals only the pizza-type one-hot; the 16 toppings and the
four property classes (Vegetarian / NonVegetarian / Spicy / RealFrench)
are never supervised and must be recovered by propagating the type label
through the ontology. Prior DL-to-circuit compilers report no real
perception; this is the point on which we depart from them.

Two methods:
  * ``independent`` -- BCE on the revealed pizza one-hot only.
  * ``wmc``         -- BCE + evidence-conditioned semantic loss.

Usage::

    PYTHONPATH=sroiq-nesy:owl2dl_nesy owl2dl_nesy/.venv/bin/python \
        sroiq-nesy/experiments/run_pizzaiolo_sroiq.py --seed 0 --epochs 12
"""

from __future__ import annotations

import argparse
import json
import os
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
from owl2dl_nesy.nesy.perception import PizzaCnnEncoder, PizzaResnetEncoder
from owl2dl_nesy.data.pizzaiolo import (
    load_pizzaiolo, load_image,
    supervision_for_pizza_type, ground_truth_for_pizza,
)
from owl2dl_nesy.ontologies.el.pizzaiolo import (
    DEFAULT_PIZZAS, TOPPING_ORDER, collect_property_classes,
)

ONTO = Path(__file__).resolve().parent / "ontologies" / "pizzaiolo_sroiq.ofn"
RESULTS = Path(__file__).resolve().parent / "results"
_HERE = Path(__file__).resolve()
DATA_ROOTS = [p for p in [
    Path(os.environ["PIZZAIOLO_DIR"]) if os.environ.get("PIZZAIOLO_DIR") else None,
    _HERE.parents[1] / "pizzaiolo_dataset",   # <repo>/pizzaiolo_dataset (standalone)
    _HERE.parents[2] / "pizzaiolo_dataset",   # workbench layout
    Path("/tmp/pz_extract/pizzaiolo_dataset"),
    Path("/tmp/pz_extract"),
] if p is not None]

PIZZAS = list(DEFAULT_PIZZAS)
PROPS = collect_property_classes(PIZZAS)          # NonVeg, RealFrench, Spicy, Veg
CONCEPTS = PIZZAS + list(TOPPING_ORDER) + PROPS    # encoder output layout
LATENT = list(TOPPING_ORDER) + PROPS               # never supervised


def _data_root() -> Path:
    for r in DATA_ROOTS:
        if (r / "csv" / "pizzaiolo_train.csv").exists():
            return r
    raise FileNotFoundError(f"pizzaiolo_dataset not found in {DATA_ROOTS}")


# ---------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------
@dataclass
class Bundle:
    circuit: object
    wmc: WmcLayer
    atom_order: list[str]
    atom_to_idx: dict[str, int]
    concept_atom: dict[str, int]   # concept name -> atom index (individual "a")


def build_circuit(verbose: bool = True) -> Bundle:
    t0 = time.time()
    o = load_ontology(ONTO).ontology
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    circuit = compile_to_sdd(ground(ctx, abox, ("a",), hooks=hooks))
    wmc = WmcLayer(circuit=circuit)
    atoms = list(circuit.atom_order)
    atom_to_idx = {a: i for i, a in enumerate(atoms)}
    concept_atom = {c: atom_to_idx[f"{c}(a)"] for c in CONCEPTS}
    if verbose:
        print(f"circuit: atoms={len(atoms)} sdd={circuit.size()} "
              f"models={circuit.model_count():.2e} compile={time.time()-t0:.2f}s")
    return Bundle(circuit, wmc, atoms, atom_to_idx, concept_atom)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Ex:
    image: torch.Tensor          # (3,224,224) imagenet-normed
    pizza: str
    label: dict[str, bool]       # supervised atoms (pizza one-hot)
    truth: dict[str, bool]       # full ground truth


def make_dataset(root: Path, split: str, imagenet_norm: bool, limit: int | None) -> list[Ex]:
    records = load_pizzaiolo(root, split=split, pizzas=PIZZAS)
    if limit:
        records = records[:limit]
    out: list[Ex] = []
    for r in records:
        img = load_image(r.image_path, imagenet_norm=imagenet_norm)
        label = supervision_for_pizza_type(r, PIZZAS)
        truth = ground_truth_for_pizza(r, PIZZAS)
        out.append(Ex(img, r.pizza_type, label, truth))
    return out


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def _make_encoder(kind: str, device: str):
    enc = (PizzaResnetEncoder if kind == "resnet" else PizzaCnnEncoder)(n_concepts=len(CONCEPTS))
    return enc.to(device)


def train_one(method: str, bundle: Bundle, train: list[Ex], *, encoder: str,
              epochs: int, batch: int, lr: float, sl_weight: float,
              seed: int, device: str):
    torch.manual_seed(seed)
    enc = _make_encoder(encoder, device)
    params = [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    eps = torch.finfo(torch.float32).tiny
    sup_idx = [CONCEPTS.index(p) for p in PIZZAS]  # supervised concept positions

    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            exs = [train[i] for i in idx]
            imgs = torch.stack([e.image for e in exs]).to(device)
            logits = enc(imgs)  # (B, n_concepts)

            # label term: BCE on pizza one-hot
            tgt = torch.zeros(len(exs), len(PIZZAS), device=device)
            for bi, e in enumerate(exs):
                for pj, p in enumerate(PIZZAS):
                    tgt[bi, pj] = 1.0 if e.label[f"{p}(a)"] else 0.0
            loss = bce(logits[:, sup_idx], tgt).mean()

            if method == "wmc":
                probs = imgs.new_full((len(exs), len(bundle.atom_order)), 0.5)
                sig = torch.sigmoid(logits)
                for ci, c in enumerate(CONCEPTS):
                    probs[:, bundle.concept_atom[c]] = sig[:, ci]
                # evidence: revealed pizza one-hot, per example
                ev = probs.clone()
                for bi, e in enumerate(exs):
                    for name, v in e.label.items():
                        ev[bi, bundle.atom_to_idx[name]] = 1.0 if v else 0.0
                w = bundle.wmc(ev)
                loss = loss + sl_weight * (-torch.log(w.clamp_min(eps))).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
    return enc


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------
@dataclass
class Metrics:
    n: int
    pizza_acc: float
    topping_acc: float
    property_acc: float
    latent_acc: float
    violation: float
    mean_wmc: float


@torch.no_grad()
def evaluate(enc, bundle: Bundle, exs: list[Ex], device: str) -> Metrics:
    enc.eval()
    pz_c = pz_t = top_c = top_t = pr_c = pr_t = lat_c = lat_t = viol = 0
    wmc_sum = 0.0
    for e in exs:
        sig = torch.sigmoid(enc(e.image.unsqueeze(0).to(device)))[0]
        pl = torch.stack([sig[CONCEPTS.index(p)] for p in PIZZAS])
        pred_pi = int(torch.argmax(pl).item())
        pred_p = PIZZAS[pred_pi]
        pz_c += int(pred_p == e.pizza); pz_t += 1
        for t in TOPPING_ORDER:
            pred = sig[CONCEPTS.index(t)].item() > 0.5
            ok = int(pred == e.truth[f"{t}(a)"]); top_c += ok; top_t += 1
            lat_c += ok; lat_t += 1
        for c in PROPS:
            pred = sig[CONCEPTS.index(c)].item() > 0.5
            ok = int(pred == e.truth[f"{c}(a)"]); pr_c += ok; pr_t += 1
            lat_c += ok; lat_t += 1
        # soft predicted distribution conditioned on the revealed pizza one-hot
        probs = sig.new_full((len(bundle.atom_order),), 0.5)
        for ci, c in enumerate(CONCEPTS):
            probs[bundle.concept_atom[c]] = sig[ci]
        wmc_sum += bundle.wmc.wmc_with_evidence(probs, e.label).item()
        # violation: clamp the MAP pizza identity (argmax one-hot) plus the
        # thresholded toppings, leaving property classes free, and check whether a
        # consistent completion survives. Independent's incoherent topping vector
        # admits no valid pizza far more often than WMC's.
        dec = sig.new_full((len(bundle.atom_order),), 0.5)
        for pj, p in enumerate(PIZZAS):
            dec[bundle.concept_atom[p]] = 1.0 if pj == pred_pi else 0.0
        for t in TOPPING_ORDER:
            dec[bundle.concept_atom[t]] = (sig[CONCEPTS.index(t)] > 0.5).float()
        w = bundle.wmc(dec).item()
        if w <= 0.0:
            viol += 1
    return Metrics(len(exs), pz_c/max(pz_t,1), top_c/max(top_t,1),
                   pr_c/max(pr_t,1), lat_c/max(lat_t,1),
                   viol/max(len(exs),1), wmc_sum/max(len(exs),1))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sl-weight", type=float, default=0.5)
    ap.add_argument("--encoder", choices=["resnet", "cnn"], default="resnet")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(RESULTS / "pizzaiolo_sroiq.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    bundle = build_circuit()
    root = _data_root()
    norm = args.encoder == "resnet"
    train = make_dataset(root, "train", norm, args.limit)
    ev = make_dataset(root, "test", norm, args.limit)
    print(f"data: train={len(train)} test={len(ev)} encoder={args.encoder}")

    out = {
        "seed": args.seed, "encoder": args.encoder,
        "n_atoms": len(bundle.atom_order), "sdd_size": bundle.circuit.size(),
        "model_count": bundle.circuit.model_count(),
        "n_train": len(train), "n_eval": len(ev), "epochs": args.epochs,
    }
    for method in ("independent", "wmc"):
        t0 = time.time()
        enc = train_one(method, bundle, train, encoder=args.encoder, epochs=args.epochs,
                        batch=args.batch, lr=args.lr, sl_weight=args.sl_weight,
                        seed=args.seed, device=args.device)
        m = evaluate(enc, bundle, ev, args.device)
        out[method] = {"pizza_acc": m.pizza_acc, "topping_acc": m.topping_acc,
                       "property_acc": m.property_acc, "latent_acc": m.latent_acc,
                       "violation": m.violation, "mean_wmc": m.mean_wmc}
        print(f"[seed {args.seed}] {method:11} {time.time()-t0:5.1f}s | "
              f"pizza={m.pizza_acc:.3f} topping={m.topping_acc:.3f} "
              f"prop={m.property_acc:.3f} latent={m.latent_acc:.3f} "
              f"viol={m.violation:.3f} wmc={m.mean_wmc:.2e}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
