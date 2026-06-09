"""Pizza-fragment: role-based SROIQ latent concept learning on real images.

A tiny, *compileable* fragment of the ontology shipped with the Pizzaiolo
dataset (``ontologies/pizzaiolo_frag.ofn``): three named topping individuals
(Ham=meat, Mushroom=vegetable, Jalapeno=vegetable+spicy) linked to a pizza
``a`` by the real ``hasTopping`` role, with the shipped Vegetarian / Spicy /
NonVegetarian definitions (``∃hasTopping.MeatTopping ⊑ NonVegetarianPizza``,
``Pizza ⊓ ¬NonVegetarianPizza ⊑ VegetarianPizza``,
``∃hasTopping.SpicyTopping ⊑ SpicyPizza``).

The full shipped ontology (16 toppings, 90 existentials) does NOT compile to an
SDD; even this fragment compiles only because the grounder now (i) prunes role
atoms by ``hasTopping``'s declared domain/range (Pizza -> PizzaTopping: 3 role
atoms, not |Δ|²) and (ii) skips the cubic equality theory the fragment does not
need.  It is a deliberately small demonstration that the same pipeline drives a
real ResNet through a genuine *role-based* SROIQ ontology, not only MNIST.

A frozen ImageNet ResNet-18 reads each pizza image and predicts the three
``hasTopping(a, t)`` role atoms (supervised by the dataset's topping labels)
and the three pizza-property classes; the property classes are never directly
supervised and are recovered through the ontology by the WMC loss, where an
independent perception sits at chance.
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

from baobab.nesy.wmc_layer import WmcLayer
from baobab.nesy.perception import PizzaResnetEncoder
from baobab.sroiq import dlclauses as dlc
from baobab.sroiq.compile_sdd import compile_to_sdd
from baobab.sroiq.grounding import ground
from baobab.sroiq.normalisation import normalise
from baobab.sroiq.owl_loader import load_ontology
from baobab.data.pizzaiolo import load_pizzaiolo, load_image

ONTO = Path(__file__).resolve().parent / "ontologies" / "pizzaiolo_frag.ofn"
RESULTS = Path(__file__).resolve().parent / "results"

TOPPINGS = ("HamTopping", "JalapenoPepperTopping")
TOP_IND = {"HamTopping": "tHam", "JalapenoPepperTopping": "tJalapenoPepper"}
PROPS = ("VegetarianPizza", "NonVegetarianPizza", "SpicyPizza")
CONCEPTS = TOPPINGS + PROPS          # 6 ResNet outputs: 3 toppings + 3 properties
INDIVIDUALS = ("a",) + tuple(TOP_IND.values())


def gt_props(toppings: dict[str, bool]) -> dict[str, bool]:
    nonveg = bool(toppings.get("HamTopping", False))            # has a meat topping
    spicy = bool(toppings.get("JalapenoPepperTopping", False))  # has a spicy topping
    return {"NonVegetarianPizza": nonveg, "VegetarianPizza": not nonveg, "SpicyPizza": spicy}


@dataclass
class Bundle:
    circuit: object
    wmc: WmcLayer
    n_atoms: int
    atom_to_idx: dict[str, int]
    concept_atom: dict[str, int]     # concept (topping/property) -> circuit atom index


def build_circuit(verbose: bool = True) -> Bundle:
    t0 = time.time()
    o = load_ontology(ONTO).ontology
    tbox, abox, hooks = normalise(o)
    ctx = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    # hasTopping only connects the pizza to topping individuals (its declared
    # domain/range), so the grounder allocates 3 role atoms, not |Δ|².
    rt = {"hasTopping": (frozenset({"a"}), frozenset(TOP_IND.values()))}
    # NonVegetarian / Spicy are closed qualified existentials over the named
    # toppings, so the grounder materialises the exact biconditional and the
    # latent classes are recoverable in both directions.
    cq = [("NonVegetarianPizza", "hasTopping", "MeatTopping"),
          ("SpicyPizza", "hasTopping", "SpicyTopping")]
    circuit = compile_to_sdd(ground(ctx, abox, INDIVIDUALS, hooks=hooks,
                                    role_typing=rt, with_equality=False, closed_qexists=cq))
    wmc = WmcLayer(circuit=circuit)
    atoms = list(circuit.atom_order)
    atom_to_idx = {a: i for i, a in enumerate(atoms)}
    concept_atom = {}
    for t in TOPPINGS:
        concept_atom[t] = atom_to_idx[f"hasTopping(a,{TOP_IND[t]})"]
    for p in PROPS:
        concept_atom[p] = atom_to_idx[f"{p}(a)"]
    if verbose:
        print(f"circuit: atoms={len(atoms)} sdd={circuit.size()} "
              f"models={circuit.model_count():.2e} compile={time.time()-t0:.2f}s")
    return Bundle(circuit, wmc, len(atoms), atom_to_idx, concept_atom)


@dataclass
class Data:
    img: torch.Tensor       # (N, 3, H, W)
    tgt: torch.Tensor       # (N, 6) BCE target
    msk: torch.Tensor       # (N, 6) BCE mask (only toppings supervised)
    ev_val: torch.Tensor    # (N, n_atoms)
    ev_msk: torch.Tensor
    gt: torch.Tensor        # (N, 6) ground truth (toppings + properties)


def make_data(recs, keep_p, seed, bundle) -> Data:
    rng = random.Random(seed)
    n = len(recs)
    imgs = []
    tgt = torch.zeros(n, len(CONCEPTS)); msk = torch.zeros(n, len(CONCEPTS))
    ev_val = torch.zeros(n, bundle.n_atoms); ev_msk = torch.zeros(n, bundle.n_atoms)
    gt = torch.zeros(n, len(CONCEPTS))
    for k, r in enumerate(recs):
        imgs.append(load_image(Path(r.image_path), imagenet_norm=True))
        gp = gt_props(r.toppings)
        for j, c in enumerate(CONCEPTS):
            present = bool(r.toppings.get(c, False)) if c in TOPPINGS else gp[c]
            gt[k, j] = 1.0 if present else 0.0
        # supervise only the toppings (the property classes stay latent)
        for j, t in enumerate(TOPPINGS):
            if rng.random() < keep_p:
                present = bool(r.toppings.get(t, False))
                tgt[k, j] = 1.0 if present else 0.0; msk[k, j] = 1.0
                idx = bundle.concept_atom[t]
                ev_val[k, idx] = 1.0 if present else 0.0; ev_msk[k, idx] = 1.0
    return Data(torch.stack(imgs), tgt, msk, ev_val, ev_msk, gt)


def _probs(logits, bundle):
    B = logits.shape[0]
    p = logits.new_full((B, bundle.n_atoms), 0.5)
    s = torch.sigmoid(logits)
    for j, c in enumerate(CONCEPTS):
        p[:, bundle.concept_atom[c]] = s[:, j]
    return p


def train(method, bundle, d, *, epochs, batch, lr, sl_weight, seed, device):
    torch.manual_seed(seed)
    enc = PizzaResnetEncoder(n_concepts=len(CONCEPTS)).to(device)
    opt = torch.optim.Adam([p for p in enc.parameters() if p.requires_grad], lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    eps = torch.finfo(torch.float32).tiny
    N = d.img.shape[0]; g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, batch):
            idx = perm[s:s + batch]
            lo = enc(d.img[idx].to(device))
            ta = d.tgt[idx].to(device); ma = d.msk[idx].to(device)
            loss = (bce(lo, ta) * ma).sum() / ma.sum().clamp_min(1.0)
            if method == "wmc":
                pr = _probs(lo, bundle)
                ev = d.ev_val[idx].to(device); em = d.ev_msk[idx].to(device)
                pr = pr * (1 - em) + ev * em
                w = bundle.wmc(pr)
                loss = loss + sl_weight * (-torch.log(w.clamp_min(eps))).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return enc


@torch.no_grad()
def evaluate(enc, bundle, d, device, batch=128):
    enc.eval(); N = d.img.shape[0]
    top_c = top_t = prop_c = prop_t = viol = 0
    for s in range(0, N, batch):
        sl = slice(s, min(s + batch, N))
        sg = torch.sigmoid(enc(d.img[sl].to(device)))
        gt = d.gt[sl].to(device)
        nt=len(TOPPINGS)
        for j in range(nt):                     # topping perception accuracy
            pred = sg[:, j] > 0.5
            top_c += int((pred == (gt[:, j] > 0.5)).sum()); top_t += pred.numel()
        for j in range(nt, len(CONCEPTS)):     # latent property recovery
            pred = sg[:, j] > 0.5
            prop_c += int((pred == (gt[:, j] > 0.5)).sum()); prop_t += pred.numel()
        # violation: MAP decode (all 6) consistent with the ontology?
        dec = sg.new_full((sg.shape[0], bundle.n_atoms), 0.5)
        for j, c in enumerate(CONCEPTS):
            dec[:, bundle.concept_atom[c]] = (sg[:, j] > 0.5).float()
        viol += int((bundle.wmc(dec) <= 0.0).sum())
    return {"topping_acc": top_c / max(top_t, 1),
            "property_acc": prop_c / max(prop_t, 1),
            "violation": viol / max(N, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sl-weight", type=float, default=0.5)
    ap.add_argument("--keep-p", type=float, default=0.5)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-eval", type=int, default=600)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(RESULTS / "pizza_frag.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    bundle = build_circuit()
    root = args.data_root or os.environ.get("PIZZAIOLO_DIR")
    if not root:
        raise SystemExit("set --data-root or PIZZAIOLO_DIR to the pizzaiolo_dataset directory")
    recs = list(load_pizzaiolo(Path(root), split="train"))
    random.Random(args.seed).shuffle(recs)
    tr = make_data(recs[:args.n_train], args.keep_p, args.seed, bundle)
    ev = make_data(recs[args.n_train:args.n_train + args.n_eval], args.keep_p, 1000 + args.seed, bundle)

    out = {"seed": args.seed, "n_atoms": bundle.n_atoms, "sdd_size": bundle.circuit.size(),
           "epochs": args.epochs}
    for method in ("independent", "wmc"):
        t0 = time.time()
        enc = train(method, bundle, tr, epochs=args.epochs, batch=args.batch, lr=args.lr,
                    sl_weight=args.sl_weight, seed=args.seed, device=args.device)
        m = evaluate(enc, bundle, ev, args.device)
        out[method] = m
        print(f"[seed {args.seed}] {method:11} {time.time()-t0:5.1f}s | "
              f"topping={m['topping_acc']:.3f} property={m['property_acc']:.3f} "
              f"violation={m['violation']:.3f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
