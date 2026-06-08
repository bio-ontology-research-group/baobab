"""MNIST-Disjunction: the RS-genuine gender disjunction, on real images.

Two individuals a, b carry real consecutive MNIST digit images; a third, c,
is a latent-gender-only child.  ONE shared CNN (:class:`MnistEncoder`) reads
the a, b digits and recovers them through the *digit* circuit (mnist_sroiq:
succ(a,b) + the universal successor closure couple a and b's digits -- a real
perceptual task in the WMC loop, exactly the grounded MNIST regime).  On the
SAME individuals an image-free gender attribute carries the genuine four-mode
reasoning shortcut in the *gender* circuit (disjunction.ofn: marriedTo(a,b) +
Male ⊑ ∀marriedTo.Female couple a,b to opposite sex, c is free).

We keep the two circuits separate on purpose: compiling digit recovery and the
gender RS as one SDD over the shared individuals multiplies the two disjunctive
subsystems and blows up (the circuit-size intractability).  Each circuit alone
is small and fast; the shared CNN drives both.

Methods (all share the CNN + the digit-recovery loss; they differ only in how
the gender atoms are handled):
  * ``independent``  -- no gender constraint (single image-free head, untrained).
  * ``deepproblog``  -- single head + evidence-conditioned gender WMC.
  * ``justwmc``      -- K-head mixture of UCI over the gender atoms (learned).
  * ``anchored``     -- K heads seeded from the four Theta-consistent gender
                        completions the circuit enumerates; selector uniform.

Reported: digit recovery accuracy (perception) and, for the gender RS, latent
NLL / mode-coverage TV / concept ECE (calibration).

Run::

    PYTHONPATH=$PWD python experiments/run_mnist_disjunction.py --seed 0 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

import rs_metrics as rsm
from baobab.nesy.perception import MnistEncoder

import run_mnist_sroiq as mnist
import run_disjunction_sroiq as disj
from run_disjunction_sroiq import (
    LATENT_GENDER, LATENT_DERIVED, LATENT_NAMES, MODES, _OBSERVED, _DERIVED_VALUES,
)

RESULTS = Path(__file__).resolve().parent / "results"
MODE_KEYS = tuple(MODES.keys())
DIGITS = mnist.DIGITS
PROPS = mnist.PROPS
CONCEPTS = mnist.CONCEPTS
DIG_INDS = ("a", "b")               # individuals that carry a digit image


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Data:
    img: torch.Tensor          # (N, 2, 1, 28, 28) -- a, b images
    tgt: torch.Tensor          # (N, 2, nC) BCE target (parity)
    msk: torch.Tensor          # (N, 2, nC) BCE mask
    dig_ev_val: torch.Tensor   # (N, n_digit_atoms)
    dig_ev_msk: torch.Tensor
    digit: torch.Tensor        # (N, 2) int
    mode: list[str]            # GT gender mode


def make_data(ds, n, keep_p, seed, dbundle) -> Data:
    rng = random.Random(seed)
    by = {d: [] for d in range(mnist.N_DIGITS)}
    for i, t in enumerate(ds.targets.tolist()):
        if t in by:
            by[t].append(i)
    nC = len(CONCEPTS); nA = dbundle.n_atoms
    imgs = []
    tgt = torch.zeros(n, 2, nC); msk = torch.zeros(n, 2, nC)
    ev_val = torch.zeros(n, nA); ev_msk = torch.zeros(n, nA)
    dig = torch.zeros(n, 2, dtype=torch.long)
    modes: list[str] = []
    struct = {"succ(a,b)": True, "Number(a)": True, "Number(b)": True}
    for k in range(n):
        da = rng.randrange(mnist.N_DIGITS); db = (da + 1) % mnist.N_DIGITS
        ex = []
        for j, (ind, d) in enumerate(zip(DIG_INDS, (da, db))):
            ex.append(ds[rng.choice(by[d])][0]); dig[k, j] = d
            props = mnist.digit_props(d)
            for p in PROPS:
                if rng.random() < keep_p:
                    ci = CONCEPTS.index(p)
                    tgt[k, j, ci] = 1.0 if props[p] else 0.0
                    msk[k, j, ci] = 1.0
                    aidx = dbundle.concept_atom[ind][p]
                    ev_val[k, aidx] = 1.0 if props[p] else 0.0
                    ev_msk[k, aidx] = 1.0
        imgs.append(torch.stack(ex))
        for name, v in struct.items():
            ev_val[k, dbundle.atom_to_idx[name]] = 1.0 if v else 0.0
            ev_msk[k, dbundle.atom_to_idx[name]] = 1.0
        modes.append(rng.choice(MODE_KEYS))
    return Data(torch.stack(imgs), tgt, msk, ev_val, ev_msk, dig, modes)


# ---------------------------------------------------------------------------
# Model: shared CNN (digits) + K image-free gender heads + selector
# ---------------------------------------------------------------------------
class Model(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = K
        self.cnn = MnistEncoder(n_concepts=len(CONCEPTS))
        # heads predict ALL latent atoms (6 gender + 4 derived); the derived
        # atoms are entailed by the evidence, so an unconstrained Independent
        # head leaves them at 0.5 and pays for it, exactly as in the synthetic
        # disjunction, while the WMC-based methods drive them to 1.0.
        self.gender = nn.Parameter(torch.zeros(K, len(LATENT_NAMES)))
        self.selector = nn.Parameter(torch.zeros(K))

    def digit_logits(self, img):
        B = img.shape[0]
        return self.cnn(img.reshape(B * 2, *img.shape[2:])).reshape(B, 2, len(CONCEPTS))


def _digit_probs(dbundle, dl, ev_val, ev_msk):
    B = dl.shape[0]
    probs = dl.new_full((B, dbundle.n_atoms), 0.5)
    sd = torch.sigmoid(dl)
    for j, ind in enumerate(DIG_INDS):
        for ci, c in enumerate(CONCEPTS):
            probs[:, dbundle.concept_atom[ind][c]] = sd[:, j, ci]
    return probs * (1 - ev_msk) + ev_val * ev_msk


def _gender_probs(gbundle, gender_logits, device):
    """(B?, n_gender_atoms): gender atoms from the head, observed atoms clamped,
    everything else 0.5."""
    g = torch.sigmoid(gender_logits)
    probs = g.new_full((len(gbundle.atom_order),), 0.5) if g.dim() == 1 \
        else g.new_full((g.shape[0], len(gbundle.atom_order)), 0.5)
    gidx = [gbundle.atom_to_idx[n] for n in LATENT_NAMES]
    if g.dim() == 1:
        for i, idx in enumerate(gidx):
            probs[idx] = g[i]
        for a, v in _OBSERVED.items():
            if a in gbundle.atom_to_idx:
                probs[gbundle.atom_to_idx[a]] = 1.0 if v else 0.0
        return probs.unsqueeze(0)
    for i, idx in enumerate(gidx):
        probs[:, idx] = g[:, i]
    for a, v in _OBSERVED.items():
        if a in gbundle.atom_to_idx:
            probs[:, gbundle.atom_to_idx[a]] = 1.0 if v else 0.0
    return probs


# ---------------------------------------------------------------------------
def train(method, dbundle, gbundle, d: Data, *, epochs, batch, lr, sl_weight, K, seed,
          device, diversity=2.0, sel_entropy=1.0, anchor=6.0):
    torch.manual_seed(seed)
    Kk = K if method in ("justwmc", "anchored") else 1
    model = Model(Kk).to(device)
    if method in ("justwmc", "anchored"):
        with torch.no_grad():
            for k in range(Kk):
                model.gender.data[k] += torch.randn(len(LATENT_NAMES),
                                                     device=model.gender.device) * 0.5 * (k + 1)
    if method == "anchored":
        with torch.no_grad():
            for k, key in enumerate(MODE_KEYS):
                for gi, name in enumerate(LATENT_NAMES):
                    model.gender.data[k, gi] = anchor if MODES[key][name] else -anchor
            model.selector.data.zero_()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    eps = torch.finfo(torch.float32).tiny
    N = d.img.shape[0]
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, batch):
            idx = perm[s:s + batch]
            img = d.img[idx].to(device)
            tgt = d.tgt[idx].to(device); msk = d.msk[idx].to(device)
            ev = d.dig_ev_val[idx].to(device); em = d.dig_ev_msk[idx].to(device)
            B = img.shape[0]
            dl = model.digit_logits(img)
            # --- perception: digit recovery (shared by all methods) ---
            label = (bce(dl, tgt) * msk).sum() / msk.sum().clamp_min(1.0)
            dprob = _digit_probs(dbundle, dl, ev, em)
            dwmc = dbundle.wmc(dprob)
            loss = label + sl_weight * (-torch.log(dwmc.clamp_min(eps))).mean()
            # --- gender RS treatment ---
            # gender is image-independent -> its WMC is the same for every
            # example, so compute it once per step (a scalar), not per batch row.
            if method == "deepproblog":
                gw = gbundle.wmc(_gender_probs(gbundle, model.gender[0], device))
                loss = loss + sl_weight * (-torch.log(gw.clamp_min(eps))).mean()
            elif method in ("justwmc", "anchored"):
                pil = torch.zeros(model.K, device=device) if method == "anchored" else model.selector
                pi = torch.softmax(pil, dim=-1)
                cws, gps = [], []
                for k in range(model.K):
                    cws.append(gbundle.wmc(_gender_probs(gbundle, model.gender[k], device)))
                    gps.append(torch.sigmoid(model.gender[k]))
                mix = sum(pi[k] * cws[k] for k in range(model.K))
                loss = loss + sl_weight * (-torch.log(mix.clamp_min(eps))).mean()
                if method == "justwmc":
                    gs = torch.stack(gps); mg = gs.mean(0, keepdim=True).detach()
                    div = (gs * (gs.clamp_min(eps).log() - mg.clamp_min(eps).log())
                           + (1 - gs) * ((1 - gs).clamp_min(eps).log()
                                         - (1 - mg).clamp_min(eps).log())).sum(-1).mean()
                    ent = -(pi.clamp_min(eps).log() * pi).sum()
                    loss = loss - diversity * div - sel_entropy * ent
            opt.zero_grad(); loss.backward(); opt.step()
    if method == "anchored":
        with torch.no_grad():
            model.selector.data.zero_()
    return model


@torch.no_grad()
def evaluate(model, dbundle, gbundle, d: Data, device):
    model.eval()
    digit_idx = [CONCEPTS.index(dc) for dc in DIGITS]
    pi = torch.softmax(model.selector, dim=-1)
    comp = [{LATENT_NAMES[i]: float(torch.sigmoid(model.gender[k])[i])
             for i in range(len(LATENT_NAMES))} for k in range(model.K)]
    weights = [float(pi[k]) for k in range(model.K)]
    marg = {LATENT_NAMES[i]: sum(weights[k] * comp[k][LATENT_NAMES[i]] for k in range(model.K))
            for i in range(len(LATENT_NAMES))}
    valid = [tuple(MODES[key][n] for n in LATENT_NAMES) for key in MODE_KEYS]

    N = d.img.shape[0]
    dig_c = dig_t = 0
    for s in range(0, N, 256):
        sl = slice(s, min(s + 256, N))
        sd = torch.sigmoid(model.digit_logits(d.img[sl].to(device)))
        for j in range(2):
            pred = torch.argmax(sd[:, j, digit_idx], dim=1)
            dig_c += int((pred == d.digit[sl, j].to(device)).sum()); dig_t += pred.numel()

    nll_tot = tv_tot = 0.0
    ece_conf: list[float] = []; ece_ok: list[bool] = []
    for k in range(N):
        gt = MODES[d.mode[k]]
        nll_tot += sum(-math.log(min(max(marg[n], 1e-6), 1 - 1e-6) if gt[n]
                                  else 1 - min(max(marg[n], 1e-6), 1 - 1e-6)) for n in LATENT_NAMES)
        for n in LATENT_GENDER:
            m = marg[n]; ece_conf.append(max(m, 1 - m)); ece_ok.append((m > 0.5) == gt[n])
        tv_tot += (rsm.mode_coverage_tv_mixture(comp, weights, valid, LATENT_NAMES)
                   if model.K > 1 else rsm.mode_coverage_tv(marg, valid, LATENT_NAMES))
    return {"digit_acc": dig_c / max(dig_t, 1), "gender_nll": nll_tot / N,
            "mode_tv": tv_tot / N,
            "gender_ece": rsm.expected_calibration_error(ece_conf, ece_ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sl-weight", type=float, default=0.5)
    ap.add_argument("--keep-p", type=float, default=0.5)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--methods", nargs="+",
                    default=["independent", "deepproblog", "justwmc", "anchored"])
    ap.add_argument("--out", default=str(RESULTS / "mnist_disjunction.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dbundle = mnist.build_circuit()                 # digit recovery circuit (a,b)
    gbundle = disj.build_circuit()                  # gender RS circuit (a,b,c)
    bayes = len(LATENT_GENDER) * math.log(2)
    print(f"Bayes-opt gender NLL = {bayes:.2f}   #gender-modes = {len(MODE_KEYS)}")
    tr = mnist._load_mnist(True); te = mnist._load_mnist(False)
    train_d = make_data(tr, args.n_train, args.keep_p, args.seed, dbundle)
    ev_d = make_data(te, args.n_eval, args.keep_p, 1000 + args.seed, dbundle)

    out = {"seed": args.seed, "bayes_nll": bayes, "n_rs": len(MODE_KEYS), "epochs": args.epochs,
           "digit_sdd": dbundle.circuit.size(), "gender_sdd": gbundle.circuit.size()}
    for method in args.methods:
        t0 = time.time()
        m = train(method, dbundle, gbundle, train_d, epochs=args.epochs, batch=args.batch,
                  lr=args.lr, sl_weight=args.sl_weight, K=args.K, seed=args.seed, device=args.device)
        res = evaluate(m, dbundle, gbundle, ev_d, args.device)
        out[method] = res
        print(f"[seed {args.seed}] {method:12} {time.time()-t0:5.1f}s | "
              f"digit={res['digit_acc']:.3f} nll={res['gender_nll']:.3f} "
              f"tv={res['mode_tv']:.3f} ece={res['gender_ece']:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
