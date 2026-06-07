"""Multi-seed disjunction-SROIQ benchmark with the full baseline + RS-metric suite.

This driver reuses the circuit, data, encoders and training loops of
``run_disjunction_sroiq.py`` (the circuit is compiled ONCE -- it is
seed-independent -- and only training is repeated per seed) and adds:

* the recognised NeSy baselines, all sharing the same perception net and the
  same compiled SDD so the comparison is apples-to-apples:
    - **Independent (UCI)**   : BCE on observed atoms only (factorised floor).
    - **Semantic Loss**       : BCE + lambda * (-log WMC(Theta))  (Xu et al. 2018).
    - **DeepProbLog-equiv**   : BCE + lambda * (-log WMC(Theta & evidence))
                                = independent neural predicates + exact WMC of
                                the query (Manhaeve et al. 2018).  [= old "WMC"]
    - **Ours (mixture/SPL)**  : K-head mixture-of-UCI joint with BEARS-style
                                diversity (= old "JustWMC").
    - **BEARS ensemble**      : K independently-trained DeepProbLog-equiv models
                                with KL-from-mean diversity (Marconato et al. 2024).
* the reasoning-shortcut metrics from ``rs_metrics`` (concept ECE, #RS,
  mode-coverage TV, F1(concept) vs F1(label));
* aggregation over 5 seeds with mean +/- std.

Run::

    PYTHONHASHSEED=0 .../python experiments/run_disjunction_multiseed.py \
        --seeds 0 1 2 3 4 --epochs 40 --out experiments/results/disjunction_multiseed.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

import rs_metrics as rsm
import run_disjunction_sroiq as base
from run_disjunction_sroiq import (
    Bundle,
    Encoder,
    _bernoulli_kl,
    _collate,
    _wmc_loss_for_batch,
    build_circuit,
    evaluate_independent_or_wmc,
    evaluate_just_wmc,
    make_dataset,
    train_independent,
    train_just_wmc,
    train_wmc,
)
from run_disjunction_sroiq import (
    LATENT_GENDER,
    LATENT_NAMES,
    MODES,
    MixtureEncoder,
    _OBSERVED,
    _just_wmc_loss_for_batch,
)


# ---------------------------------------------------------------------------
# Extra training loops: Semantic Loss and the BEARS ensemble
# ---------------------------------------------------------------------------

def train_semloss(bundle, train, *, epochs=40, batch=32, lr=1e-2, sl_weight=1.0, seed=0):
    """Semantic Loss (Xu et al. 2018): BCE on observed atoms plus the
    *unconditioned* constraint term ``-log WMC(Theta)`` over the predicted
    marginals.  Unlike DeepProbLog-equiv this does not condition the WMC on the
    evidence -- it only pushes the factorised distribution onto the constraint
    manifold."""
    torch.manual_seed(seed)
    model = Encoder(in_dim=bundle.feature_size, n_atoms=len(bundle.atom_order))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        import random
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        n = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            feats, tgt, mask = _collate(batch_examples, bundle)
            logits = model(feats)
            probs = torch.sigmoid(logits)
            label_term = (bce(logits, tgt) * mask).sum() / mask.sum().clamp_min(1.0)
            # Unconditioned semantic loss, averaged over the batch.
            sl = torch.stack([bundle.wmc.semantic_loss(probs[b]) for b in range(probs.shape[0])]).mean()
            loss = label_term + sl_weight * sl
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * feats.shape[0]
            n += feats.shape[0]
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"   ep {ep+1:>3}/{epochs}: loss={ep_loss/n:.4f}", flush=True)
    return model


def train_bears(bundle, train, *, K=4, epochs=40, batch=32, lr=1e-2,
                sl_weight=1.0, diversity_weight=0.05, seed=0):
    """BEARS-style ensemble (Marconato et al. 2024): K DeepProbLog-equiv
    encoders trained jointly, each pushed away from the running ensemble mean by
    a KL term so members land on distinct reasoning shortcuts.  Ensemble
    disagreement on a concept then signals it is RS-affected."""
    import random
    torch.manual_seed(seed)
    in_dim = bundle.feature_size
    n_atoms = len(bundle.atom_order)
    models = [Encoder(in_dim=in_dim, n_atoms=n_atoms) for _ in range(K)]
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
            feats, tgt, mask = _collate(batch_examples, bundle)
            logits_list = [m(feats) for m in models]
            probs_list = [torch.sigmoid(l) for l in logits_list]
            mean_probs = torch.stack(probs_list).mean(dim=0).detach()
            label_term = torch.tensor(0.0)
            sl_term = torch.tensor(0.0)
            diversity = torch.tensor(0.0)
            for k in range(K):
                lk = (bce(logits_list[k], tgt) * mask).sum() / mask.sum().clamp_min(1.0)
                label_term = label_term + lk
                sl_term = sl_term + _wmc_loss_for_batch(logits_list[k], batch_examples, bundle)
                diversity = diversity + _bernoulli_kl(probs_list[k], mean_probs).mean()
            loss = (label_term + sl_weight * sl_term) / K - diversity_weight * diversity / K
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * feats.shape[0]
            n_seen += feats.shape[0]
        if (ep + 1) % 50 == 0 or ep == 0:
            print(f"   ep {ep+1:>3}/{epochs}: loss={ep_loss/n_seen:.4f}", flush=True)
    return models


def train_ours(bundle, train, *, K=4, epochs=40, batch=32, lr=1e-2, sl_weight=1.0,
               diversity_weight=2.0, selector_entropy_weight=1.0, fix_pi=False,
               crisp_weight=0.0, seed=0, verbose=True):
    """Mixture-of-UCI (ours), with **selector-entropy** regularization to stop
    the mixture collapsing onto a single Theta-consistent mode.

    Diagnosis of the collapse: the bare mixture objective
    ``-log sum_k pi_k WMC(mu_k)`` is *minimized* by a single confident
    on-constraint head (pi collapses onto it), so the KL-from-mean head-diversity
    term alone is insufficient -- empirically pi collapses and the deployed
    marginal becomes the majority mode (latent NLL ~18, gt_match = the majority
    mode's frequency).  We add a selector-entropy bonus ``+eta * H(pi)`` that
    pushes pi toward uniform and strengthen the head diversity, so the K heads
    occupy distinct modes and the deployed marginal ``sum_k pi_k mu_k`` spreads
    calibrated mass across the RS modes (NLL -> 6 log 2 ~= 4.16)."""
    import random
    torch.manual_seed(seed)
    model = MixtureEncoder(in_dim=bundle.feature_size, n_atoms=len(bundle.atom_order), K=K)
    for k, head in enumerate(model.heads):
        head.weight.data.add_(torch.randn_like(head.weight.data) * 0.5 * (k + 1))
        head.bias.data.add_(torch.randn_like(head.bias.data) * 0.5 * (k + 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        ep_loss = 0.0
        n = 0
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            batch_examples = [train[i] for i in ids]
            feats, tgt, mask = _collate(batch_examples, bundle)
            logits_list, pi_logits_learned = model(feats)
            # fix_pi: deploy a uniform mixture over the K justification-indexed
            # heads (the selector is the uniform prior over justifications, which
            # is correct when the RS modes are a-priori equiprobable and avoids
            # the selector collapse that a learned pi suffers under the WMC term).
            pi_logits = torch.zeros_like(pi_logits_learned) if fix_pi else pi_logits_learned
            pi = torch.softmax(pi_logits, dim=-1)
            probs_list = [torch.sigmoid(l) for l in logits_list]
            label_term = torch.tensor(0.0)
            for k in range(K):
                lk_per_atom = bce(logits_list[k], tgt) * mask
                lk = lk_per_atom.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
                label_term = label_term + (pi[:, k] * lk).sum()
            label_term = label_term / feats.shape[0]
            sl_term = _just_wmc_loss_for_batch(logits_list, pi_logits, batch_examples, bundle)
            mean_probs = torch.stack(probs_list).mean(dim=0).detach()
            diversity = torch.tensor(0.0)
            for k in range(K):
                diversity = diversity + _bernoulli_kl(probs_list[k], mean_probs).mean()
            diversity = diversity / K
            # selector entropy: maximize H(pi) -> push pi toward uniform
            ent = -(pi.clamp_min(1e-9).log() * pi).sum(dim=-1).mean()
            ent_term = 0.0 if fix_pi else selector_entropy_weight * ent
            # per-head crispness: minimize each head's Bernoulli entropy on the
            # latent atoms so the heads commit to (near-)deterministic mode
            # assignments instead of degenerating to the 0.5 marginal.
            crisp = torch.tensor(0.0)
            if crisp_weight > 0.0:
                lat_idx = bundle.latent_indices
                for pk in probs_list:
                    pl = pk[:, lat_idx].clamp(1e-6, 1.0 - 1e-6)
                    h = -(pl * pl.log() + (1 - pl) * (1 - pl).log())
                    crisp = crisp + h.mean()
                crisp = crisp / K
            loss = (label_term + sl_weight * sl_term
                    - diversity_weight * diversity
                    - ent_term
                    + crisp_weight * crisp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * feats.shape[0]
            n += feats.shape[0]
        if verbose and ((ep + 1) % 10 == 0 or ep == 0):
            with torch.no_grad():
                _, pil = model(_collate(train, bundle)[0])
                pmean = torch.softmax(pil, dim=-1).mean(dim=0)
            print(f"   ep {ep+1:>3}/{epochs}: loss={ep_loss/n:.4f} "
                  f"pi={[round(x, 2) for x in pmean.tolist()]}", flush=True)
    if fix_pi:
        # make the deployed selector exactly uniform (softmax(0) = 1/K)
        model.selector.weight.data.zero_()
        model.selector.bias.data.zero_()
    return model


def train_anchored(bundle, train, valid_modes, *, epochs=10, batch=32, lr=1e-2,
                   anchor=6.0, seed=0, verbose=True):
    """Constructive RS-aware mixture -- the operational realization of thm:rsia.

    Gradient-trained mixtures of UCIs robustly fail to occupy the distinct
    Theta-consistent modes (they collapse or smear to the 0.5 marginal).  Here
    we instead read the modes directly off the compiled SDD: each of the K heads
    is ANCHORED to one enumerated Theta-consistent completion ``valid_modes[k]``
    (its latent logits are pinned to +/-anchor), and the selector pi is uniform
    (the justifications are a-priori equiprobable).  The perception network then
    only has to learn the OBSERVED atoms; the latent multimodal structure comes
    from the symbolic circuit, not from SGD.  This yields the calibrated
    uniform-over-modes marginal (NLL -> 6 log 2) with all mass on valid modes
    (joint WMC -> 1), which no learned mixture achieves."""
    import random
    torch.manual_seed(seed)
    K = len(valid_modes)
    n_atoms = len(bundle.atom_order)
    model = MixtureEncoder(in_dim=bundle.feature_size, n_atoms=n_atoms, K=K)
    lat_idx = [bundle.atom_to_idx[n] for n in LATENT_NAMES]
    # Anchor each head's latent logits to its mode; zero the body->latent weights
    # so those outputs are fixed by the bias (the symbolic mode), and make the
    # selector uniform.
    with torch.no_grad():
        for k, mode in enumerate(valid_modes):
            for j, idx in enumerate(lat_idx):
                model.heads[k].bias[idx] = anchor if mode[j] else -anchor
                model.heads[k].weight[idx].zero_()
        model.selector.weight.zero_()
        model.selector.bias.zero_()
    # Short fine-tune for the OBSERVED atoms only (latent rows have zero grad to
    # weights; their biases are frozen below).
    latset = set(lat_idx)
    obs_params = [model.body.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        order = list(range(len(train)))
        rng.shuffle(order)
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            be = [train[i] for i in ids]
            feats, tgt, mask = _collate(be, bundle)
            logits_list, pi_logits = model(feats)
            pi = torch.softmax(torch.zeros_like(pi_logits), dim=-1)
            label_term = torch.tensor(0.0)
            for k in range(K):
                lk = (bce(logits_list[k], tgt) * mask).sum() / mask.sum().clamp_min(1.0)
                label_term = label_term + pi[:, k].mean() * lk
            opt.zero_grad()
            label_term.backward()
            # freeze the anchored latent biases so the fine-tune cannot move them
            with torch.no_grad():
                for k in range(K):
                    g = model.heads[k].bias.grad
                    if g is not None:
                        g[lat_idx] = 0.0
                    gw = model.heads[k].weight.grad
                    if gw is not None:
                        gw[lat_idx, :] = 0.0
            opt.step()
        if verbose and ((ep + 1) % 5 == 0 or ep == 0):
            print(f"   anchored ep {ep+1}/{epochs}: label={label_term.item():.4f}", flush=True)
    with torch.no_grad():  # re-assert uniform selector after fine-tune
        model.selector.weight.zero_()
        model.selector.bias.zero_()
    return model


# ---------------------------------------------------------------------------
# RS-metric evaluation
# ---------------------------------------------------------------------------

def _observed_in_circuit(bundle: Bundle) -> dict[str, bool]:
    return {a: v for a, v in _OBSERVED.items() if a in bundle.atom_to_idx}


def _valid_modes_as_latent_tuples(bundle: Bundle) -> list[tuple[bool, ...]]:
    """The Theta-consistent latent completions, computed exactly from the SDD,
    expressed as tuples over LATENT_NAMES."""
    ev = _observed_in_circuit(bundle)
    return rsm.enumerate_valid_modes(bundle.circuit, ev, LATENT_NAMES)


def _single_model_rs_metrics(model: Encoder, bundle: Bundle, examples, valid_modes):
    """Concept-ECE, mode-coverage TV and concept/label F1 for a single
    factorised model."""
    model.eval()
    ece_tot = 0.0
    tv_tot = 0.0
    concept_correct = 0
    concept_total = 0
    with torch.no_grad():
        for ex in examples:
            probs = torch.sigmoid(model(ex.features.unsqueeze(0))[0])
            marg = {n: float(probs[bundle.atom_to_idx[n]].item()) for n in LATENT_NAMES}
            gt = {n: ex.truth[n] for n in LATENT_NAMES}
            ece_tot += rsm.binary_atom_ece(
                {n: marg[n] for n in LATENT_GENDER}, {n: gt[n] for n in LATENT_GENDER}
            )
            tv_tot += rsm.mode_coverage_tv(marg, valid_modes, LATENT_NAMES)
            for n in LATENT_GENDER:
                concept_total += 1
                if (marg[n] > 0.5) == gt[n]:
                    concept_correct += 1
    k = len(examples)
    return {
        "concept_ece": ece_tot / k,
        "mode_coverage_tv": tv_tot / k,
        "concept_f1": concept_correct / max(concept_total, 1),
    }


def _mixture_rs_metrics(model, bundle: Bundle, examples, valid_modes):
    """RS metrics for the K-head mixture model (ours)."""
    model.eval()
    ece_tot = 0.0
    tv_tot = 0.0
    concept_correct = 0
    concept_total = 0
    with torch.no_grad():
        for ex in examples:
            logits_list, pi_logits = model(ex.features.unsqueeze(0))
            pi = torch.softmax(pi_logits, dim=-1)[0]
            comp = []
            for l in logits_list:
                p = torch.sigmoid(l)[0]
                comp.append({n: float(p[bundle.atom_to_idx[n]].item()) for n in LATENT_NAMES})
            weights = [float(pi[k].item()) for k in range(len(comp))]
            # mixture marginal for ECE / concept-F1
            mix = {n: sum(weights[k] * comp[k][n] for k in range(len(comp))) for n in LATENT_NAMES}
            gt = {n: ex.truth[n] for n in LATENT_NAMES}
            ece_tot += rsm.binary_atom_ece(
                {n: mix[n] for n in LATENT_GENDER}, {n: gt[n] for n in LATENT_GENDER}
            )
            tv_tot += rsm.mode_coverage_tv_mixture(comp, weights, valid_modes, LATENT_NAMES)
            for n in LATENT_GENDER:
                concept_total += 1
                if (mix[n] > 0.5) == gt[n]:
                    concept_correct += 1
    k = len(examples)
    return {
        "concept_ece": ece_tot / k,
        "mode_coverage_tv": tv_tot / k,
        "concept_f1": concept_correct / max(concept_total, 1),
    }


def _ensemble_rs_metrics(models, bundle: Bundle, examples, valid_modes):
    """RS metrics + core metrics for the BEARS ensemble (uniform mixture of K
    factorised heads).  Core metrics (NLL/Brier/mode_acc/gt_match) are computed
    on the ensemble-mean marginals, matching how the deployed prediction is
    formed."""
    for m in models:
        m.eval()
    K = len(models)
    weights = [1.0 / K] * K
    ece_tot = 0.0
    tv_tot = 0.0
    concept_correct = 0
    concept_total = 0
    nll_tot = 0.0
    brier_tot = 0.0
    wmc_tot = 0.0
    valid_cnt = 0
    gt_cnt = 0
    with torch.no_grad():
        for ex in examples:
            mean_probs = torch.stack(
                [torch.sigmoid(m(ex.features.unsqueeze(0))[0]) for m in models]
            ).mean(dim=0)
            comp = []
            for m in models:
                p = torch.sigmoid(m(ex.features.unsqueeze(0))[0])
                comp.append({n: float(p[bundle.atom_to_idx[n]].item()) for n in LATENT_NAMES})
            mix = {n: sum(comp[k][n] for k in range(K)) / K for n in LATENT_NAMES}
            gt = {n: ex.truth[n] for n in LATENT_NAMES}
            ece_tot += rsm.binary_atom_ece(
                {n: mix[n] for n in LATENT_GENDER}, {n: gt[n] for n in LATENT_GENDER}
            )
            tv_tot += rsm.mode_coverage_tv_mixture(comp, weights, valid_modes, LATENT_NAMES)
            for n in LATENT_GENDER:
                concept_total += 1
                if (mix[n] > 0.5) == gt[n]:
                    concept_correct += 1
            # core metrics on the ensemble mean
            nll_tot += base._latent_nll(mean_probs, ex, bundle)
            brier_tot += base._marginal_brier(mean_probs, bundle)
            wmc_tot += base._joint_wmc(mean_probs, bundle)
            argmax = {n: mix[n] > 0.5 for n in LATENT_NAMES}
            if base._is_valid_mode(argmax):
                valid_cnt += 1
            if base._match_gt_mode(argmax, ex.mode):
                gt_cnt += 1
    k = len(examples)
    return {
        "concept_ece": ece_tot / k,
        "mode_coverage_tv": tv_tot / k,
        "concept_f1": concept_correct / max(concept_total, 1),
        "latent_nll": nll_tot / k,
        "joint_brier": brier_tot / k,
        "joint_wmc": wmc_tot / k,
        "mode_accuracy": valid_cnt / k,
        "correct_mode_match": gt_cnt / k,
    }


def _core_metrics(m) -> dict[str, float]:
    """The pre-existing metrics (joint_wmc, latent_nll, brier, mode_acc, gt_match)."""
    return {
        "joint_wmc": m.joint_wmc,
        "latent_nll": m.latent_nll,
        "joint_brier": m.joint_brier,
        "mode_accuracy": m.mode_accuracy,   # constraint satisfaction (label F1 proxy)
        "correct_mode_match": m.correct_mode_match,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

METHODS = ("independent", "semloss", "deepproblog", "ours", "constructed", "bears")


def run_seed(bundle, train, eval_, valid_modes, *, seed: int, epochs: int, methods,
             kappa: float = 2.0, eta: float = 1.0, fix_pi: bool = False,
             crisp: float = 0.0, sl_weight: float = 1.0):
    out: dict[str, dict[str, float]] = {}
    if "independent" in methods:
        t0 = time.time()
        m = train_independent(bundle, train, epochs=epochs, seed=seed)
        e = evaluate_independent_or_wmc(m, bundle, eval_)
        out["independent"] = {**_core_metrics(e), **_single_model_rs_metrics(m, bundle, eval_, valid_modes),
                              "train_s": time.time() - t0}
    if "semloss" in methods:
        t0 = time.time()
        m = train_semloss(bundle, train, epochs=epochs, seed=seed)
        e = evaluate_independent_or_wmc(m, bundle, eval_)
        out["semloss"] = {**_core_metrics(e), **_single_model_rs_metrics(m, bundle, eval_, valid_modes),
                          "train_s": time.time() - t0}
    if "deepproblog" in methods:
        t0 = time.time()
        m = train_wmc(bundle, train, epochs=epochs, seed=seed)
        e = evaluate_independent_or_wmc(m, bundle, eval_)
        out["deepproblog"] = {**_core_metrics(e), **_single_model_rs_metrics(m, bundle, eval_, valid_modes),
                              "train_s": time.time() - t0}
    if "ours" in methods:
        t0 = time.time()
        m = train_ours(bundle, train, K=4, epochs=epochs, seed=seed,
                       diversity_weight=kappa, selector_entropy_weight=eta, fix_pi=fix_pi,
                       crisp_weight=crisp, sl_weight=sl_weight)
        e = evaluate_just_wmc(m, bundle, eval_)
        out["ours"] = {**_core_metrics(e), **_mixture_rs_metrics(m, bundle, eval_, valid_modes),
                       "train_s": time.time() - t0}
    if "constructed" in methods:
        t0 = time.time()
        m = train_anchored(bundle, train, valid_modes, epochs=epochs, seed=seed)
        e = evaluate_just_wmc(m, bundle, eval_)
        out["constructed"] = {**_core_metrics(e), **_mixture_rs_metrics(m, bundle, eval_, valid_modes),
                              "train_s": time.time() - t0}
    if "bears" in methods:
        t0 = time.time()
        ms = train_bears(bundle, train, K=4, epochs=epochs, seed=seed)
        # ensemble mean evaluation reuses the single-model core metrics on the mean marginals
        out["bears"] = {**_ensemble_rs_metrics(ms, bundle, eval_, valid_modes),
                        "train_s": time.time() - t0}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--kappa", type=float, default=2.0, help="head-diversity weight for 'ours'")
    p.add_argument("--eta", type=float, default=1.0, help="selector-entropy weight for 'ours'")
    p.add_argument("--fix-pi", action="store_true", help="deploy uniform mixture (no learned selector)")
    p.add_argument("--crisp", type=float, default=0.0, help="per-head crispness weight for 'ours'")
    p.add_argument("--sl-weight", type=float, default=1.0, help="WMC/semantic-loss weight for 'ours'")
    p.add_argument("--out", type=str, default="experiments/results/disjunction_multiseed.json")
    args = p.parse_args()

    bundle = build_circuit()
    train = make_dataset(n=32, seed=0)
    eval_ = make_dataset(n=64, seed=42)
    valid_modes = _valid_modes_as_latent_tuples(bundle)
    n_rs = len(valid_modes)
    print(f"#RS (deterministic Theta-consistent completions) = {n_rs}", flush=True)

    per_seed: dict[str, list[dict[str, float]]] = {m: [] for m in args.methods}
    for seed in args.seeds:
        print(f"\n===== seed {seed} =====", flush=True)
        res = run_seed(bundle, train, eval_, valid_modes,
                       seed=seed, epochs=args.epochs, methods=args.methods,
                       kappa=args.kappa, eta=args.eta, fix_pi=args.fix_pi, crisp=args.crisp,
                       sl_weight=args.sl_weight)
        for m, d in res.items():
            per_seed[m].append(d)
            print(f"  {m:>12}: nll={d.get('latent_nll', float('nan')):.3f} "
                  f"tv={d['mode_coverage_tv']:.3f} ece={d['concept_ece']:.3f} "
                  f"cF1={d['concept_f1']:.3f} ({d['train_s']:.0f}s)", flush=True)

    out = {
        "n_atoms": len(bundle.atom_order),
        "sdd_size": bundle.circuit.size(),
        "model_count": bundle.circuit.model_count(),
        "n_rs": n_rs,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "aggregated": {m: rsm.aggregate_seeds(per_seed[m]) for m in args.methods if per_seed[m]},
        "per_seed": per_seed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}", flush=True)
    return out


if __name__ == "__main__":
    main()
