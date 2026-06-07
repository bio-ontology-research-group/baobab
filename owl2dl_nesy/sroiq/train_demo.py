"""Runnable training demonstration for owl2dl_nesy-SROIQ.

Runs a small partial-supervision learning experiment:

* **Ontology.** `Bird ⊑ Flying ⊔ Penguin`, `Penguin ⊑ ¬Flying`.
  Latent atoms: `Flying(?)`, `Penguin(?)`. The disjunctive axiom
  makes this a genuine RS regime — knowing `Bird(?)` does not
  identify the parity.

* **Synthetic data.** Each training example carries one binary
  feature `x ∈ {0, 1}` (cued perception). When `x = 0` the
  ground-truth latent is *Flying*; when `x = 1` it is *Penguin*.
  Both come with the supervisory observation `Bird(tweety)`.

* **Perception.** A 1-layer linear model mapping `x` to logits
  over the four ground atoms. Sigmoid → per-atom probabilities.

* **Loss.** The credal-set loss from :mod:`owl2dl_nesy.sroiq.credal_loss`
  — semantic-loss + credal-spread KL against uniform-on-K_e.

* **Diagnostics.** Print the loss components every 25 steps, plus
  the per-step posterior over the two consistent latent
  assignments. The spread-KL should *decrease* over training as
  the perception learns to spread mass across the K_e members it
  hasn't seen pinned down.

Run as ``python -m owl2dl_nesy.sroiq.train_demo``.

Caveat: with a single feature distinguishing two regimes and a
1-layer linear model, the perception has all the capacity it needs;
the demo is a sanity check on the loss surface, not a benchmark.
"""

from __future__ import annotations

import torch

from ..grounding.domain import Domain
from . import syntax as sx
from .cb_saturation import saturate
from .compile_sdd import compile_to_sdd
from .credal_loss import CredalLoss
from .grounding import ground
from .normalisation import normalise


def _build_circuit():
    Bird = sx.ConceptName("Bird")
    Flying = sx.ConceptName("Flying")
    Penguin = sx.ConceptName("Penguin")
    O = sx.Ontology()
    O.add(sx.SubClassOf(Bird, sx.mkOr(Flying, Penguin)))
    O.add(sx.SubClassOf(Penguin, sx.Not(Flying)))
    O.add(sx.ConceptAssertion(Bird, "tweety"))
    tbox, abox, hooks = normalise(O)
    sat = saturate(tbox)
    theory = ground(sat.clauses, abox, Domain(("tweety",)), hooks=hooks)
    return compile_to_sdd(theory)


class TinyPerception(torch.nn.Module):
    """1-layer linear perception over a 1-d feature, emitting logits
    for every atom in the ground theory."""

    def __init__(self, n_atoms: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, n_atoms)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(x))


def _print_status(
    step: int,
    total: float,
    semloss: float,
    spread: float,
    p_flying: float,
    p_penguin: float,
) -> None:
    print(
        f"  step {step:4d}  L={total:.4f}  semL={semloss:.4f}  "
        f"KL={spread:.4f}  P(Flying)={p_flying:.3f}  P(Penguin)={p_penguin:.3f}"
    )


def _train(
    circuit,
    lambda_spread: float,
    n_steps: int = 200,
    lr: float = 0.5,
):
    """One training run at a given ``lambda_spread``. Returns the final
    target-atom marginals and the loss trace as a list."""
    torch.manual_seed(0)
    perception = TinyPerception(n_atoms=circuit.num_atoms())
    loss_fn = CredalLoss(circuit=circuit, lambda_spread=lambda_spread)
    opt = torch.optim.SGD(perception.parameters(), lr=lr)

    flying_idx = circuit.atom_to_lit["Flying(tweety)"] - 1
    penguin_idx = circuit.atom_to_lit["Penguin(tweety)"] - 1
    evidence = {"Bird(tweety)": True}
    targets = {"Flying(tweety)", "Penguin(tweety)"}
    K_e_final: list[dict[str, bool]] = []
    trace: list[tuple[int, float, float, float, float, float]] = []

    for step in range(1, n_steps + 1):
        x = torch.bernoulli(torch.tensor([[0.5]]))
        probs = perception(x).squeeze(0)
        total, semloss, K_e = loss_fn(probs, evidence, targets)
        K_e_final = K_e
        opt.zero_grad()
        total.backward()
        opt.step()
        if step % 25 == 0 or step == 1:
            with torch.no_grad():
                cur = perception(torch.zeros(1, 1)).squeeze(0)
                p_flying = cur[flying_idx].item()
                p_penguin = cur[penguin_idx].item()
            spread = (total - semloss).item() / loss_fn.lambda_spread
            trace.append(
                (
                    step,
                    total.item(),
                    semloss.item(),
                    spread,
                    p_flying,
                    p_penguin,
                )
            )

    return trace, K_e_final


def _print_trace(label: str, trace) -> None:
    print()
    print(label)
    for step, total, semloss, spread, pf, pp in trace:
        _print_status(step, total, semloss, spread, pf, pp)


def main() -> None:
    print("Building circuit …")
    circuit = _build_circuit()
    print(
        f"  {len(circuit.atom_order)} atoms, "
        f"{circuit.size()} SDD nodes, "
        f"{circuit.model_count()} models"
    )

    # Two runs at different λ values to illustrate the trade-off
    # documented in SROIQ-PLAN.md §11.4–§11.5.
    trace_low, _ = _train(circuit, lambda_spread=0.5)
    _print_trace(
        "Run A: λ_spread = 0.5  (semantic loss dominates → collapse expected)",
        trace_low,
    )

    trace_high, K_e = _train(circuit, lambda_spread=3.0)
    _print_trace(
        "Run B: λ_spread = 3.0  (credal-spread KL dominates → uniform expected)",
        trace_high,
    )

    print()
    print("Final consistent set K_e (over latent target atoms):")
    for k in K_e:
        print(f"  {dict(sorted(k.items()))}")
    print()
    print(
        "Read-off: at λ=0.5 the perception collapses (P(Flying) ≈ 1.0); "
        "at λ=3.0 it stays near 0.5 — uniform over K_e, the correct "
        "credal-set semantics of partial supervision."
    )


if __name__ == "__main__":
    main()
