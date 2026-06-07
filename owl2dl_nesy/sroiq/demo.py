"""End-to-end demonstration of the owl2dl_nesy-SROIQ pipeline.

Run as ``python -m owl2dl_nesy.sroiq.demo``. Prints each stage of the pipeline
for a small ALC ontology with a disjunctive axiom — the headline feature
that the EL++ owl2dl_nesy cannot handle.
"""

from __future__ import annotations

from ..grounding.domain import Domain
from . import syntax as sx
from .cb_saturation import saturate
from .compile_sdd import compile_to_sdd
from .dlclauses import pretty_clause, pretty_atom
from .grounding import ground
from .normalisation import normalise


def _line(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def main() -> None:
    # ----- Ontology --------------------------------------------------
    # Bird ⊑ Flying ⊔ Penguin
    # Penguin ⊑ ¬Flying
    # ∃hasParent.Person ⊑ Person       -- existentially propagated
    # Person(alice)
    # hasParent(bob, alice)
    # ABox: Bird(tweety)
    Bird = sx.ConceptName("Bird")
    Flying = sx.ConceptName("Flying")
    Penguin = sx.ConceptName("Penguin")
    Person = sx.ConceptName("Person")

    O = sx.Ontology()
    O.add(sx.SubClassOf(Bird, sx.mkOr(Flying, Penguin)))
    O.add(sx.SubClassOf(Penguin, sx.Not(Flying)))
    O.add(sx.SubClassOf(sx.Exists("hasParent", Person), Person))
    O.add(sx.ConceptAssertion(Bird, "tweety"))
    O.add(sx.ConceptAssertion(Person, "alice"))
    O.add(sx.RoleAssertion("hasParent", "bob", "alice"))

    _line("1. Input ontology")
    for ax in O.axioms:
        print("  " + sx.pretty(ax))

    # ----- Normalisation --------------------------------------------
    tbox, abox, hooks = normalise(O)
    _line("2. Normalised DL-clauses — TBox")
    for c in tbox:
        print("  " + pretty_clause(c))
    _line("2b. Normalised DL-clauses — ABox")
    for c in abox:
        print("  " + pretty_clause(c))

    # ----- Consequence-based saturation -----------------------------
    sat = saturate(tbox)
    _line(f"3. Saturated TBox  ({len(sat.clauses)} clauses)")
    for c in sorted(sat.clauses, key=pretty_clause):
        print("  " + pretty_clause(c))
    _line("3b. Read-off classification")
    for cn in sorted(sat.subsumptions):
        sups = sat.subsumptions[cn]
        if sups:
            print(f"  {cn} ⊑ {{{', '.join(sorted(sups))}}}")

    # ----- Grounding -------------------------------------------------
    domain = Domain(("tweety", "alice", "bob"))
    theory = ground(sat.clauses, abox, domain, hooks=hooks)
    _line(f"4. Grounded propositional theory")
    print(f"  domain   = {tuple(domain)}")
    print(f"  atoms    = {len(theory.atoms)}")
    print(f"  clauses  = {len(theory.clauses)}")

    # ----- SDD compile + WMC ----------------------------------------
    circuit = compile_to_sdd(theory)
    _line("5. Compiled SDD")
    print(f"  SDD node count : {circuit.size()}")
    print(f"  model count    : {circuit.model_count()}")

    # ----- Per-atom marginal WMC under uniform weights --------------
    # Uniform Bernoulli(0.5) over every ground atom; the WMC layer then
    # computes the posterior of each atom under the ontology. To get
    # P(atom = T) we pin only the focus atom's "False" weight to zero,
    # keeping its "True" weight at 0.5 to match the prior — this keeps
    # the numerator dimensionally compatible with Z.
    weights = {name: (0.5, 0.5) for name in circuit.atom_order}
    _line("6. Per-atom marginals under uniform Bernoulli(0.5) priors")
    z = circuit.wmc(weights)
    if z > 0:
        for name in sorted(circuit.atom_order):
            w_true = dict(weights)
            w_true[name] = (0.5, 0.0)
            p = circuit.wmc(w_true) / z
            print(f"  P({name}) = {p:.4f}")


if __name__ == "__main__":
    main()
