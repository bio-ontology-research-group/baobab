"""A curated SROIQ-rich subset of the standard Pizza ontology.

The full Pizza ontology has 322 logical axioms (after dropping
annotations and declarations), with disjunctive + universal-restriction
closures that make consequence-based saturation intractable in the
default fixpoint loop. For the benchmark we keep a hand-picked
sub-signature that still exercises every SROIQ feature the paper
mentions — universal restriction, qualified disjunction, complement,
nominals, qualified at-least cardinality, role inverse and transitive
role — but stays tractable end-to-end.

This subset is the constraint set used by the Pizza neuro-symbolic
experiment in :mod:`experiments.run_pizza_sroiq`. The list of
concept names is published as :data:`PIZZA_SIGNATURE` so the experiment
encoder and the DeepProbLog comparison can both refer to it.
"""

from __future__ import annotations

from pathlib import Path

from . import syntax as sx
from .owl_loader import load_ontology


# The 28 concept names that bound the curated subset. Choosing this
# signature gives us one example of every SROIQ-distinctive axiom
# pattern in the source ontology:
#
#   * Universal-restriction closure: ``AmericanHot ⊑ ∀hasTopping.(...)``
#   * Qualified disjunction:         ``AmericanHot ⊑ ∀hasTopping.(C ⊔ D ⊔ …)``
#   * Complement:                    ``VegetarianPizza ⊑ ¬NonVegetarianPizza``
#   * Nominals:                      ``RealItalianPizza ⊑ ∃hasCountryOfOrigin.{Italy}``
#   * At-least cardinality:          ``InterestingPizza ≡ Pizza ⊓ ≥3 hasTopping``
#   * Inverse object property:       ``hasTopping ⊑ isToppingOf⁻``
#   * Transitive role:               ``Trans(hasIngredient)``
PIZZA_SIGNATURE: frozenset[str] = frozenset({
    # Top of the taxonomy
    "Pizza", "NamedPizza", "PizzaTopping",
    # Four named pizzas (closure + composition axioms)
    "Margherita", "Capricciosa", "AmericanHot", "FourSeasons",
    # SROIQ-feature-bearing derived classes
    "InterestingPizza", "MeatyPizza", "VegetarianPizza",
    "NonVegetarianPizza", "CheeseyPizza", "RealItalianPizza",
    # Nominals + countries
    "Country", "America", "Italy",
    # Topping hierarchy
    "MeatTopping", "VegetableTopping", "CheeseTopping",
    "TomatoTopping", "MozzarellaTopping", "OliveTopping",
    "PeperoniSausageTopping", "HamTopping", "MushroomTopping",
    "AnchoviesTopping", "CaperTopping", "JalapenoPepperTopping",
})


_RBOX_KINDS = (
    sx.RoleInclusion,
    sx.RoleChain,
    sx.FunctionalRole,
    sx.InverseFunctionalRole,
    sx.TransitiveRole,
    sx.InverseRoles,
    sx.SymmetricRole,
    sx.AsymmetricRole,
    sx.ReflexiveRole,
    sx.IrreflexiveRole,
    sx.DisjointRoles,
)


def _concept_names_in(c: sx.Concept) -> set[str]:
    if isinstance(c, sx.ConceptName):
        return {c.name}
    if isinstance(c, sx.And):
        return set().union(*(_concept_names_in(x) for x in c.conjuncts))
    if isinstance(c, sx.Or):
        return set().union(*(_concept_names_in(x) for x in c.disjuncts))
    if isinstance(c, sx.Not):
        return _concept_names_in(c.body)
    if isinstance(c, (sx.Exists, sx.Forall, sx.AtLeast, sx.AtMost)):
        return _concept_names_in(c.filler)
    if isinstance(c, sx.Nominal):
        return {c.individual}
    return set()


def _axiom_concepts(ax: sx.Axiom) -> set[str]:
    if isinstance(ax, sx.SubClassOf):
        return _concept_names_in(ax.sub) | _concept_names_in(ax.sup)
    if isinstance(ax, (sx.EquivalentClasses, sx.DisjointClasses)):
        return _concept_names_in(ax.left) | _concept_names_in(ax.right)
    if isinstance(ax, sx.ConceptAssertion):
        return _concept_names_in(ax.concept) | {ax.individual}
    return set()


def select(ontology: sx.Ontology, signature: frozenset[str] = PIZZA_SIGNATURE) -> sx.Ontology:
    """Project ``ontology`` to the axioms whose concept and nominal
    names all lie in ``signature``. RBox axioms are kept unconditionally
    (the property hierarchy is shared by every subset).
    """
    out = sx.Ontology()
    for ax in ontology.axioms:
        if isinstance(ax, (sx.SubClassOf, sx.EquivalentClasses, sx.DisjointClasses, sx.ConceptAssertion)):
            if _axiom_concepts(ax) <= signature:
                out.add(ax)
        elif isinstance(ax, _RBOX_KINDS):
            out.add(ax)
    return out


def load_pizza_subset(
    owl_path: str | Path | None = None,
    signature: frozenset[str] = PIZZA_SIGNATURE,
) -> sx.Ontology:
    """Load the standard Pizza ontology and project it to the SROIQ subset.

    ``owl_path`` defaults to the copy bundled with the HermiT examples
    in ``third_party/hermit-reasoner/examples/ontologies/pizza.owl``.
    """
    if owl_path is None:
        # Prefer the copy bundled alongside this module (package data);
        # fall back to the vendored HermiT example tree for source checkouts.
        bundled = Path(__file__).resolve().parent / "pizza.owl"
        legacy = (
            Path(__file__).resolve().parent.parent.parent
            / "third_party" / "hermit-reasoner" / "examples" / "ontologies" / "pizza.owl"
        )
        owl_path = bundled if bundled.exists() else legacy
    full = load_ontology(owl_path).ontology
    return select(full, signature)
