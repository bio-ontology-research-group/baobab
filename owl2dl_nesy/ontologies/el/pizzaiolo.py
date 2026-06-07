"""Pizzaiolo EL ontology, hand-derived from the CSV profiles.

The upstream ``pizzaiolo.xml`` OWL file uses ``owl:complementOf``
(non-EL) to define pizza-property classes like ``VegetarianPizza``.
Rather than adapt the OWL loader, we rebuild the subset we need as a
plain ``el_to_sdd.ELOntology`` whose axioms are driven by the
deterministic per-type profiles present in
``pizzaiolo_dataset/csv/pizzaiolo_dataset.csv``. For every named pizza
type the CSV pins down (a) a fixed topping set, (b) a fixed base, and
(c) a fixed set of property-class labels (via ``multilabel``); we
encode those as subsumptions plus pairwise disjointness between each
pizza and the toppings *not* in its profile so that observing a pizza
name deterministically entails the full topping vector. Concepts whose
name appears in the CSV are reused verbatim (``AnchovyTopping`` is now
a unary "image has anchovy topping" atom rather than an OWL role filler).
"""

from __future__ import annotations

from el_to_sdd import AtomicConcept, Bottom, Conjunction, ELOntology

# ---------------------------------------------------------------------------
# Authoritative data — derived from pizzaiolo_dataset/csv/pizzaiolo_dataset.csv
# ---------------------------------------------------------------------------

TOPPING_ORDER: list[str] = [
    "AnchovyTopping",
    "GarlicTopping",
    "GreenPepperTopping",
    "HamTopping",
    "JalapenoPepperTopping",
    "MushroomTopping",
    "OliveTopping",
    "OnionTopping",
    "ParmesanTopping",
    "PeperonataTopping",
    "PeperoniSausageTopping",
    "PrawnTopping",
    "RocketTopping",
    "SlicedTomatoTopping",
    "SpinachTopping",
    "SultanaTopping",
]

NAMED_PIZZAS: list[str] = [
    "American", "AmericanHot", "Cajun", "Capricciosa", "Fiorentina",
    "FourSeasons", "Giardiniera", "LaReine", "Mushroom", "Napoletana",
    "Parmense", "Siciliana", "SloppyGiuseppe", "Soho", "Veneziana",
]

TOPPING_PROFILES: dict[str, list[str]] = {
    "American": ["PeperonataTopping", "PeperoniSausageTopping"],
    "AmericanHot": ["GreenPepperTopping", "JalapenoPepperTopping", "PeperoniSausageTopping"],
    "Cajun": ["OnionTopping", "PeperonataTopping", "PrawnTopping"],
    "Capricciosa": ["AnchovyTopping", "HamTopping", "OliveTopping", "PeperonataTopping"],
    "Fiorentina": ["GarlicTopping", "OliveTopping", "ParmesanTopping", "SlicedTomatoTopping", "SpinachTopping"],
    "FourSeasons": ["AnchovyTopping", "MushroomTopping", "OliveTopping", "PeperoniSausageTopping"],
    "Giardiniera": ["JalapenoPepperTopping", "MushroomTopping", "OliveTopping", "SlicedTomatoTopping"],
    "LaReine": ["HamTopping", "MushroomTopping", "OliveTopping"],
    "Mushroom": ["MushroomTopping"],
    "Napoletana": ["AnchovyTopping", "OliveTopping"],
    "Parmense": ["HamTopping", "ParmesanTopping"],
    "Siciliana": ["AnchovyTopping", "GarlicTopping", "HamTopping", "OliveTopping"],
    "SloppyGiuseppe": ["GreenPepperTopping", "OnionTopping"],
    "Soho": ["GarlicTopping", "OliveTopping", "ParmesanTopping", "RocketTopping"],
    "Veneziana": ["OliveTopping", "OnionTopping", "SultanaTopping"],
}

PROPERTY_CLASSES: dict[str, list[str]] = {
    "American": ["NonVegetarianPizza", "RealAmericanPizza", "SpicyPizza", "ThickPizza"],
    "AmericanHot": ["NonVegetarianPizza", "RealAmericanPizza", "SpicyPizza", "ThickPizza"],
    "Cajun": ["NonVegetarianPizza", "SpicyPizza"],
    "Capricciosa": ["NonVegetarianPizza", "SpicyPizza"],
    "Fiorentina": ["CheesyPizza", "RealItalianPizza", "VegetarianPizza"],
    "FourSeasons": ["NonVegetarianPizza", "SpicyPizza"],
    "Giardiniera": ["SpicyPizza", "SpicyVegePizza", "VegetarianPizza"],
    "LaReine": ["NonVegetarianPizza", "RealFrenchPizza"],
    "Mushroom": ["RealFrenchPizza", "VegetarianPizza"],
    "Napoletana": ["NonVegetarianPizza", "RealItalianPizza"],
    "Parmense": ["CheesyPizza", "NonVegetarianPizza", "ProteinPizza"],
    "Siciliana": ["NonVegetarianPizza", "RealItalianPizza"],
    "SloppyGiuseppe": ["RealItalianPizza", "VegetarianPizza"],
    "Soho": ["CheesyPizza", "RealEnglishPizza", "ThickPizza", "VegetarianPizza"],
    "Veneziana": ["RealItalianPizza", "VegetarianPizza"],
}

BASE_OF: dict[str, str] = {
    "American": "DeepPanBase",
    "AmericanHot": "DeepPanBase",
    "Cajun": "ThinAndCrispyBase",
    "Capricciosa": "ThinAndCrispyBase",
    "Fiorentina": "ThinAndCrispyBase",
    "FourSeasons": "ThinAndCrispyBase",
    "Giardiniera": "ThinAndCrispyBase",
    "LaReine": "ThinAndCrispyBase",
    "Mushroom": "ThinAndCrispyBase",
    "Napoletana": "ThinAndCrispyBase",
    "Parmense": "ThinAndCrispyBase",
    "Siciliana": "ThinAndCrispyBase",
    "SloppyGiuseppe": "ThinAndCrispyBase",
    "Soho": "DeepPanBase",
    "Veneziana": "ThinAndCrispyBase",
}

# Default 4-pizza subset used by the current experiments: analogue of
# the MNIST {2 | 3, 5, 7} split. Three of the four (Cajun, Capricciosa,
# FourSeasons) share the property-class profile {NonVegetarianPizza,
# SpicyPizza} — the "RS cluster". Mushroom has a unique profile
# {RealFrenchPizza, VegetarianPizza} and plays the role of the
# unambiguous "Two" digit.
DEFAULT_PIZZAS: list[str] = ["Mushroom", "Cajun", "Capricciosa", "FourSeasons"]


def collect_property_classes(pizzas: list[str]) -> list[str]:
    """Return every property class that is referenced by at least one
    pizza in the active subset, in a deterministic order."""
    seen: set[str] = set()
    for p in pizzas:
        seen.update(PROPERTY_CLASSES[p])
    return sorted(seen)


def build_pizzaiolo_el_ontology(pizzas: list[str] | None = None) -> ELOntology:
    """Build the pizzaiolo EL ontology for ``pizzas`` (default 4-subset).

    Axioms emitted, for each pizza ``P`` in ``pizzas``:
      - ``P ⊑ T`` for every topping ``T`` in the CSV profile.
      - ``P ⊓ T ⊑ ⊥`` for every topping ``T`` *not* in the profile
        (dataset-specific closure: each named pizza has exactly the
        toppings listed, never anything else).
      - ``P ⊑ B`` where ``B`` is the pizza's base.
      - ``P ⊑ C`` for every property class ``C`` in ``PROPERTY_CLASSES[P]``.
    Plus:
      - Pairwise disjointness between distinct named pizzas.
      - Disjointness of the two bases.
      - Disjointness of ``VegetarianPizza`` and ``NonVegetarianPizza`` when
        both appear.
    """
    if pizzas is None:
        pizzas = list(DEFAULT_PIZZAS)
    ont = ELOntology()
    P = {p: AtomicConcept(p) for p in pizzas}
    T = {t: AtomicConcept(t) for t in TOPPING_ORDER}
    B = {b: AtomicConcept(b) for b in ("DeepPanBase", "ThinAndCrispyBase")}
    C = {c: AtomicConcept(c) for c in collect_property_classes(pizzas)}

    all_props = list(C.keys())
    for p in pizzas:
        positive = set(TOPPING_PROFILES[p])
        for t in TOPPING_ORDER:
            if t in positive:
                ont.add_gci(P[p], T[t])  # P ⊑ T
            else:
                ont.add_gci(Conjunction(P[p], T[t]), Bottom())  # P ⊓ T ⊑ ⊥
        # Base: positive subsumption and disjointness with the other base.
        ont.add_gci(P[p], B[BASE_OF[p]])
        other_base = "ThinAndCrispyBase" if BASE_OF[p] == "DeepPanBase" else "DeepPanBase"
        ont.add_gci(Conjunction(P[p], B[other_base]), Bottom())
        # Property classes: positive for members, disjoint with non-members.
        pos_props = set(PROPERTY_CLASSES[p])
        for c in all_props:
            if c in pos_props:
                ont.add_gci(P[p], C[c])
            else:
                ont.add_gci(Conjunction(P[p], C[c]), Bottom())

    # Pairwise disjointness between named pizzas in the active subset.
    for i, p1 in enumerate(pizzas):
        for p2 in pizzas[i + 1 :]:
            ont.add_gci(Conjunction(P[p1], P[p2]), Bottom())

    # Disjointness of the two base types.
    ont.add_gci(Conjunction(B["DeepPanBase"], B["ThinAndCrispyBase"]), Bottom())

    # Vegetarian vs Non-Vegetarian disjointness (if both show up).
    if "VegetarianPizza" in C and "NonVegetarianPizza" in C:
        ont.add_gci(
            Conjunction(C["VegetarianPizza"], C["NonVegetarianPizza"]), Bottom()
        )

    return ont


SPICY_TOPPINGS: list[str] = [
    "JalapenoPepperTopping",
    "PeperonataTopping",
    "PeperoniSausageTopping",
    "PrawnTopping",
]
"""Toppings whose presence makes a pizza spicy. All four appear ONLY on
spicy pizzas in the pizzaiolo dataset and never on non-spicy ones, so
the disjunction is semantically exact:

    SpicyPizza ⟺ Jalapeno ∨ Peperonata ∨ PeperoniSausage ∨ Prawn

This is the RS cluster for the ``is_spicy`` task — a disjunctive
``stop ⟵ red ∨ pedestrian`` analogue."""


SPICY_CONCEPT_ORDER: list[str] = (
    list(SPICY_TOPPINGS)
    + ["SpicyTopping"]
)
"""Encoder output layout for the is_spicy task: **only** the 4 spicy
toppings plus the intermediate ``SpicyTopping`` concept. ``SpicyPizza``
is deliberately **not** an encoder output because it is the observed
supervision label — clamped to its true value via WMC evidence — so
giving the encoder a separate head for it only creates a place where
the BEARS diversity term can "waste" disagreement (members diverging
on the label atom itself rather than on which witness grounds it).

The 12 non-spicy toppings are also excluded: they have no supervision
signal and no ontological link to the task, and would otherwise let
members freely diverge on unconstrained atoms, saturating the std
panel with task-irrelevant noise. This 5-atom scope mirrors the
BEARS paper's minimal ``stop/red/pedestrian`` formulation where only
the witnessed concepts and the directly-grounding ones are in scope."""


def build_pizzaiolo_spicy_ontology() -> ELOntology:
    """EL ontology for the ``is_spicy`` classification task.

    This is the disjunctive analogue of the BEARS ``stop ⟵ red ∨
    pedestrian`` example, expressed in EL:

    Subsumption chain (EL's characteristic construct):
        JalapenoPepperTopping   ⊑ SpicyTopping
        PeperonataTopping       ⊑ SpicyTopping
        PeperoniSausageTopping  ⊑ SpicyTopping
        PrawnTopping            ⊑ SpicyTopping
        SpicyTopping            ⊑ SpicyPizza   (forward)
        SpicyPizza              ⊑ SpicyTopping (closure)

    The pipeline's Clark completion converts these into

        SpicyTopping ⟺ (Jalapeno ∨ Peperonata ∨ PeperoniSausage ∨ Prawn)
        SpicyPizza   ⟺ SpicyTopping

    Under evidence ``SpicyPizza = True``: ``SpicyTopping = True`` is
    forced, and at least one of the four spicy toppings must be True
    — but any non-empty subset is a valid witness. That is the
    multi-witness symbolic structure BEARS is designed to exploit.

    Under evidence ``SpicyPizza = False``: all four spicy toppings are
    forced to False (via the contrapositive built into Clark
    completion). The twelve non-spicy toppings (Anchovy, Ham,
    Olive, ...) are deliberately **unconstrained** in both cases,
    because they genuinely co-occur with spicy toppings on spicy
    pizzas (e.g. Capricciosa has Anchovy + Peperonata) and with
    each other on non-spicy pizzas. A previous version of this
    ontology added ``T ⊓ SpicyTopping ⊑ ⊥`` disjointness between
    SpicyTopping and each non-spicy topping, which was
    semantically wrong: it forbade e.g. Anchovy and Peperonata from
    appearing together, collapsing Capricciosa's actual profile.
    """
    ont = ELOntology()
    T = {t: AtomicConcept(t) for t in TOPPING_ORDER}
    spicy_top = AtomicConcept("SpicyTopping")
    spicy_pizza = AtomicConcept("SpicyPizza")

    # Forward: each spicy topping is a SpicyTopping
    for t in SPICY_TOPPINGS:
        ont.add_gci(T[t], spicy_top)
    # Forward: SpicyTopping ⊑ SpicyPizza (any spicy topping ⇒ spicy pizza)
    ont.add_gci(spicy_top, spicy_pizza)
    # Closure: SpicyPizza ⊑ SpicyTopping (every spicy pizza has a spicy
    # topping). Combined with the forward rules this gives the Clark
    # closure SpicyTopping ⟺ (Jal ∨ Pep ∨ PS ∨ Prawn).
    ont.add_gci(spicy_pizza, spicy_top)

    return ont


def digit_property_map_for(pizzas: list[str]) -> dict[str, dict[str, bool]]:
    """Build the ``digit_property_map`` for the harness.

    Each pizza maps to a boolean over every topping (True iff it is in
    the profile) and every property class referenced by the subset
    (True iff it is in ``PROPERTY_CLASSES[pizza]``). Shared profiles
    collapse naturally in the harness's reverse-axiom construction,
    which gives the WMC layer gradient flow from property-class
    evidence back to topping predictions.
    """
    result: dict[str, dict[str, bool]] = {}
    props = collect_property_classes(pizzas)
    for p in pizzas:
        pos_top = set(TOPPING_PROFILES[p])
        pos_prop = set(PROPERTY_CLASSES[p])
        entry: dict[str, bool] = {}
        for t in TOPPING_ORDER:
            entry[t] = t in pos_top
        for c in props:
            entry[c] = c in pos_prop
        result[p] = entry
    return result
