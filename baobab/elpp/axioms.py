"""Normalised EL++ axioms.

After normalisation (Kazakov, Krötzsch & Simančík 2014, Sec. 3) every TBox
axiom takes one of the forms below. ⊤ and ⊥ are written as the strings
``"⊤"`` and ``"⊥"``. Concept and role names are arbitrary strings;
individual names appearing inside nominals are also strings.

Normal forms (numbering follows *The Incredible ELK* / Baader et al. 2005):

================  ===================================
NF1   ``A ⊑ B``                  concept inclusion
NF2   ``A₁ ⊓ A₂ ⊑ B``           conjunction-left
NF3   ``A ⊑ ∃R.B``              existential-right
NF4   ``∃R.A ⊑ B``              existential-left
NF5   ``A ⊑ ⊥``                 unsatisfiability
NF6   ``R ⊑ S``                 role inclusion
NF7   ``R₁ ∘ R₂ ⊑ S``           role composition
NFnomR ``A ⊑ {a}``              nominal on the right (instance assertion)
NFnomL ``{a} ⊑ B``              nominal on the left  (concept assertion)
================  ===================================

We split NF5 (``A ⊑ ⊥``) from NF1 because the ELK rule R⊥ that propagates
unsatisfiability via existential edges has to fire on it, and because the
Horn-program translator emits a *goal* clause for NF5 and a *definite*
clause for NF1.

NFnomR / NFnomL extend coverage to OWL 2 EL nominals (``ObjectOneOf``).
The Lean SCC factorisation theorem (Layer 6) is currently proved only for
the nominal-free fragment; nominal axioms are recognised at the algorithm
level and propagated through saturation/SDD compilation, but the formal
decomposition theorem extends only conditionally — see the paper appendix
for the precise statement.
"""

from __future__ import annotations
from dataclasses import dataclass

TOP = "⊤"
BOTTOM = "⊥"


@dataclass(frozen=True)
class NF1:
    """``A ⊑ B`` — concept-name inclusion."""
    sub: str
    sup: str


@dataclass(frozen=True)
class NF2:
    """``A₁ ⊓ A₂ ⊑ B`` — conjunction on the left."""
    sub1: str
    sub2: str
    sup: str


@dataclass(frozen=True)
class NF3:
    """``A ⊑ ∃R.B`` — existential restriction on the right."""
    sub: str
    role: str
    filler: str


@dataclass(frozen=True)
class NF4:
    """``∃R.A ⊑ B`` — existential restriction on the left."""
    role: str
    filler: str
    sup: str


@dataclass(frozen=True)
class NF5:
    """``A ⊑ ⊥`` — explicit unsatisfiability axiom.

    Disjointness ``A ⊓ B ⊑ ⊥`` is encoded as :class:`NF2` with
    ``sup = "⊥"``; this class is reserved for *single-side* bottom axioms
    that arise during completion.
    """
    sub: str


@dataclass(frozen=True)
class NF6:
    """``R ⊑ S`` — role inclusion."""
    sub: str
    sup: str


@dataclass(frozen=True)
class NF7:
    """``R₁ ∘ R₂ ⊑ S`` — role composition."""
    r1: str
    r2: str
    sup: str


@dataclass(frozen=True)
class NFnomR:
    """``A ⊑ {a}`` — nominal on the right (concept-instance assertion).

    Says every member of ``A`` is the named individual ``a``.  In OWL 2 EL
    syntax: ``SubClassOf(A, ObjectOneOf(a))``.  Equivalent to the ABox
    assertion ``A ≡ {a}`` when combined with NFnomL.
    """
    sub: str
    indiv: str


@dataclass(frozen=True)
class NFnomL:
    """``{a} ⊑ B`` — nominal on the left (named-individual class membership).

    Says the individual ``a`` is a member of ``B``.  In OWL 2 EL ABox
    syntax this is the class assertion ``ClassAssertion(B, a)``.
    """
    indiv: str
    sup: str


Axiom = NF1 | NF2 | NF3 | NF4 | NF5 | NF6 | NF7 | NFnomR | NFnomL


def is_disjointness(ax: Axiom) -> bool:
    """``A ⊓ B ⊑ ⊥`` — the canonical EL++ way of writing disjointness."""
    return isinstance(ax, NF2) and ax.sup == BOTTOM


def is_unsat(ax: Axiom) -> bool:
    """An axiom whose right-hand side is ⊥ (NF5 or disjointness)."""
    return isinstance(ax, NF5) or is_disjointness(ax)


def is_nominal(ax: Axiom) -> bool:
    """An axiom involving a nominal (``ObjectOneOf``) on either side."""
    return isinstance(ax, (NFnomR, NFnomL))
