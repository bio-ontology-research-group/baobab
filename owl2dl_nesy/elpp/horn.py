"""Translate a saturated EL++ TBox into a Horn program.

The output of :class:`owl2dl_nesy.elpp.completion.Completion` is a set of
derived TBox subsumptions and concept-to-concept role edges. This
module turns it into a propositional Horn program over a *finite domain*
of named individuals supplied by the caller. The program is partitioned
into two disjoint sub-programs:

``definite``
    Definite clauses ``B(x) ← A₁(x), …, Aₙ(x)`` derived from positive
    saturated subsumptions ``A₁ ⊓ … ⊓ Aₙ ⊑ B`` (with ``B ≠ ⊥``). For
    EL++ after ELK saturation, every conjunctive head has been broken
    down into per-pair NF2 firings, so each definite clause has at most
    a single body atom; we keep the multi-atom shape in the data type
    in case more powerful normal forms are added later.

``integrity``
    Goal (headless) Horn clauses ``← A₁(x), …, Aₙ(x)`` derived from
    saturated unsatisfiability axioms ``A₁ ⊓ … ⊓ Aₙ ⊑ ⊥``. The standard
    way of writing these in Prolog is ``false ← body``; this is exactly
    a Horn clause with no positive literal — it is *not* a definite
    clause, but it is still Horn. The paper distinguishes the two so as
    not to repeat the common mistake of equating "Horn" with "definite".

Edges (NF3-derived role successors) become *relational definite clauses*
of the form ``r(a, b) ← A(a)`` once a finite domain is supplied: every
``A``-instance gets a Skolem witness ``b ∈ domain`` for the existential
filler. The witness is chosen by the caller (typically by enumeration
over the domain in :mod:`owl2dl_nesy.grounding`).

This module is intentionally domain-agnostic: it operates purely on
TBox-level conclusions and emits *clause schemata*. Grounding to actual
propositional variables happens in :mod:`owl2dl_nesy.grounding.ground_horn`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .axioms import BOTTOM, TOP
from .completion import CompletionResult


@dataclass(frozen=True)
class DefiniteClause:
    """``head(x) ← body₁(x), …, bodyₙ(x)`` over a single individual.

    The body is stored as a frozenset to make clauses hashable and to
    expose set semantics directly to the SDD compiler.
    """
    head: str
    body: frozenset[str]


@dataclass(frozen=True)
class IntegrityClause:
    """``← body₁(x), …, bodyₙ(x)`` — a goal / headless Horn clause."""
    body: frozenset[str]


@dataclass(frozen=True)
class RoleClause:
    """``r(x, y) ← body(x)`` for some Skolemised existential successor.

    ``y`` is a variable to be bound by the grounder; the role-clause
    schema records only the role name, the body concept and the filler
    concept that the witness must satisfy.
    """
    role: str
    body: str
    filler: str


@dataclass
class HornProgram:
    """Schematic Horn program produced by :func:`to_horn`."""
    definite: set[DefiniteClause] = field(default_factory=set)
    integrity: set[IntegrityClause] = field(default_factory=set)
    role: set[RoleClause] = field(default_factory=set)
    concept_names: set[str] = field(default_factory=set)
    role_names: set[str] = field(default_factory=set)

    def is_definite(self) -> bool:
        """``True`` iff the program contains no integrity clauses.

        A definite Horn program is the special case of a Horn program in
        which every clause has exactly one positive literal. Disjointness
        / ``⊑ ⊥`` axioms produce headless clauses, so an EL++ ontology
        with any disjointness axioms maps to a Horn program that is *not*
        definite — but it is still Horn.
        """
        return not self.integrity


def to_horn(
    result: CompletionResult,
    axioms: Iterable | None = None,
) -> HornProgram:
    """Translate a saturated TBox into a schematic Horn program.

    Parameters
    ----------
    result
        The :class:`CompletionResult` returned by
        :class:`owl2dl_nesy.elpp.completion.Completion`.
    axioms
        The *original* normalised axioms that were fed to
        ``Completion``. They are needed to recover the conjunctive
        shape of NF2 axioms ``A₁ ⊓ A₂ ⊑ B``: the saturation engine
        consumes the conjunction internally and only emits unary
        ``C ⊑ D`` conclusions, so the multi-body Horn clauses (and the
        multi-body integrity clauses arising from disjointness) would
        otherwise be lost. If omitted, the resulting Horn program will
        not contain any multi-body clauses derived from NF2.

    Returns
    -------
    HornProgram
        Schematic Horn program. Definite clauses come from non-trivial
        positive subsumptions; integrity clauses come from concepts
        derived to be ⊑ ⊥ (and from disjointness pass-through); role
        clauses come from saturated existential edges. The program is
        *not yet grounded*; pass it to
        :mod:`owl2dl_nesy.grounding.ground_horn` together with a finite
        domain.
    """
    from .axioms import NF2  # local import to avoid a cycle at load

    program = HornProgram()
    program.concept_names = {
        c for c in result.concept_names if c not in (TOP, BOTTOM)
    }
    program.role_names = set(result.role_names)

    for c, sups in result.sub_super.items():
        if c in (TOP, BOTTOM):
            continue
        for d in sups:
            if d == c or d == TOP:
                continue
            if d == BOTTOM:
                # ``c ⊑ ⊥`` ⟹ headless clause ``← c(x)``
                program.integrity.add(IntegrityClause(frozenset({c})))
            else:
                program.definite.add(
                    DefiniteClause(head=d, body=frozenset({c}))
                )

    for c, edge_set in result.edges.items():
        if c in (TOP, BOTTOM):
            continue
        for (role, filler) in edge_set:
            if filler == BOTTOM:
                # An R-edge into ⊥ means the source is unsatisfiable.
                program.integrity.add(IntegrityClause(frozenset({c})))
            else:
                program.role.add(
                    RoleClause(role=role, body=c, filler=filler)
                )

    if axioms is not None:
        for ax in axioms:
            if isinstance(ax, NF2):
                body = frozenset({ax.sub1, ax.sub2})
                if ax.sup == BOTTOM:
                    program.integrity.add(IntegrityClause(body))
                else:
                    program.definite.add(
                        DefiniteClause(head=ax.sup, body=body)
                    )

    return program
