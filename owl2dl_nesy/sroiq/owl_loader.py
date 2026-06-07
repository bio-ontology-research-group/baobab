"""Load an OWL ontology into the SROIQ syntax of :mod:`owl2dl_nesy.sroiq.syntax`.

This module is a thin translation layer on top of the
`horned-owl <https://github.com/phillord/horned-owl>`__ parser, surfaced
to Python as ``py_horned_owl``. Horned-owl handles every standard OWL 2
serialisation (RDF/XML, OWL/XML, Functional Syntax, Manchester Syntax)
in a single Rust-implemented parser; we map its structural axiom model
into the dataclasses of :mod:`owl2dl_nesy.sroiq.syntax`.

Construct coverage matches the SROIQ syntax module:

* Atomic class names; ``owl:Thing`` and ``owl:Nothing``.
* ``ObjectIntersectionOf``, ``ObjectUnionOf``, ``ObjectComplementOf``.
* ``ObjectSomeValuesFrom``, ``ObjectAllValuesFrom``.
* ``ObjectHasValue`` — desugared to ``∃R.{a}``.
* ``ObjectHasSelf``.
* ``ObjectOneOf`` — desugared to ``{a1} ⊔ {a2} ⊔ …`` (one-individual
  variant collapses to a single nominal).
* ``ObjectMinCardinality``, ``ObjectMaxCardinality`` — both unqualified
  and qualified (filler from horned-owl is ``owl:Thing`` for the
  unqualified case, which we map to :class:`owl2dl_nesy.sroiq.syntax.Top`).
* ``ObjectExactCardinality(n R [C])`` — desugared to
  ``≥n R.C ⊓ ≤n R.C``.
* ``ObjectInverseOf(R)`` in any role position.

Axioms translated:

* ``SubClassOf``, ``EquivalentClasses`` (n-ary, split into pairwise),
  ``DisjointClasses`` (n-ary, pairwise),
  ``DisjointUnion(C, D1 … Dn)`` (split into ``C ≡ D1 ⊔ … ⊔ Dn`` and
  pairwise ``DisjointClasses``).
* ``SubObjectPropertyOf`` (atomic or ``ObjectPropertyChain``),
  ``EquivalentObjectProperties`` (pairwise), ``DisjointObjectProperties``
  (pairwise), ``InverseObjectProperties``.
* ``FunctionalObjectProperty``, ``InverseFunctionalObjectProperty``,
  ``TransitiveObjectProperty``, ``SymmetricObjectProperty``,
  ``AsymmetricObjectProperty``, ``ReflexiveObjectProperty``,
  ``IrreflexiveObjectProperty``.
* ``ObjectPropertyDomain(R, C)`` → ``∃R.⊤ ⊑ C``.
* ``ObjectPropertyRange(R, C)`` → ``⊤ ⊑ ∀R.C``.
* ``ClassAssertion``, ``ObjectPropertyAssertion``,
  ``NegativeObjectPropertyAssertion`` (encoded as
  ``{a} ⊓ ∃R.{b} ⊑ ⊥``),
  ``SameIndividual`` (pairwise), ``DifferentIndividuals`` (pairwise).

Out of scope (silently dropped, but tallied in
:attr:`LoadResult.skipped` so a downstream paper script can report
exactly which fragment of the input was preserved):

* All ``Declaration*`` components (typing only).
* All annotation components (``AnnotationAssertion``,
  ``OntologyAnnotation``, ``SubAnnotationPropertyOf``, …).
* All ``Data*`` axioms and any datatype-valued class expressions.
* ``HasKey`` — strictly outside the SROIQ fragment.
* SWRL rule components.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pyhornedowl as _h

from . import syntax as sx


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


@dataclass
class LoadResult:
    """The product of loading an OWL file.

    ``ontology`` carries the translated axioms. ``skipped`` is a
    per-component-kind counter of dropped axioms (annotations,
    declarations, datatypes, …) — useful for an experiment log so
    reviewers can see which fragment of the source ontology was
    preserved.
    """

    ontology: sx.Ontology
    skipped: Counter = field(default_factory=Counter)


# Map file extension -> py-horned-owl serialization tag. The 1.x
# ``open_ontology`` auto-detector treats a path that does not exist as
# inline text and, for paths it does open, can misparse; we therefore
# load from file with an explicit serialization keyed off the extension.
_SERIALIZATION_BY_SUFFIX = {
    ".owl": "rdf",   # RDF/XML (the OBO / pizza convention)
    ".rdf": "rdf",
    ".ofn": "ofn",   # OWL functional syntax
    ".fss": "ofn",
    ".owx": "owx",   # OWL/XML
    ".xml": "owx",
}


def _open_ontology_file(path: str | Path):
    """Open an ontology from disk with an explicit, extension-derived
    serialization, falling back to the auto-detecting reader."""
    p = Path(path)
    serialization = _SERIALIZATION_BY_SUFFIX.get(p.suffix.lower())
    open_from_file = getattr(_h, "open_ontology_from_file", None)
    if open_from_file is not None:
        try:
            if serialization is not None:
                return open_from_file(str(p), serialization)
            return open_from_file(str(p))
        except Exception:
            # Fall through to the text-based reader on the file contents.
            pass
    text = p.read_text()
    if serialization is not None:
        return _h.open_ontology(text, serialization)
    return _h.open_ontology(text)


def load_ontology(path: str | Path) -> LoadResult:
    """Read an OWL ontology from disk and translate it into SROIQ syntax.

    Horned-owl auto-detects the serialisation from the file extension
    and contents (RDF/XML ``.owl``, Functional Syntax ``.ofn`` /
    ``.fss``, OWL/XML ``.xml``, …). Axioms outside the SROIQ surface
    (data properties, annotations, declarations) are silently skipped
    and counted, rather than raising — the right policy for real
    corpora that routinely include annotation-only axioms even when
    the logical signature is in scope.
    """
    onto = _open_ontology_file(path)
    out = sx.Ontology()
    skipped: Counter = Counter()
    for ax in onto.get_axioms():
        _translate(ax.component, out, skipped)
    return LoadResult(ontology=out, skipped=skipped)


def load_axioms(path: str | Path) -> Iterable[sx.Axiom]:
    """Shortcut: return just the axioms (no skip log, no metadata)."""
    return load_ontology(path).ontology.axioms


# ---------------------------------------------------------------------------
# IRI shortening
# ---------------------------------------------------------------------------


_OWL_THING = "http://www.w3.org/2002/07/owl#Thing"
_OWL_NOTHING = "http://www.w3.org/2002/07/owl#Nothing"


def _iri_short(iri: str) -> str:
    """Return the local part of an IRI for use as a owl2dl_nesy identifier.

    Falls back to the full IRI string if no fragment or path separator
    is present. The Pizza ontology is fully fragment-prefixed against
    its own base, so this gives ``American``, ``MozzarellaTopping``,
    matching the labels in the OWL editor one-to-one.
    """
    if "#" in iri:
        return iri.rsplit("#", 1)[1]
    if "/" in iri:
        return iri.rsplit("/", 1)[1]
    return iri


def _iri_of(node) -> str:
    """Extract an IRI string from a horned-owl ``Class``, ``ObjectProperty``,
    ``NamedIndividual``, or ``IRI`` value. Horned-owl exposes the IRI
    on a ``.first`` attribute for those wrapper types and as a plain
    string for ``IRI`` instances.
    """
    if isinstance(node, str):
        return node
    # Class / ObjectProperty / NamedIndividual — IRI sits in .first; the
    # value itself may already be an IRI wrapper (with its own .first)
    # or a plain string.
    inner = getattr(node, "first", node)
    if isinstance(inner, str):
        return inner
    inner2 = getattr(inner, "first", inner)
    return str(inner2)


# ---------------------------------------------------------------------------
# Class expression translation
# ---------------------------------------------------------------------------


def _xlate_class(ce) -> sx.Concept:
    """Translate a horned-owl class expression into a SROIQ concept."""
    kind = type(ce).__name__
    if kind == "Class":
        iri = _iri_of(ce)
        if iri == _OWL_THING:
            return sx.Top()
        if iri == _OWL_NOTHING:
            return sx.Bottom()
        return sx.ConceptName(_iri_short(iri))
    if kind == "ObjectIntersectionOf":
        return sx.mkAnd(*(_xlate_class(x) for x in ce.first))
    if kind == "ObjectUnionOf":
        return sx.mkOr(*(_xlate_class(x) for x in ce.first))
    if kind == "ObjectComplementOf":
        return sx.Not(_xlate_class(ce.first))
    if kind == "ObjectSomeValuesFrom":
        return sx.Exists(_xlate_role(ce.ope), _xlate_class(ce.bce))
    if kind == "ObjectAllValuesFrom":
        return sx.Forall(_xlate_role(ce.ope), _xlate_class(ce.bce))
    if kind == "ObjectHasValue":
        return sx.Exists(_xlate_role(ce.ope), sx.Nominal(_iri_short(_iri_of(ce.i))))
    if kind == "ObjectHasSelf":
        # horned-owl uses .first for the property here (no .ope wrapper).
        ope = getattr(ce, "ope", None) or getattr(ce, "first")
        return sx.HasSelf(_xlate_role(ope))
    if kind == "ObjectOneOf":
        inds = [_iri_short(_iri_of(i)) for i in ce.first]
        if len(inds) == 1:
            return sx.Nominal(inds[0])
        return sx.mkOr(*(sx.Nominal(a) for a in inds))
    if kind == "ObjectMinCardinality":
        return sx.AtLeast(ce.n, _xlate_role(ce.ope), _xlate_class(ce.bce))
    if kind == "ObjectMaxCardinality":
        return sx.AtMost(ce.n, _xlate_role(ce.ope), _xlate_class(ce.bce))
    if kind == "ObjectExactCardinality":
        r = _xlate_role(ce.ope)
        f = _xlate_class(ce.bce)
        return sx.mkAnd(sx.AtLeast(ce.n, r, f), sx.AtMost(ce.n, r, f))
    raise UnsupportedConstruct(f"class expression: {kind}")


def _xlate_role(ope) -> sx.RoleExpression | str:
    """Translate an object-property expression."""
    kind = type(ope).__name__
    if kind == "ObjectProperty":
        return _iri_short(_iri_of(ope))
    if kind == "InverseObjectProperty":
        # ObjectInverseOf(R) → InverseRole(R).
        return sx.InverseRole(_iri_short(_iri_of(ope.first)))
    if kind == "IRI":
        return _iri_short(str(ope))
    raise UnsupportedConstruct(f"object-property expression: {kind}")


def _role_name(ope) -> str:
    """Extract a *named* role from an object-property expression. Used
    in RBox axioms whose target type is :data:`str` (not the broader
    ``RoleExpression``). Refuses ``ObjectInverseOf(R)``."""
    r = _xlate_role(ope)
    if isinstance(r, str):
        return r
    if isinstance(r, sx.RoleName):
        return r.name
    raise UnsupportedConstruct(
        f"named role expected but got {type(r).__name__}"
    )


class UnsupportedConstruct(NotImplementedError):
    """Raised by translation when a construct outside the SROIQ surface
    is encountered. Caught at the axiom level so the bad axiom is
    tallied and skipped rather than aborting the whole load."""


# ---------------------------------------------------------------------------
# Axiom translation
# ---------------------------------------------------------------------------


def _translate(comp, out: sx.Ontology, skipped: Counter) -> None:
    kind = type(comp).__name__

    # Fast skip lists --------------------------------------------------------

    if kind.startswith("Declare"):
        skipped[kind] += 1
        return
    if "Annotation" in kind:
        skipped[kind] += 1
        return
    if "Data" in kind and kind != "DataProperty":
        skipped[kind] += 1
        return
    if kind in ("HasKey", "Rule", "Variable", "DGAxiom"):
        skipped[kind] += 1
        return

    try:
        if kind == "SubClassOf":
            out.add(sx.SubClassOf(_xlate_class(comp.sub), _xlate_class(comp.sup)))
            return

        if kind == "EquivalentClasses":
            ces = [_xlate_class(c) for c in comp.first]
            for i in range(len(ces) - 1):
                out.add(sx.EquivalentClasses(ces[i], ces[i + 1]))
            return

        if kind == "DisjointClasses":
            ces = [_xlate_class(c) for c in comp.first]
            for i in range(len(ces)):
                for j in range(i + 1, len(ces)):
                    out.add(sx.DisjointClasses(ces[i], ces[j]))
            return

        if kind == "DisjointUnion":
            head = _xlate_class(comp.first)
            ces = [_xlate_class(c) for c in comp.second]
            out.add(sx.EquivalentClasses(head, sx.mkOr(*ces)))
            for i in range(len(ces)):
                for j in range(i + 1, len(ces)):
                    out.add(sx.DisjointClasses(ces[i], ces[j]))
            return

        # RBox -------------------------------------------------------------

        if kind == "SubObjectPropertyOf":
            # horned-owl encodes ObjectPropertyChain as a plain Python
            # list of property expressions on ``comp.sub`` (no wrapper
            # class). An atomic SubObjectPropertyOf has a single
            # property expression on ``comp.sub``.
            if isinstance(comp.sub, list):
                chain = tuple(_role_name(r) for r in comp.sub)
                out.add(sx.RoleChain(chain, _role_name(comp.sup)))
            elif type(comp.sub).__name__ == "ObjectPropertyChain":
                chain = tuple(_role_name(r) for r in comp.sub.first)
                out.add(sx.RoleChain(chain, _role_name(comp.sup)))
            else:
                out.add(sx.RoleInclusion(_role_name(comp.sub), _role_name(comp.sup)))
            return

        if kind == "EquivalentObjectProperties":
            roles = [_role_name(r) for r in comp.first]
            for i in range(len(roles) - 1):
                out.add(sx.RoleInclusion(roles[i], roles[i + 1]))
                out.add(sx.RoleInclusion(roles[i + 1], roles[i]))
            return

        if kind == "DisjointObjectProperties":
            roles = [_role_name(r) for r in comp.first]
            for i in range(len(roles)):
                for j in range(i + 1, len(roles)):
                    out.add(sx.DisjointRoles(roles[i], roles[j]))
            return

        if kind == "InverseObjectProperties":
            out.add(sx.InverseRoles(_role_name(comp.first), _role_name(comp.second)))
            return

        if kind == "FunctionalObjectProperty":
            out.add(sx.FunctionalRole(_role_name(comp.first)))
            return

        if kind == "InverseFunctionalObjectProperty":
            out.add(sx.InverseFunctionalRole(_role_name(comp.first)))
            return

        if kind == "TransitiveObjectProperty":
            out.add(sx.TransitiveRole(_role_name(comp.first)))
            return

        if kind == "SymmetricObjectProperty":
            out.add(sx.SymmetricRole(_role_name(comp.first)))
            return

        if kind == "AsymmetricObjectProperty":
            out.add(sx.AsymmetricRole(_role_name(comp.first)))
            return

        if kind == "ReflexiveObjectProperty":
            out.add(sx.ReflexiveRole(_role_name(comp.first)))
            return

        if kind == "IrreflexiveObjectProperty":
            out.add(sx.IrreflexiveRole(_role_name(comp.first)))
            return

        if kind == "ObjectPropertyDomain":
            r = _xlate_role(comp.ope)
            out.add(sx.SubClassOf(sx.Exists(r, sx.Top()), _xlate_class(comp.ce)))
            return

        if kind == "ObjectPropertyRange":
            r = _xlate_role(comp.ope)
            out.add(sx.SubClassOf(sx.Top(), sx.Forall(r, _xlate_class(comp.ce))))
            return

        # ABox -------------------------------------------------------------

        if kind == "ClassAssertion":
            out.add(sx.ConceptAssertion(
                _xlate_class(comp.ce),
                _iri_short(_iri_of(comp.i)),
            ))
            return

        if kind == "ObjectPropertyAssertion":
            src = (comp.from_ if hasattr(comp, "from_")
                   else comp.subject if hasattr(comp, "subject")
                   else comp.source)
            tgt = (comp.to if hasattr(comp, "to")
                   else comp.object if hasattr(comp, "object")
                   else comp.target)
            out.add(sx.RoleAssertion(
                _role_name(comp.ope),
                _iri_short(_iri_of(src)),
                _iri_short(_iri_of(tgt)),
            ))
            return

        if kind == "NegativeObjectPropertyAssertion":
            src = (comp.from_ if hasattr(comp, "from_")
                   else comp.subject if hasattr(comp, "subject")
                   else comp.source)
            tgt = (comp.to if hasattr(comp, "to")
                   else comp.object if hasattr(comp, "object")
                   else comp.target)
            a = _iri_short(_iri_of(src))
            b = _iri_short(_iri_of(tgt))
            r = _xlate_role(comp.ope)
            out.add(sx.SubClassOf(
                sx.mkAnd(sx.Nominal(a), sx.Exists(r, sx.Nominal(b))),
                sx.Bottom(),
            ))
            return

        if kind == "SameIndividual":
            inds = [_iri_short(_iri_of(i)) for i in comp.first]
            for i in range(len(inds) - 1):
                out.add(sx.SameIndividual(inds[i], inds[i + 1]))
            return

        if kind == "DifferentIndividuals":
            inds = [_iri_short(_iri_of(i)) for i in comp.first]
            for i in range(len(inds)):
                for j in range(i + 1, len(inds)):
                    out.add(sx.DifferentIndividuals(inds[i], inds[j]))
            return

        # Imports / ontology metadata (rare, but appear in some files).
        if kind in ("Import", "OntologyID"):
            skipped[kind] += 1
            return

        skipped[kind] += 1

    except UnsupportedConstruct as exc:
        skipped[f"{kind}/{exc}"] += 1
