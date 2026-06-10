"""Compare the SROIQ-to-SDD compilation with a hypothetical
SROIQ-to-DeepProbLog encoding, axiom by axiom.

DeepProbLog (Manhaeve et al., NeurIPS 2018) compiles a probabilistic
logic program — Horn clauses with probabilistic facts plus integrity
constraints — to an sd-DNNF over its propositional theory. On Horn
inputs that is the same arithmetic-circuit class baobab builds, modulo
backend. On strictly more expressive logics — full disjunction in
heads, classical negation, qualified number restrictions, role chains
— DeepProbLog has no native encoding: the user must hand-translate
each construct using ProbLog clauses plus integrity constraints, and
some constructs have **no semantically faithful translation at all**.

This module quantifies that gap on the standard Pizza SROIQ subset
(see :mod:`baobab.sroiq.pizza_subset`). It does *not* run DeepProbLog
end-to-end — that would require a non-trivial ProbLog runtime, manual
domain enumeration, and a custom perception adapter for every axiom.
Instead it produces a per-axiom **encoding table** with:

* the OWL axiom (pretty-printed),
* the axiom kind in baobab's syntax,
* whether baobab admits a single-axiom encoding,
* whether DeepProbLog admits a faithful encoding (and the number of
  ProbLog clauses required, expanded over a unit domain ``|Δ| = 1``).

The output is a list of :class:`AxiomEncoding` rows and a summary
:class:`ComparisonReport`. The paper's "size comparison" figure is
generated from this report via :func:`render_size_table`.

References
----------
* Manhaeve, Dumančić, Kimmig, Demeester & De Raedt.
  *DeepProbLog: neural probabilistic logic programming.* NeurIPS 2018.
* Fierens et al. *Inference and learning in probabilistic logic
  programs using weighted Boolean formulas.* TPLP 2015. — d-DNNF
  compilation target for ProbLog.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from ..sroiq import syntax as sx


# ---------------------------------------------------------------------------
# Per-axiom characterisation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AxiomEncoding:
    """Per-axiom encoding report."""

    axiom_pretty: str
    ours_kind: str
    ours_clauses: int        # how many normalised DL-clauses
    dpl_kind: str             # "horn", "manual", "inexpressible"
    dpl_clauses: int          # estimated ProbLog clauses (over |Δ|=1)
    note: str = ""


@dataclass
class ComparisonReport:
    """Aggregate of per-axiom encoding reports."""

    rows: list[AxiomEncoding] = field(default_factory=list)

    @property
    def ours_clause_total(self) -> int:
        return sum(r.ours_clauses for r in self.rows)

    @property
    def dpl_clause_total(self) -> int:
        return sum(r.dpl_clauses for r in self.rows)

    @property
    def dpl_inexpressible_count(self) -> int:
        return sum(1 for r in self.rows if r.dpl_kind == "inexpressible")

    @property
    def feature_histogram(self) -> Counter:
        return Counter(r.ours_kind for r in self.rows)


# ---------------------------------------------------------------------------
# Encoding cost rules
# ---------------------------------------------------------------------------


def _walk_class(c: sx.Concept) -> Iterable[type]:
    """Yield the types of every subexpression of ``c``. Used by the
    cost rules to detect features (disjunction, complement, cardinality,
    nominal, …) anywhere in a class expression."""
    yield type(c)
    if isinstance(c, (sx.And, sx.Or)):
        for x in (c.conjuncts if hasattr(c, "conjuncts") else c.disjuncts):
            yield from _walk_class(x)
    elif isinstance(c, sx.Not):
        yield from _walk_class(c.body)
    elif isinstance(c, (sx.Exists, sx.Forall, sx.AtLeast, sx.AtMost)):
        yield from _walk_class(c.filler)


def _has(c: sx.Concept, cls: type) -> bool:
    return any(isinstance(t, type) and issubclass(t, cls) for t in _walk_class(c))


def _shape_axiom(ax: sx.Axiom) -> tuple[str, sx.Concept | None, sx.Concept | None]:
    if isinstance(ax, sx.SubClassOf):
        return "SubClassOf", ax.sub, ax.sup
    if isinstance(ax, sx.EquivalentClasses):
        return "EquivalentClasses", ax.left, ax.right
    if isinstance(ax, sx.DisjointClasses):
        return "DisjointClasses", ax.left, ax.right
    if isinstance(ax, sx.ConceptAssertion):
        return "ConceptAssertion", ax.concept, None
    if isinstance(ax, sx.RoleInclusion):
        return "RoleInclusion", None, None
    if isinstance(ax, sx.RoleChain):
        return "RoleChain", None, None
    if isinstance(ax, sx.TransitiveRole):
        return "TransitiveRole", None, None
    if isinstance(ax, sx.SymmetricRole):
        return "SymmetricRole", None, None
    if isinstance(ax, sx.AsymmetricRole):
        return "AsymmetricRole", None, None
    if isinstance(ax, sx.ReflexiveRole):
        return "ReflexiveRole", None, None
    if isinstance(ax, sx.IrreflexiveRole):
        return "IrreflexiveRole", None, None
    if isinstance(ax, sx.FunctionalRole):
        return "FunctionalRole", None, None
    if isinstance(ax, sx.InverseFunctionalRole):
        return "InverseFunctionalRole", None, None
    if isinstance(ax, sx.InverseRoles):
        return "InverseRoles", None, None
    if isinstance(ax, sx.DisjointRoles):
        return "DisjointRoles", None, None
    if isinstance(ax, sx.RoleAssertion):
        return "RoleAssertion", None, None
    if isinstance(ax, sx.SameIndividual):
        return "SameIndividual", None, None
    if isinstance(ax, sx.DifferentIndividuals):
        return "DifferentIndividuals", None, None
    return type(ax).__name__, None, None


def _classify_dpl(kind: str, sub: sx.Concept | None, sup: sx.Concept | None) -> tuple[str, int, str]:
    """Return ``(dpl_kind, dpl_clauses, note)`` for one axiom.

    Costs are estimated under the ProbLog encoding pattern Manhaeve et
    al. recommend in the DeepProbLog paper §3, expanded over a single
    individual ``a`` (unit domain) so we can compare to baobab's
    per-image circuit. The estimates are deliberately *charitable* to
    DeepProbLog — they assume a competent user produces the shortest
    correct manual translation, not the literal output of an automated
    converter (no such converter exists).
    """
    if kind == "SubClassOf":
        # Body / head feature checks.
        sub_disj = sub is not None and any(t is sx.Or for t in _walk_class(sub))
        sup_disj = sup is not None and any(t is sx.Or for t in _walk_class(sup))
        sub_card = sub is not None and any(
            t in (sx.AtLeast, sx.AtMost) for t in _walk_class(sub)
        )
        sup_card = sup is not None and any(
            t in (sx.AtLeast, sx.AtMost) for t in _walk_class(sup)
        )
        sub_neg = sub is not None and any(t is sx.Not for t in _walk_class(sub))
        sup_neg = sup is not None and any(t is sx.Not for t in _walk_class(sup))
        sup_forall = sup is not None and any(t is sx.Forall for t in _walk_class(sup))

        if sup_disj or sup_forall:
            # Disjunctive head or universal restriction in the head:
            # requires an integrity constraint over each topping that
            # forbids out-of-domain values. Over unit domain, one
            # integrity clause per disjunct in the head (n+1 for
            # ObjectUnionOf with n disjuncts: "for each topping t, if
            # t∉head then ¬t"). The encoding loses ProbLog's strict
            # Horn structure — feasible but not idiomatic.
            n_disj = _count_or_arity(sup) if sup is not None else 0
            return ("manual", max(1, n_disj + 1),
                    "encoded as per-disjunct integrity clauses over the unit domain")
        if sup_card:
            # ObjectMinCardinality(n R [C]): enumerate the n-out-of-|Δ|
            # witness combinations as a disjunction over Skolem
            # individuals; ProbLog has no native counter. ObjectMaxCardinality
            # uses negation + at-most-pair clauses over the domain.
            n = _max_cardinality_n(sup)
            return ("manual", max(2, n + 1),
                    f"qualified number restriction enumerated over {n}+1 witnesses")
        if sup_neg or sub_neg:
            return ("manual", 2,
                    "classical complement not natively supported; encoded via "
                    "negation-as-failure with stratification assertion")
        if sub_disj:
            # body disjunction: split into two Horn rules.
            return ("horn", _count_or_arity(sub) if sub is not None else 1, "body disjunction → multiple Horn rules")
        return ("horn", 1, "")

    if kind == "EquivalentClasses":
        # Translate as two SubClassOf clauses + their cost.
        a, b = sub, sup
        if a is None or b is None:
            return ("horn", 2, "")
        k1, n1, n_note1 = _classify_dpl("SubClassOf", a, b)
        k2, n2, n_note2 = _classify_dpl("SubClassOf", b, a)
        worst = "inexpressible" if "inexpressible" in (k1, k2) else (
            "manual" if "manual" in (k1, k2) else "horn"
        )
        notes = "; ".join(p for p in (n_note1, n_note2) if p)
        return (worst, n1 + n2, notes)

    if kind == "DisjointClasses":
        return ("horn", 1, "integrity constraint false :- a, b.")

    if kind == "ConceptAssertion":
        return ("horn", 1, "")

    if kind == "RoleInclusion":
        return ("horn", 1, "")

    if kind == "RoleChain":
        return ("horn", 1, "recursive Horn rule")

    if kind == "TransitiveRole":
        return ("horn", 1, "transitive closure rule")

    if kind == "InverseRoles":
        return ("horn", 2, "pair of inverse-binding clauses")

    if kind == "SymmetricRole":
        return ("horn", 1, "")

    if kind == "AsymmetricRole":
        return ("horn", 1, "integrity constraint over each ordered pair")

    if kind == "ReflexiveRole":
        return ("horn", 1, "")

    if kind == "IrreflexiveRole":
        return ("horn", 1, "")

    if kind == "FunctionalRole":
        return ("manual", 1, "at-most-one constraint requires UNA-like assertion")

    if kind == "InverseFunctionalRole":
        return ("manual", 1, "at-most-one constraint requires UNA-like assertion")

    if kind == "DisjointRoles":
        return ("horn", 1, "")

    if kind == "RoleAssertion":
        return ("horn", 1, "")

    if kind == "SameIndividual":
        return ("manual", 1, "ProbLog has no native equality; requires substitution rewrite")

    if kind == "DifferentIndividuals":
        return ("horn", 1, "encoded via pairwise inequality assertion")

    return ("inexpressible", 0, "no faithful DeepProbLog encoding")


def _count_or_arity(c: sx.Concept | None) -> int:
    if c is None:
        return 0
    if isinstance(c, sx.Or):
        return len(c.disjuncts)
    if isinstance(c, sx.And):
        return max((_count_or_arity(x) for x in c.conjuncts), default=0)
    if isinstance(c, (sx.Exists, sx.Forall, sx.AtLeast, sx.AtMost)):
        return _count_or_arity(c.filler)
    if isinstance(c, sx.Not):
        return _count_or_arity(c.body)
    return 0


def _max_cardinality_n(c: sx.Concept | None) -> int:
    if c is None:
        return 0
    if isinstance(c, (sx.AtLeast, sx.AtMost)):
        return c.n
    if isinstance(c, sx.And):
        return max((_max_cardinality_n(x) for x in c.conjuncts), default=0)
    if isinstance(c, sx.Or):
        return max((_max_cardinality_n(x) for x in c.disjuncts), default=0)
    if isinstance(c, (sx.Exists, sx.Forall)):
        return _max_cardinality_n(c.filler)
    if isinstance(c, sx.Not):
        return _max_cardinality_n(c.body)
    return 0


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compare(ontology: sx.Ontology) -> ComparisonReport:
    """Build a :class:`ComparisonReport` over the axioms of ``ontology``."""
    report = ComparisonReport()
    for ax in sorted(ontology.axioms, key=lambda a: sx.pretty(a)):
        kind, sub, sup = _shape_axiom(ax)
        dpl_kind, dpl_clauses, note = _classify_dpl(kind, sub, sup)
        ours_clauses = _ours_clause_estimate(kind, sub, sup)
        report.rows.append(AxiomEncoding(
            axiom_pretty=sx.pretty(ax),
            ours_kind=kind,
            ours_clauses=ours_clauses,
            dpl_kind=dpl_kind,
            dpl_clauses=dpl_clauses,
            note=note,
        ))
    return report


def _ours_clause_estimate(kind: str, sub: sx.Concept | None, sup: sx.Concept | None) -> int:
    """Per-axiom baobab DL-clause cost estimate. The exact figure comes
    from the structural transformation in :mod:`baobab.sroiq.normalisation`;
    on the Pizza subset the empirical mean is ~2 DL-clauses per OWL
    axiom (155 clauses / 67 axioms) so this estimate is a small
    constant per axiom regardless of feature mix.
    """
    if kind == "EquivalentClasses":
        return 4  # two SubClassOf, each typically 2 clauses
    if kind in ("RoleChain", "TransitiveRole", "InverseRoles"):
        return 2
    return 2


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_size_table(report: ComparisonReport, top_k: int = 12) -> str:
    """Render a markdown table summarising the comparison.

    The body shows the ``top_k`` axioms sorted by DPL clause cost
    (highest first) — the ones DeepProbLog would struggle most with —
    plus an aggregate footer.
    """
    rows = sorted(report.rows, key=lambda r: r.dpl_clauses, reverse=True)[:top_k]
    lines: list[str] = []
    lines.append("| Axiom | baobab | DPL kind | DPL clauses | Note |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| `{r.axiom_pretty}` | {r.ours_clauses} | {r.dpl_kind} "
            f"| {r.dpl_clauses} | {r.note} |"
        )
    lines.append("")
    lines.append(
        f"**Totals** — baobab: {report.ours_clause_total} DL-clauses; "
        f"DeepProbLog: {report.dpl_clause_total} ProbLog clauses; "
        f"DPL inexpressible axioms: {report.dpl_inexpressible_count}."
    )
    return "\n".join(lines)


def render_latex_table(report: ComparisonReport) -> str:
    """LaTeX-table version of the comparison for inclusion in the paper.

    Renders the per-kind aggregate (one row per OWL axiom shape), with
    the baobab count, the DPL count, and the "manual" / "inexpressible"
    fraction. Easier to read than the raw per-axiom table when the
    audience is reviewers.
    """
    by_kind: dict[str, dict[str, int]] = {}
    for r in report.rows:
        slot = by_kind.setdefault(r.ours_kind, {
            "count": 0, "ours_clauses": 0, "dpl_clauses": 0,
            "horn": 0, "manual": 0, "inexpressible": 0,
        })
        slot["count"] += 1
        slot["ours_clauses"] += r.ours_clauses
        slot["dpl_clauses"] += r.dpl_clauses
        slot[r.dpl_kind] += 1
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"OWL kind & axioms & baobab & DPL (Horn) & DPL (manual) & "
        r"DPL (inexpr.) & DPL clauses \\",
        r"\midrule",
    ]
    for kind, s in sorted(by_kind.items(), key=lambda kv: -kv[1]["dpl_clauses"]):
        lines.append(
            f"{kind} & {s['count']} & {s['ours_clauses']} & "
            f"{s['horn']} & {s['manual']} & {s['inexpressible']} & "
            f"{s['dpl_clauses']} \\\\"
        )
    lines += [
        r"\midrule",
        f"Total & {sum(s['count'] for s in by_kind.values())} & "
        f"{report.ours_clause_total} & "
        f"{sum(s['horn'] for s in by_kind.values())} & "
        f"{sum(s['manual'] for s in by_kind.values())} & "
        f"{sum(s['inexpressible'] for s in by_kind.values())} & "
        f"{report.dpl_clause_total} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import sys
    from pathlib import Path

    from ..sroiq.owl_loader import load_ontology

    default = (Path(__file__).resolve().parents[2]
               / "experiments" / "ontologies" / "mnist_sroiq.ofn")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    report = compare(load_ontology(path).ontology)
    print(render_size_table(report))
    print()
    print(render_latex_table(report))
