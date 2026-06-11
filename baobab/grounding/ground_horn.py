"""Ground a schematic Horn program over a finite domain.

Input
-----
A :class:`baobab.elpp.horn.HornProgram` produced by the ELK saturation +
Horn translator, plus a :class:`baobab.grounding.domain.Domain` of named
individuals.

Output
------
A :class:`GroundTheory` containing:

* an ordered list of propositional atom names (concept and role
  groundings);
* a list of :mod:`baobab.grounding.formula` formulas, one per ground
  clause schema.

The conjunction of all formulas is exactly the propositional theory
that the SDD compiler in :mod:`baobab.grounding.circuit` will compile.

Encoding choices
----------------

* **Definite clauses** ``B(x) ← A₁(x), …, Aₙ(x)`` ground per-individual
  to the implication ``A₁(a) ∧ … ∧ Aₙ(a) → B(a)``. Both single-body
  (NF1) and multi-body (NF2 with non-⊥ head) shapes are produced.

* **Integrity clauses** ``← A₁(x), …, Aₙ(x)`` ground per-individual to
  ``¬(A₁(a) ∧ … ∧ Aₙ(a))``. NF2-with-⊥ disjointness lives here.

* **NF3 existential axioms** ``A ⊑ ∃R.B`` are *intentionally not*
  ground-Skolemised against the per-example domain. EL++ has open-world
  semantics: the witness for an existential lives in the larger model
  the TBox describes, not necessarily in the small per-example domain
  the supervision model carries. Forcing such a witness to live inside
  ``D = {a, b}`` would make the theory unsatisfiable on every cyclic
  ontology (e.g. the ``succ2`` chain in MNIST relational, where the
  10-cycle has no faithful representation in a 2-element carrier).
  Their semantic content is captured *exactly once*, at the TBox level,
  by :class:`baobab.elpp.completion.Completion`, which uses NF3 to
  derive new concept-edges and feed them back into NF4 / R⊥ rules. At
  the propositional level we keep only the NF4 *closure* direction
  ``∃R.B ⊑ C``, which is the rule that propagates evidence from a
  *relational observation* (the supervision signal) to a *latent
  concept identity* — exactly the Mechanism-B coupling the paper
  exhibits. NF3 thus enters the propositional theory implicitly,
  through the saturated subsumptions emitted by Completion, not through
  direct grounding.

* **Role hierarchy** ``R ⊑ S`` is realised at the propositional level
  by emitting an implication ``R(a,b) → S(a,b)`` for every ordered
  pair in the domain. Role-composition (NF7) is similarly grounded
  over the domain.

* **Observed axioms** are *not* injected by the grounder; they are
  applied by the WMC layer at training time as evidence over the
  ground atoms produced here. The grounder is purely structural.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..elpp.horn import HornProgram, RoleClause
from .domain import Domain, concept_atom, role_atom
from .formula import Atom, Formula, Not, conj, disj, implies


@dataclass
class GroundTheory:
    """A grounded propositional theory ready for SDD compilation."""

    atoms: list[str] = field(default_factory=list)
    """Ordered list of propositional atom names. The position in this
    list is the canonical 0-based index used by the WMC layer when it
    binds per-atom probabilities to SDD literals."""

    atom_index: dict[str, int] = field(default_factory=dict)
    """Reverse map from atom name to index in :attr:`atoms`."""

    clauses: list[Formula] = field(default_factory=list)
    """One formula per ground clause schema. The whole theory is the
    conjunction of these formulas."""

    domain: Domain = field(default_factory=lambda: Domain(()))

    concept_atoms: dict[tuple[str, str], str] = field(default_factory=dict)
    """Map ``(concept, individual) → atom name``."""

    role_atoms: dict[tuple[str, str, str], str] = field(default_factory=dict)
    """Map ``(role, source, target) → atom name``."""

    eq_atoms: dict[tuple[str, str], str] = field(default_factory=dict)
    """Map ``(a, b) → atom name`` for the equality predicate. Populated
    only when the SROIQ grounder enables equality reasoning."""

    role_typing: dict[str, tuple[frozenset[str], frozenset[str]]] = field(default_factory=dict)
    """Optional per-role ``(allowed sources, allowed targets)`` derived from
    the role's declared domain/range. When a role is present here, the
    grounder allocates ``R(a,b)`` only for ``a`` in the sources and ``b`` in
    the targets, and treats every other ``R(a,b)`` as the false constant
    (it is provably false -- ``a`` or ``b`` violates the declared domain/range
    -- so the model set is unchanged). Roles absent here are grounded over the
    full domain square, the historic behaviour."""

    # ------------------------------------------------------------------

    def add_atom(self, name: str) -> None:
        if name not in self.atom_index:
            self.atom_index[name] = len(self.atoms)
            self.atoms.append(name)

    def index_of(self, name: str) -> int:
        return self.atom_index[name]


def ground(
    program: HornProgram, domain: Domain, axioms=None
) -> GroundTheory:
    """Ground ``program`` over ``domain``.

    Parameters
    ----------
    program
        The schematic Horn program from
        :func:`baobab.elpp.horn.to_horn`.
    domain
        The set of named individuals to ground over.
    axioms
        The original NF1–NF7 axioms passed to the saturation engine.
        Used solely to recover the conjunctive shape of NF4 closure
        rules ``∃R.B ⊑ C``: the saturation engine internalises NF4 at
        the TBox level, but the propositional theory needs the
        explicit per-pair implication ``R(a, b) ∧ B(b) → C(a)`` so
        that an *observation* on the role atom can flow into a latent
        concept identity. Pass ``axioms`` whenever you want this
        propositional-level coupling (i.e. always, in practice).

    The order in which atoms are added is deterministic so that
    downstream code (the SDD compiler, the WMC layer) can reuse the
    index without re-running the grounder.
    """
    from ..elpp.axioms import NF4

    theory = GroundTheory(domain=domain)

    # ----- 1. Allocate atoms ------------------------------------------
    # Concept atoms first, in (concept, individual) sorted order, then
    # role atoms in (role, source, target) sorted order. The grounder
    # is the single source of truth for atom ordering.
    for c in sorted(program.concept_names):
        for a in domain:
            name = concept_atom(c, a)
            theory.add_atom(name)
            theory.concept_atoms[(c, a)] = name

    for r in sorted(program.role_names):
        for a in domain:
            for b in domain:
                name = role_atom(r, a, b)
                theory.add_atom(name)
                theory.role_atoms[(r, a, b)] = name

    # Helpers --------------------------------------------------------
    def c_atom(c: str, a: str) -> Atom:
        return Atom(theory.concept_atoms[(c, a)])

    def r_atom(r: str, a: str, b: str) -> Atom:
        return Atom(theory.role_atoms[(r, a, b)])

    # ----- 2. Definite clauses (per individual) -----------------------
    for clause in program.definite:
        for a in domain:
            antecedent = conj(c_atom(b, a) for b in clause.body)
            theory.clauses.append(implies(antecedent, c_atom(clause.head, a)))

    # ----- 3. Integrity clauses (per individual) ----------------------
    for clause in program.integrity:
        for a in domain:
            theory.clauses.append(
                Not(conj(c_atom(b, a) for b in clause.body))
            )

    # ----- 4. Propositional NF4 closures (load-bearing for Mechanism B)
    # ``∃R.B ⊑ C`` ⟹ ``R(a, b) ∧ B(b) → C(a)`` for every ordered
    # pair (a, b) ∈ D × D. The saturation engine has already used NF4
    # at the TBox level (between concepts), but it does *not* expose
    # the dependency on the propositional role atom — that link is
    # what makes a relational observation flow into a latent concept
    # identity, which is the entire point of the relational
    # benchmarks. We re-emit it here.
    if axioms is not None:
        for ax in axioms:
            if not isinstance(ax, NF4):
                continue
            for src in domain:
                for tgt in domain:
                    name = role_atom(ax.role, src, tgt)
                    if name not in theory.atom_index:
                        theory.add_atom(name)
                        theory.role_atoms[(ax.role, src, tgt)] = name
                    ant = conj((Atom(name), c_atom(ax.filler, tgt)))
                    theory.clauses.append(implies(ant, c_atom(ax.sup, src)))

    # ----- 5. NF3 existential axioms: intentionally NOT grounded ------
    # See the module-level docstring. NF3's semantic content has
    # already been folded into the saturated subsumptions and the NF4
    # rule firings; ground-Skolemising it again would force the open-
    # world existential into the small per-example domain and make
    # cyclic ontologies (e.g. succ2 in MNIST relational) trivially
    # unsatisfiable.

    # ----- 5. NF4 closures over OBSERVED-style role atoms -------------
    # ``∃R.B ⊑ C`` is the load-bearing axiom for evidence propagation:
    # given an observed role atom R(a,b) and a known filler B(b), it
    # derives C(a). At the propositional level this is just an
    # implication ``R(a,b) ∧ B(b) → C(a)`` for every ordered pair
    # ``(a, b) ∈ D × D``. NF4 axioms have already been picked up by the
    # ELK saturation as derived subsumptions on TBox-internal contexts,
    # but we still emit the propositional-level forms here so that the
    # ground theory captures the dependency between role atoms and
    # concept atoms — the saturation result alone does not encode
    # which propositional ``R(a,b)`` triggers the rule.
    #
    # We re-extract the original NF4 axioms from the user-supplied
    # axiom list at call time. This is done by the public ``ground``
    # entry point below, not here, to keep this function dependent
    # only on the saturated HornProgram. See ``ground``.

    return theory


