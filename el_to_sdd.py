#!/usr/bin/env python3
"""
From EL Ontologies to Weighted Model Counting via Sentential Decision Diagrams
===============================================================================

This prototype implements the pipeline described in the paper for compiling
an EL description logic ontology into a propositional circuit (SDD) that
supports weighted model counting (WMC).

Why this is useful
------------------
In probabilistic ontology reasoning, each axiom may hold with some probability.
We want to answer: "Given these uncertain axioms, what is the probability that
a particular subsumption (e.g., A ⊑ C) is entailed?"  This is exactly a
weighted model counting problem: count the satisfying assignments of the
compiled circuit, weighted by axiom probabilities.

Pipeline overview
-----------------
The pipeline has 7 stages, each building on the previous:

  Stage 1: ONTOLOGY REPRESENTATION
    Parse/build a normalized EL+ ontology: concepts, roles, GCIs, role
    inclusions, and role chains.

  Stage 2: ELK-STYLE SATURATION (Forward Completion)
    Apply the 9 optimized ELK inference rules (from Fig. 3 of the ELK paper)
    to derive all entailed subsumptions and links.  Crucially, we record
    *which* grounded rule instance justified each derivation — these become
    the "explanations" we need for the propositional encoding.

  Stage 3: CLARK COMPLETION
    For each derived atom h, collect all grounded rule bodies that can
    derive it and form the biconditional:
        h  <->  body_1  OR  body_2  OR  ...  OR  body_k
    This says: "h holds if and only if at least one of its justifications
    holds."  For monotone Datalog (which EL completion is), the Clark
    completion coincides with the least fixed-point semantics.

  Stage 4: SCC DETECTION
    The dependency graph among derived atoms may contain cycles (e.g.,
    A ⊑ B ⊑ ... ⊑ A through existential/conjunction chains).  We use
    Tarjan's algorithm to find strongly connected components (SCCs).
    Acyclic atoms need no special treatment; cyclic SCCs need unrolling.

  Stage 5: PROPOSITIONAL COMPILATION WITH TIME-STAMPED UNROLLING
    - Acyclic atoms: the biconditional from Stage 3 is directly usable.
    - Cyclic SCCs: we "unroll" the fixed-point iteration into propositional
      logic by creating time-stamped copies x_h^(0), x_h^(1), ..., x_h^(T):
        x_h^(0) <-> FALSE                           (nothing derived yet)
        x_h^(t+1) <-> x_h^(t) OR ⋁_j(⋀ body_j^(t))  (one more iteration)
      The local bound T = |SCC| suffices (each iteration must derive at
      least one new atom, or the fixed point is reached).  This is much
      cheaper than global unrolling with T = |all atoms|.

  Stage 6: CNF CONVERSION
    Apply the Tseitin transformation to convert the nested propositional
    formulas into CNF (conjunctive normal form), suitable for SDD compilers
    or SAT solvers.

  Stage 7: WEIGHTED MODEL COUNTING
    Assign weights to the input axiom variables (each GCI gets a probability
    of being "active") and compute the weighted model count.  This gives
    P(query is entailed).  Can use PySDD for efficient SDD-based WMC, or
    fall back to naive enumeration for small instances.

Key distinction: input vs. derived variables
--------------------------------------------
- INPUT variables (α_i): one per ontology axiom (GCI, role inclusion, etc.).
  These are FREE — they represent whether each axiom is "active."  In
  standard (non-probabilistic) reasoning, all are set to TRUE.  In
  probabilistic reasoning, each has a probability weight.

- DERIVED variables (x_h): one per completion atom (subsumption, link, init).
  These are DEFINED by the Clark completion biconditionals — their truth
  value is uniquely determined by the input variables.

References
----------
- ELK paper: Kazakov, Krotzsch, Simancik. "The Incredible ELK" (JAIR 2014)
- SDD: Darwiche. "SDD: A New Canonical Representation of Propositional
  Knowledge Bases" (IJCAI 2011)
- Clark completion: Clark. "Negation as Failure" (1978)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional


###############################################################################
#                                                                             #
#   STAGE 1: EL ONTOLOGY REPRESENTATION                                      #
#                                                                             #
#   We represent normalized EL+ ontologies.  "Normalized" means every GCI     #
#   has one of these forms:                                                   #
#     A ⊑ B          (atomic subsumption)                                     #
#     A ⊑ ∃R.B       (existential on the right)                              #
#     ∃R.A ⊑ B       (existential on the left)                               #
#     A1 ⊓ A2 ⊑ B    (conjunction on the left)                               #
#     A ⊑ B1 ⊓ B2    (conjunction on the right)                              #
#   plus role inclusions R ⊑ S and role chains R1 ∘ R2 ⊑ S.                  #
#                                                                             #
#   In practice, full normalization is a preprocessing step; here we allow    #
#   nested concept expressions for convenience and handle them in the         #
#   saturation rules.                                                         #
#                                                                             #
###############################################################################

# --- Concept expressions ---

@dataclass(frozen=True)
class AtomicConcept:
    """A named concept (e.g., 'Person', 'Disease')."""
    name: str
    def __repr__(self): return self.name

@dataclass(frozen=True)
class Top:
    """The top concept ⊤ — everything is an instance of ⊤."""
    def __repr__(self): return "⊤"

@dataclass(frozen=True)
class Bottom:
    """The bottom concept ⊥ — nothing is an instance of ⊥ (inconsistency marker)."""
    def __repr__(self): return "⊥"

@dataclass(frozen=True)
class Conjunction:
    """Conjunction D1 ⊓ D2 — instances must belong to both D1 and D2."""
    left: object
    right: object
    def __repr__(self): return f"({self.left} ⊓ {self.right})"

@dataclass(frozen=True)
class ExistentialRestriction:
    """Existential restriction ∃R.C — instances that have an R-successor in C."""
    role: str
    filler: object
    def __repr__(self): return f"∃{self.role}.{self.filler}"

TOP = Top()
BOT = Bottom()

# --- Ontology axioms ---

@dataclass(frozen=True)
class GCI:
    """General Concept Inclusion: C ⊑ D (every instance of C is also in D)."""
    lhs: object
    rhs: object
    def __repr__(self): return f"{self.lhs} ⊑ {self.rhs}"

@dataclass(frozen=True)
class RoleInclusion:
    """Role inclusion: R ⊑ S (if x is R-related to y, then x is S-related to y)."""
    sub_role: str
    super_role: str
    def __repr__(self): return f"{self.sub_role} ⊑ {self.super_role}"

@dataclass(frozen=True)
class RoleChain:
    """Role chain axiom: R1 ∘ R2 ⊑ S (composing R1 then R2 implies S)."""
    role1: str
    role2: str
    super_role: str
    def __repr__(self): return f"{self.role1} ∘ {self.role2} ⊑ {self.super_role}"


class ELOntology:
    """
    A normalized EL+ ontology consisting of:
      - GCIs (General Concept Inclusions)
      - Role inclusions (R ⊑ S)
      - Role chain axioms (R1 ∘ R2 ⊑ S)
    """

    def __init__(self):
        self.gcis: list[GCI] = []
        self.role_inclusions: list[RoleInclusion] = []
        self.role_chains: list[RoleChain] = []

    def add_gci(self, lhs, rhs) -> GCI:
        gci = GCI(lhs, rhs)
        self.gcis.append(gci)
        return gci

    def add_role_inclusion(self, sub, sup):
        self.role_inclusions.append(RoleInclusion(sub, sup))

    def add_role_chain(self, r1, r2, s):
        self.role_chains.append(RoleChain(r1, r2, s))

    def get_all_concepts(self) -> set:
        """Collect every concept expression that appears anywhere in the ontology."""
        concepts = set()
        for gci in self.gcis:
            _collect_concepts(gci.lhs, concepts)
            _collect_concepts(gci.rhs, concepts)
        return concepts

    def get_all_roles(self) -> set[str]:
        """Collect every role name that appears in the ontology."""
        roles = set()
        for gci in self.gcis:
            _collect_roles(gci.lhs, roles)
            _collect_roles(gci.rhs, roles)
        for ri in self.role_inclusions:
            roles.add(ri.sub_role)
            roles.add(ri.super_role)
        for rc in self.role_chains:
            roles.update([rc.role1, rc.role2, rc.super_role])
        return roles

    def role_hierarchy_closure(self) -> dict[str, set[str]]:
        """
        Compute the reflexive transitive closure of role inclusions.

        Returns a dict mapping each role R to the set of all roles S such
        that R ⊑* S (R is a sub-role of S, possibly through a chain of
        role inclusions).  This is used when grounding rules: wherever a
        rule references role R, we also generate instances for all
        super-roles of R.
        """
        roles = self.get_all_roles()
        # Start with reflexive closure: every role includes itself
        closure = {r: {r} for r in roles}
        for ri in self.role_inclusions:
            closure.setdefault(ri.sub_role, {ri.sub_role}).add(ri.super_role)
        # Iterate until no more super-roles are discovered (transitive closure)
        changed = True
        while changed:
            changed = False
            for r in roles:
                for s in list(closure.get(r, set())):
                    for t in list(closure.get(s, set())):
                        if t not in closure[r]:
                            closure[r].add(t)
                            changed = True
        return closure


def _collect_concepts(expr, out: set):
    """Recursively collect all concept sub-expressions."""
    out.add(expr)
    if isinstance(expr, Conjunction):
        _collect_concepts(expr.left, out)
        _collect_concepts(expr.right, out)
    elif isinstance(expr, ExistentialRestriction):
        _collect_concepts(expr.filler, out)

def _collect_roles(expr, out: set):
    """Recursively collect all role names from a concept expression."""
    if isinstance(expr, ExistentialRestriction):
        out.add(expr.role)
        _collect_roles(expr.filler, out)
    elif isinstance(expr, Conjunction):
        _collect_roles(expr.left, out)
        _collect_roles(expr.right, out)


###############################################################################
#                                                                             #
#   STAGE 2: ELK-STYLE SATURATION (Forward Completion)                        #
#                                                                             #
#   This implements the 9 optimized inference rules from ELK (Fig. 3).        #
#   The saturation computes a "closure" — the set of all atoms derivable      #
#   from the ontology — using a worklist algorithm.                           #
#                                                                             #
#   There are three kinds of derived atoms:                                   #
#     - SubsumptionAtom(C, D):  "C ⊑ D"  (C is subsumed by D)               #
#     - LinkAtom(E, R, C):      "E --R--> C"  (E has an R-link to C)         #
#     - InitAtom(C):            "init(C)"  (C is reachable / initialized)    #
#                                                                             #
#   For each derived atom, we record ALL grounded rule instances that can     #
#   derive it (there may be multiple justifications).  This is essential      #
#   for building the Clark completion in Stage 3.                             #
#                                                                             #
#   Additionally, we track INPUT axiom variables (InputAxiomVar) that         #
#   appear in rule bodies whenever a rule references an ontology axiom.       #
#   These are the "free" variables in the propositional encoding.             #
#                                                                             #
###############################################################################

# --- Atom types (propositional variables in the encoding) ---

@dataclass(frozen=True)
class SubsumptionAtom:
    """Derived atom x_{C ⊑ D}: represents that C is subsumed by D."""
    sub: object
    sup: object
    def __repr__(self): return f"x[{self.sub} ⊑ {self.sup}]"

@dataclass(frozen=True)
class LinkAtom:
    """Derived atom x_{E --R--> C}: represents a role link from E to C via R."""
    source: object
    role: str
    target: object
    def __repr__(self): return f"x[{self.source} -{self.role}-> {self.target}]"

@dataclass(frozen=True)
class InitAtom:
    """Derived atom x_{init(C)}: represents that concept C has been initialized
    (is reachable in the completion and needs its own completion rules applied)."""
    concept: object
    def __repr__(self): return f"x[init({self.concept})]"

@dataclass(frozen=True)
class InputAxiomVar:
    """
    Input variable α_i for an ontology axiom.

    These are FREE variables — not defined by any biconditional.  In standard
    reasoning, all are TRUE.  In probabilistic reasoning, each is assigned
    a weight (probability of the axiom being active).

    When we compute WMC, each truth assignment to input variables selects
    a "sub-ontology", and the derived variables are uniquely determined
    by the Clark completion.
    """
    axiom: object
    def __repr__(self): return f"α[{self.axiom}]"


class ELKSaturation:
    """
    Forward completion engine implementing the ELK optimized rules.

    The 9 rules from ELK Fig. 3:
    ┌─────────────────────────────────────────────────────────────────┐
    │ R0:       init(C)                          => C ⊑ C            │
    │ R⊤:       init(C)                          => C ⊑ ⊤            │
    │ R⊑:       C ⊑ D, (D ⊑ E) ∈ O              => C ⊑ E            │
    │ R⁻_⊓:     C ⊑ D1 ⊓ D2                     => C ⊑ D1, C ⊑ D2  │
    │ R⁺_⊓:     C ⊑ D1, C ⊑ D2, D1⊓D2 occurs   => C ⊑ D1 ⊓ D2    │
    │ R⁻_∃:     C ⊑ ∃R.D                        => C --R--> D       │
    │ R⁺_∃:     E --R--> C, C ⊑ D, R ⊑* S       => E ⊑ ∃S.D        │
    │ R⊥:       E --R--> C, C ⊑ ⊥                => E ⊑ ⊥            │
    │ R∘:       E --R1--> C, C --R2--> D,        => E --S--> D       │
    │            (R1∘R2 ⊑ S) ∈ O                                     │
    │ R↝:       E --R--> C                       => init(C)          │
    └─────────────────────────────────────────────────────────────────┘

    The saturation uses a worklist (queue): whenever a new atom is derived,
    it is added to the queue.  Processing an atom from the queue triggers
    all rules whose preconditions are now newly satisfied.
    """

    def __init__(self, ontology: ELOntology):
        self.ontology = ontology
        self.role_closure = ontology.role_hierarchy_closure()

        # Index GCIs by their left-hand side for fast lookup in R⊑ rule
        self.gcis_by_lhs: dict[object, list[GCI]] = defaultdict(list)
        for gci in ontology.gcis:
            self.gcis_by_lhs[gci.lhs].append(gci)

        # The three sets that constitute the "Closure"
        self.subsumptions: set[SubsumptionAtom] = set()
        self.links: set[LinkAtom] = set()
        self.inits: set[InitAtom] = set()

        # Grounded rules: for each derived atom (head), store all rule
        # instances that can derive it.  Each instance is a (rule_name, body)
        # pair where body is a frozenset of atoms appearing in the rule body.
        self.rules: dict[object, list[tuple[str, frozenset]]] = defaultdict(list)

        # Worklist for the saturation loop
        self._queue: list = []

        # Precompute: all conjunction concepts appearing in the ontology
        # (needed for R⁺_⊓ which only fires when D1 ⊓ D2 actually occurs)
        self._conjunction_targets = self._find_all_conjunctions()

        # Precompute: all existential expressions ∃R.D occurring as
        # subexpressions of the ontology — the side condition for R⁺∃.
        # Without this, R⁺∃ on a cyclic role chain (e.g. Nine ⊑ ∃succ.Zero
        # closing a Zero→One→…→Nine cycle) produces ever-deeper
        # ∃succ.∃succ.… sups and saturation never terminates.
        self._signature_existentials: set[ExistentialRestriction] = set()
        all_subexprs: set = set()
        for gci in ontology.gcis:
            _collect_concepts(gci.lhs, all_subexprs)
            _collect_concepts(gci.rhs, all_subexprs)
        for e in all_subexprs:
            if isinstance(e, ExistentialRestriction):
                self._signature_existentials.add(e)

    # --- Internal: add a new derived atom ---

    def _add_subsumption(self, sub, sup, rule_name, body):
        """Record a new subsumption C ⊑ D and the rule instance that derived it."""
        atom = SubsumptionAtom(sub, sup)
        self.rules[atom].append((rule_name, frozenset(body)))
        if atom not in self.subsumptions:
            self.subsumptions.add(atom)
            self._queue.append(("sub", atom))

    def _add_link(self, source, role, target, rule_name, body):
        """Record a new link E --R--> C and the rule instance that derived it."""
        atom = LinkAtom(source, role, target)
        self.rules[atom].append((rule_name, frozenset(body)))
        if atom not in self.links:
            self.links.add(atom)
            self._queue.append(("link", atom))

    def _add_link_with_role_hierarchy(self, source, role, target, rule_name, body):
        """Add E --R--> C and propagate to every strict super-role of R.

        Standard ELK: the role-hierarchy closure should always be reflected
        on the link side — whenever ``R ⊑* S`` and ``E --R--> C`` is derived,
        ``E --S--> C`` is also entailed (the existential restriction
        ``∃R.C ⊑ ∃S.C`` follows directly from R ⊑ S).

        ``_add_link`` itself does NOT do this propagation; callers that want
        it must use this helper. R⁻∃ has long open-coded the equivalent
        loop; R∘ historically did not, leaving a completeness gap when a
        chain head was placed under a super-role (``R₁∘R₂ ⊑ S, S ⊑ T``
        would derive ``E--S-->D`` but never ``E--T-->D``). Routing both
        rules through this helper closes that gap and keeps the role-
        hierarchy treatment in one place.
        """
        self._add_link(source, role, target, rule_name, body)
        for s in self.role_closure.get(role, {role}):
            if s != role:
                self._add_link(source, s, target, f"{rule_name}-role-hier", body)

    def _add_init(self, concept, rule_name, body):
        """Record a new init(C) and the rule instance that derived it."""
        atom = InitAtom(concept)
        self.rules[atom].append((rule_name, frozenset(body)))
        if atom not in self.inits:
            self.inits.add(atom)
            self._queue.append(("init", atom))

    # --- Main saturation loop ---

    def saturate(self, initial_concepts: set | None = None):
        """
        Run the forward completion until no new atoms can be derived.

        initial_concepts: the set of concepts to initialize (mark as reachable).
        If None, all named concepts appearing in the ontology are initialized.
        """
        if initial_concepts is None:
            # Collect all concept expressions that appear in the ontology
            initial_concepts = set()
            for gci in self.ontology.gcis:
                self._collect_named(gci.lhs, initial_concepts)
                self._collect_named(gci.rhs, initial_concepts)

        # Seed the worklist: initialize all starting concepts
        for c in initial_concepts:
            self._add_init(c, "input", [])

        # Process worklist until empty (fixed point reached)
        while self._queue:
            kind, atom = self._queue.pop(0)
            if kind == "init":
                self._process_init(atom)
            elif kind == "sub":
                self._process_subsumption(atom)
            elif kind == "link":
                self._process_link(atom)

    # --- Rule application for each atom type ---

    def _process_init(self, init_atom: InitAtom):
        """Apply rules triggered by a new init(C) atom."""
        c = init_atom.concept

        # R0: init(C) => C ⊑ C   (every concept subsumes itself)
        self._add_subsumption(c, c, "R0", [init_atom])

        # R⊤: init(C) => C ⊑ ⊤   (everything is subsumed by Top)
        self._add_subsumption(c, TOP, "Rtop", [init_atom])

    def _process_subsumption(self, sub_atom: SubsumptionAtom):
        """
        Apply rules triggered by a new subsumption C ⊑ D.

        This is the most complex part — a single new subsumption can trigger
        many rules depending on what D is and what other atoms exist.
        """
        c = sub_atom.sub
        d = sub_atom.sup

        # --- R⊑: If D ⊑ E is an axiom in the ontology, derive C ⊑ E ---
        # This is the "subsumption chaining" rule.  The ontology axiom D ⊑ E
        # is represented by an input variable α, which appears in the body.
        for gci in self.gcis_by_lhs.get(d, []):
            alpha = InputAxiomVar(gci)
            self._add_subsumption(c, gci.rhs, "Rsqsubseteq", [sub_atom, alpha])

        # --- R⁻_⊓: If D = D1 ⊓ D2, derive C ⊑ D1 and C ⊑ D2 ---
        # "If C is in the conjunction D1 ⊓ D2, then C is in each conjunct."
        if isinstance(d, Conjunction):
            self._add_subsumption(c, d.left, "R-sqcap", [sub_atom])
            self._add_subsumption(c, d.right, "R-sqcap", [sub_atom])

        # --- R⁻_∃: If D = ∃R.E, derive C --R--> E and init(E) ---
        # "If C is in ∃R.E, then C has an R-link to E (and E is reachable)."
        if isinstance(d, ExistentialRestriction):
            self._add_link_with_role_hierarchy(
                c, d.role, d.filler, "R-exists", [sub_atom])
            self._add_init(d.filler, "R-init", [sub_atom])

        # --- R⁺_⊓: If C ⊑ D1 and C ⊑ D2 both hold, derive C ⊑ D1 ⊓ D2 ---
        # Only fires when D1 ⊓ D2 actually appears in the ontology.
        for conj in self._conjunction_targets:
            d1, d2 = conj.left, conj.right
            if d == d1:
                other = SubsumptionAtom(c, d2)
                if other in self.subsumptions:
                    self._add_subsumption(c, conj, "R+sqcap",
                                          [sub_atom, other])
            if d == d2:
                other = SubsumptionAtom(c, d1)
                if other in self.subsumptions:
                    self._add_subsumption(c, conj, "R+sqcap",
                                          [other, sub_atom])

        # --- R⁺_∃: For every existing link E --R--> C, derive E ⊑ ∃S.D ---
        # "If E links to C and C ⊑ D, then E is in ∃S.D (for S ⊒ R)."
        # Side condition (essential for termination on cyclic role
        # chains): only fire when ∃S.D occurs as a subexpression of the
        # input ontology.
        for link in list(self.links):
            if link.target == c:
                for s in self.role_closure.get(link.role, {link.role}):
                    exist = ExistentialRestriction(s, d)
                    if exist not in self._signature_existentials:
                        continue
                    self._add_subsumption(link.source, exist, "R+exists",
                                          [link, sub_atom])

        # --- R⊥: If D = ⊥, propagate inconsistency up through links ---
        # "If C is inconsistent and E links to C, then E is inconsistent too."
        if d == BOT:
            for link in list(self.links):
                if link.target == c:
                    self._add_subsumption(link.source, BOT, "Rbot",
                                          [link, sub_atom])

    def _process_link(self, link_atom: LinkAtom):
        """
        Apply rules triggered by a new link E --R--> C.
        """
        e, r, c = link_atom.source, link_atom.role, link_atom.target

        # --- R↝: E --R--> C  =>  init(C) ---
        # "If C is reachable via a link, initialize it."
        self._add_init(c, "Rinit", [link_atom])

        # --- R⁺_∃: Combine with all existing subsumptions of C ---
        # Side condition: only fire when ∃S.D occurs as a subexpression
        # of the input ontology (essential for termination on cycles).
        for sub in list(self.subsumptions):
            if sub.sub == c:
                for s in self.role_closure.get(r, {r}):
                    exist = ExistentialRestriction(s, sub.sup)
                    if exist not in self._signature_existentials:
                        continue
                    self._add_subsumption(e, exist, "R+exists",
                                          [link_atom, sub])

        # --- R⊥: If C ⊑ ⊥ is already known, derive E ⊑ ⊥ ---
        bot_atom = SubsumptionAtom(c, BOT)
        if bot_atom in self.subsumptions:
            self._add_subsumption(e, BOT, "Rbot", [link_atom, bot_atom])

        # --- R∘: Role composition: E --R1--> C, C --R2--> D => E --S--> D ---
        # Link insertion goes through _add_link_with_role_hierarchy so that
        # any super-role of S is also materialised — without this, an
        # ontology of the form ``R₁ ∘ R₂ ⊑ S, S ⊑ T`` would derive the S
        # link but silently miss the T link, causing incomplete entailments
        # downstream.
        for rc in self.ontology.role_chains:
            if r == rc.role1:
                # This link is the first leg; look for C --R2--> D
                for link2 in list(self.links):
                    if link2.source == c and link2.role == rc.role2:
                        alpha = InputAxiomVar(rc)
                        self._add_link_with_role_hierarchy(
                            e, rc.super_role, link2.target,
                            "Rcirc", [link_atom, link2, alpha])
            if r == rc.role2:
                # This link is the second leg; look for X --R1--> E
                for link1 in list(self.links):
                    if link1.target == e and link1.role == rc.role1:
                        alpha = InputAxiomVar(rc)
                        self._add_link_with_role_hierarchy(
                            link1.source, rc.super_role, c,
                            "Rcirc", [link1, link_atom, alpha])

    # --- Helpers ---

    def _find_all_conjunctions(self) -> set:
        """Find all Conjunction expressions in the ontology (needed for R⁺_⊓)."""
        conjs = set()
        for gci in self.ontology.gcis:
            self._collect_conjunctions(gci.rhs, conjs)
            self._collect_conjunctions(gci.lhs, conjs)
        return conjs

    def _collect_conjunctions(self, expr, out: set):
        if isinstance(expr, Conjunction):
            out.add(expr)
            self._collect_conjunctions(expr.left, out)
            self._collect_conjunctions(expr.right, out)
        elif isinstance(expr, ExistentialRestriction):
            self._collect_conjunctions(expr.filler, out)

    def _collect_named(self, expr, out: set):
        """Collect all concept expressions to be initialized."""
        if isinstance(expr, (AtomicConcept, Conjunction, ExistentialRestriction)):
            out.add(expr)
        if isinstance(expr, Conjunction):
            self._collect_named(expr.left, out)
            self._collect_named(expr.right, out)
        elif isinstance(expr, ExistentialRestriction):
            self._collect_named(expr.filler, out)


###############################################################################
#                                                                             #
#   STAGE 3: CLARK COMPLETION                                                 #
#                                                                             #
#   The Clark completion converts the grounded rules into biconditionals.     #
#   For each derived atom h, if the grounded rules that can derive it are:    #
#     h <- body_1                                                             #
#     h <- body_2                                                             #
#     ...                                                                     #
#     h <- body_k                                                             #
#   then the Clark completion is:                                             #
#     h  <->  body_1 OR body_2 OR ... OR body_k                              #
#                                                                             #
#   This says: h holds if and only if at least one justification holds.       #
#                                                                             #
#   For monotone Datalog programs (like EL completion, which only adds        #
#   facts, never retracts), the Clark completion's unique model coincides     #
#   with the least fixed-point semantics.  This is the theoretical            #
#   foundation for correctness.                                               #
#                                                                             #
###############################################################################

@dataclass
class ClarkFormula:
    """
    A single Clark completion biconditional:
        head  <->  body_1 OR body_2 OR ... OR body_k
    where each body_i is a conjunction (frozenset) of atoms.
    """
    head: object
    bodies: list[frozenset]

    def __repr__(self):
        if not self.bodies:
            return f"{self.head} <-> FALSE"
        disj = " OR ".join(
            "(" + " AND ".join(str(b) for b in body) + ")" if body
            else "TRUE"
            for body in self.bodies
        )
        return f"{self.head} <-> {disj}"


def build_clark_completion(saturation: ELKSaturation) -> list[ClarkFormula]:
    """
    Build the Clark completion from the grounded rules produced by saturation.

    For each atom that was derived (or has rules that could derive it),
    create a ClarkFormula capturing all alternative justifications.
    """
    formulas = []
    for head, rule_instances in saturation.rules.items():
        bodies = []
        for rule_name, body in rule_instances:
            # body is a frozenset of atoms in the rule body
            # empty body means the atom is unconditionally derived (e.g., init facts)
            bodies.append(body)
        formulas.append(ClarkFormula(head=head, bodies=bodies))
    return formulas


###############################################################################
#                                                                             #
#   STAGE 4: SCC DETECTION                                                    #
#                                                                             #
#   The dependency graph among derived atoms may contain cycles.  For         #
#   example, if the ontology contains A ⊑ B and B ⊑ A (directly or           #
#   through existential/conjunction chains), the corresponding atoms          #
#   form a cycle in the dependency graph.                                     #
#                                                                             #
#   Plain biconditionals have circular definitions in this case.  We use      #
#   Tarjan's algorithm to find Strongly Connected Components (SCCs).          #
#   Only non-trivial SCCs (size > 1, or self-loops) need time-stamped         #
#   unrolling; acyclic atoms can use the plain biconditional directly.        #
#                                                                             #
###############################################################################

def build_dependency_graph(formulas: list[ClarkFormula]) -> dict[object, set[object]]:
    """
    Build a dependency graph: head -> set of derived atoms it depends on.

    Only derived atoms (those that have their own Clark formula) appear as
    nodes.  Input variables (InputAxiomVar) are excluded since they are free.
    """
    heads = {f.head for f in formulas}
    graph = defaultdict(set)
    for f in formulas:
        for body in f.bodies:
            for atom in body:
                if atom in heads:
                    graph[f.head].add(atom)
    return graph


def tarjan_scc(graph: dict[object, set[object]]) -> list[list[object]]:
    """
    Tarjan's algorithm for finding Strongly Connected Components.

    Returns SCCs in reverse topological order (leaves first).
    A non-trivial SCC has size > 1 or contains a self-loop.
    """
    index_counter = [0]
    stack = []
    on_stack = set()
    index_map = {}
    lowlink = {}
    result = []

    # Collect all nodes (including those only appearing as dependencies)
    nodes = set(graph.keys())
    for v in graph.values():
        nodes.update(v)

    def strongconnect(v):
        index_map[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)

        for w in graph.get(v, set()):
            if w not in index_map:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index_map[w])

        # If v is a root node, pop the SCC
        if lowlink[v] == index_map[v]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                scc.append(w)
                if w == v:
                    break
            result.append(scc)

    for v in nodes:
        if v not in index_map:
            strongconnect(v)

    return result


###############################################################################
#                                                                             #
#   STAGE 5: PROPOSITIONAL COMPILATION WITH TIME-STAMPED UNROLLING           #
#                                                                             #
#   We convert the Clark completion formulas into pure propositional logic.   #
#                                                                             #
#   For ACYCLIC atoms, this is straightforward — the biconditional is used   #
#   directly:                                                                 #
#     x_h  <->  (b1_1 AND b1_2 AND ...) OR (b2_1 AND ...) OR ...            #
#                                                                             #
#   For CYCLIC SCCs, we use time-stamped unrolling to break the circularity: #
#                                                                             #
#     x_h^(0)    <->  FALSE          (base case: nothing derived yet)        #
#     x_h^(t+1)  <->  x_h^(t)  OR   (unroll one step of the fixed point)   #
#                      ⋁_j( ⋀_{b in body_j} x_b^(t) )                       #
#     x_h         <->  x_h^(T)       (final value after T iterations)        #
#                                                                             #
#   The local bound T = |SCC| suffices because each iteration of the         #
#   monotone operator must derive at least one new atom in the SCC, or       #
#   the fixed point is already reached.                                      #
#                                                                             #
#   Key optimization: only atoms within the SAME non-trivial SCC get         #
#   time-stamped copies.  Atoms from other SCCs (already computed) use       #
#   their plain (non-timestamped) variable.  This gives total cost           #
#   Σ|S|² instead of |V|².                                                   #
#                                                                             #
###############################################################################

# --- Simple propositional formula AST ---

@dataclass(frozen=True)
class Var:
    """A propositional variable."""
    name: str
    def __repr__(self): return self.name

@dataclass(frozen=True)
class And:
    """Conjunction of sub-formulas."""
    children: tuple
    def __repr__(self): return "(" + " AND ".join(str(c) for c in self.children) + ")"

@dataclass(frozen=True)
class Or:
    """Disjunction of sub-formulas."""
    children: tuple
    def __repr__(self): return "(" + " OR ".join(str(c) for c in self.children) + ")"

@dataclass(frozen=True)
class Iff:
    """Biconditional (if and only if)."""
    left: object
    right: object
    def __repr__(self): return f"({self.left} <-> {self.right})"

@dataclass(frozen=True)
class Neg:
    """Negation."""
    child: object
    def __repr__(self): return f"NOT({self.child})"

@dataclass(frozen=True)
class TrueConst:
    def __repr__(self): return "TRUE"

@dataclass(frozen=True)
class FalseConst:
    def __repr__(self): return "FALSE"

TRUE = TrueConst()
FALSE = FalseConst()


class PropositionalCompiler:
    """
    Compiles Clark completion formulas into propositional logic,
    applying SCC-local time-stamped unrolling for cyclic components.
    """

    def __init__(self, formulas: list[ClarkFormula]):
        self.formulas = {f.head: f for f in formulas}

        # Build dependency graph and find SCCs
        self.dep_graph = build_dependency_graph(formulas)
        self.sccs = tarjan_scc(self.dep_graph)

        # Map each atom to its SCC index
        self.scc_of = {}
        for i, scc in enumerate(self.sccs):
            for node in scc:
                self.scc_of[node] = i

        # Identify non-trivial (cyclic) SCCs
        self.nontrivial_sccs = set()
        for i, scc in enumerate(self.sccs):
            if len(scc) > 1:
                self.nontrivial_sccs.add(i)
            elif len(scc) == 1 and scc[0] in self.dep_graph.get(scc[0], set()):
                self.nontrivial_sccs.add(i)  # self-loop

        # Variable naming
        self._var_counter = 0
        self._var_names: dict[object, str] = {}
        self._input_vars: set[str] = set()
        self._derived_vars: set[str] = set()

    def var_name(self, atom, timestep: int | None = None) -> str:
        """
        Assign a unique propositional variable name to an atom.

        Input axiom variables get names like a1, a2, ... (prefix 'a').
        Derived variables get names like v1, v2, ... (prefix 'v').
        Time-stamped versions of derived variables are separate variables.
        """
        if isinstance(atom, InputAxiomVar):
            key = atom
            if key not in self._var_names:
                self._var_counter += 1
                name = f"a{self._var_counter}"
                self._var_names[key] = name
                self._input_vars.add(name)
            return self._var_names[key]
        else:
            key = (atom, timestep) if timestep is not None else atom
            if key not in self._var_names:
                self._var_counter += 1
                name = f"v{self._var_counter}"
                self._var_names[key] = name
                self._derived_vars.add(name)
            return self._var_names[key]

    def compile(self) -> list[object]:
        """
        Compile all Clark formulas into propositional formulas.

        Returns a list of Iff (biconditional) formulas.  The conjunction
        of all these formulas is the complete propositional theory.
        """
        all_formulas = []

        for head, formula in self.formulas.items():
            scc_idx = self.scc_of.get(head)

            if scc_idx is not None and scc_idx in self.nontrivial_sccs:
                # --- CYCLIC CASE: time-stamped unrolling ---
                scc = self.sccs[scc_idx]
                T = len(scc)       # local unrolling bound
                scc_set = set(scc)

                # Base case: x_h^(0) <-> FALSE  (nothing derived at step 0)
                v0 = Var(self.var_name(head, 0))
                all_formulas.append(Iff(v0, FALSE))

                # Unrolling steps: x_h^(t+1) <-> x_h^(t) OR ⋁_j(⋀ body_j^(t))
                for t in range(T):
                    vt = Var(self.var_name(head, t))
                    vt1 = Var(self.var_name(head, t + 1))

                    # The disjunct x_h^(t) ensures monotonicity
                    disjuncts = [vt]
                    for body in formula.bodies:
                        if not body:
                            disjuncts.append(TRUE)
                        else:
                            conjuncts = []
                            for b in body:
                                if b in scc_set:
                                    # Same SCC: use time-stamped version
                                    conjuncts.append(
                                        Var(self.var_name(b, t)))
                                else:
                                    # Different SCC or input: use plain var
                                    conjuncts.append(
                                        Var(self.var_name(b)))
                            if len(conjuncts) == 1:
                                disjuncts.append(conjuncts[0])
                            else:
                                disjuncts.append(And(tuple(conjuncts)))

                    rhs = disjuncts[0] if len(disjuncts) == 1 \
                        else Or(tuple(disjuncts))
                    all_formulas.append(Iff(vt1, rhs))

                # Final: x_h = x_h^(T)  (the fixed point value)
                v_final = Var(self.var_name(head))
                vT = Var(self.var_name(head, T))
                all_formulas.append(Iff(v_final, vT))

            else:
                # --- ACYCLIC CASE: plain biconditional ---
                v = Var(self.var_name(head))
                disjuncts = []
                for body in formula.bodies:
                    if not body:
                        disjuncts.append(TRUE)
                    else:
                        conjuncts = [Var(self.var_name(b)) for b in body]
                        if len(conjuncts) == 1:
                            disjuncts.append(conjuncts[0])
                        else:
                            disjuncts.append(And(tuple(conjuncts)))

                if not disjuncts:
                    rhs = FALSE
                elif len(disjuncts) == 1:
                    rhs = disjuncts[0]
                else:
                    rhs = Or(tuple(disjuncts))
                all_formulas.append(Iff(v, rhs))

        return all_formulas

    def get_query_var(self, query_atom) -> str:
        """Get the propositional variable name for a query atom."""
        return self.var_name(query_atom)

    def get_input_vars(self) -> set[str]:
        return self._input_vars

    def get_derived_vars(self) -> set[str]:
        return self._derived_vars

    def get_var_mapping(self) -> dict:
        return dict(self._var_names)


###############################################################################
#                                                                             #
#   STAGE 6: CNF CONVERSION (Tseitin Transformation)                         #
#                                                                             #
#   SDD compilers and SAT solvers typically expect input in CNF              #
#   (Conjunctive Normal Form).  The Tseitin transformation converts          #
#   arbitrary propositional formulas to equisatisfiable CNF by introducing   #
#   auxiliary variables for sub-formulas.                                     #
#                                                                             #
#   For each sub-formula φ, we introduce a fresh variable t representing     #
#   it, and add clauses that enforce t <-> φ.  The resulting CNF is          #
#   linear in the size of the original formula.                              #
#                                                                             #
###############################################################################

class CNFConverter:
    """
    Tseitin transformation: convert nested propositional formulas to CNF.

    Each named variable (from the compiler) gets a fixed integer ID.
    Each sub-formula gets a fresh auxiliary variable.  The encoding
    preserves satisfiability (not equivalence — the auxiliary variables
    are existentially quantified).
    """

    def __init__(self):
        self._var_to_int: dict[str, int] = {}
        self._next_int = 1
        self.clauses: list[list[int]] = []

    def var_int(self, name: str) -> int:
        """Get or assign an integer ID for a named variable."""
        if name not in self._var_to_int:
            self._var_to_int[name] = self._next_int
            self._next_int += 1
        return self._var_to_int[name]

    def fresh(self) -> int:
        """Allocate a fresh auxiliary variable."""
        idx = self._next_int
        self._next_int += 1
        return idx

    def encode(self, formula) -> int:
        """
        Tseitin-encode a formula.  Returns the integer literal representing it.

        Adds clauses to self.clauses that enforce the literal's value to
        match the formula's truth value.
        """
        if isinstance(formula, Var):
            return self.var_int(formula.name)

        elif isinstance(formula, TrueConst):
            t = self.fresh()
            self.clauses.append([t])  # t must be true
            return t

        elif isinstance(formula, FalseConst):
            t = self.fresh()
            self.clauses.append([-t])  # t must be false
            return t

        elif isinstance(formula, Neg):
            return -self.encode(formula.child)

        elif isinstance(formula, And):
            # t <-> (c1 AND c2 AND ...)
            child_lits = [self.encode(c) for c in formula.children]
            t = self.fresh()
            # t -> ci  for each i:    clause (-t, ci)
            for cl in child_lits:
                self.clauses.append([-t, cl])
            # c1 AND c2 AND ... -> t:  clause (-c1, -c2, ..., t)
            self.clauses.append([-cl for cl in child_lits] + [t])
            return t

        elif isinstance(formula, Or):
            # t <-> (c1 OR c2 OR ...)
            child_lits = [self.encode(c) for c in formula.children]
            t = self.fresh()
            # t -> (c1 OR c2 OR ...):  clause (-t, c1, c2, ...)
            self.clauses.append([-t] + child_lits)
            # ci -> t  for each i:     clause (-ci, t)
            for cl in child_lits:
                self.clauses.append([-cl, t])
            return t

        elif isinstance(formula, Iff):
            # l <-> r:  clauses (-l, r) and (-r, l)
            l = self.encode(formula.left)
            r = self.encode(formula.right)
            self.clauses.append([-l, r])
            self.clauses.append([-r, l])
            return l

        else:
            raise ValueError(f"Unknown formula type: {type(formula)}")

    def to_dimacs(self) -> str:
        """Output the CNF in DIMACS format (standard input for SAT/SDD tools)."""
        lines = [f"p cnf {self._next_int - 1} {len(self.clauses)}"]
        for clause in self.clauses:
            lines.append(" ".join(str(l) for l in clause) + " 0")
        return "\n".join(lines)

    def get_var_mapping(self) -> dict[str, int]:
        return dict(self._var_to_int)


###############################################################################
#                                                                             #
#   STAGE 7a: ABOX GROUNDING — TBOX SATURATION → PROPOSITIONAL CONSTRAINTS   #
#                                                                             #
#   ELK saturation produces TBox-level entailments (concept subsumptions and  #
#   role links between concept expressions). For neuro-symbolic learning we   #
#   need ABox-level propositional clauses over ground atoms ``C(a)`` and     #
#   ``R(a, b)``. This stage extracts the entailed atomic constraints from     #
#   the saturation closure and translates them into a propositional theory    #
#   over a finite domain of named individuals.                                #
#                                                                             #
#   The translation is sound only for the constraint shapes the extractors    #
#   recognise. Each extractor is documented with its supported shape and the  #
#   downstream clause it produces. Constraints whose shape is not handled are #
#   reported, not silently dropped.                                           #
#                                                                             #
#   Three extractors operate on the saturation:                               #
#                                                                             #
#     extract_atomic_subsumptions    A ⊑ B               (both atomic)        #
#     extract_disjointness           A ⊓ B ⊓ … ⊑ ⊥      (n-ary atomic)       #
#     extract_atomic_unsat           A ⊑ ⊥               (single atomic)      #
#     extract_role_links             E --R--> C          (both atomic)        #
#                                                                             #
#   Together they cover the constraint vocabulary needed by the four          #
#   neuro-symbolic benchmarks; complex disjointness involving existentials   #
#   is reported as unhandled (a future-work hook for full ABox grounding).   #
#                                                                             #
###############################################################################


def extract_atomic_subsumptions(saturation: 'ELKSaturation') -> list[tuple[str, str]]:
    """Atomic-atomic subsumptions ``A ⊑ B`` from the saturation closure.

    Shape supported
    ---------------
    Both ``sub`` and ``sup`` are :class:`AtomicConcept`, and the subsumption
    is non-reflexive (``A.name != B.name``).

    Downstream clause (per individual ``a``)
    ---------------------------------------
    ``A(a) → B(a)``    encoded as    ``¬A(a) ∨ B(a)``.

    Soundness: ELK is sound, so every derived ``A ⊑ B`` is a TBox
    entailment. Grounding with the obvious quantifier interpretation
    preserves it for every named individual.
    """
    results = []
    for atom in saturation.subsumptions:
        if (isinstance(atom.sub, AtomicConcept) and
                isinstance(atom.sup, AtomicConcept) and
                atom.sub.name != atom.sup.name):
            results.append((atom.sub.name, atom.sup.name))
    return results


def extract_disjointness(saturation: 'ELKSaturation') -> tuple[
        list[tuple[str, ...]], list[object]]:
    """Atomic n-ary disjointness ``A₁ ⊓ A₂ ⊓ … ⊓ Aₙ ⊑ ⊥`` from saturation.

    Conjunctions are stored as binary trees (``Conjunction(left, right)``);
    this extractor *flattens* the tree so that ``A ⊓ (B ⊓ C) ⊑ ⊥`` and
    ``(A ⊓ B) ⊓ C ⊑ ⊥`` are both recognised as ternary disjointness.

    Returns
    -------
    handled : list of tuples of atomic concept names
        Each tuple ``(N₁, N₂, …, Nₖ)`` represents the entailed n-ary
        disjointness ``N₁ ⊓ … ⊓ Nₖ ⊑ ⊥``. Length ≥ 2.
    unhandled : list of subsumption atoms
        Bottom-headed subsumptions whose sub is a Conjunction containing
        non-atomic conjuncts (e.g. ``A ⊓ ∃R.B ⊑ ⊥``). These cannot be
        translated to a single propositional clause without grounding the
        existential and are returned for the caller to handle (or warn).

    Downstream clause (per individual ``a``)
    ---------------------------------------
    For ``(A₁, …, Aₙ)``: ``¬A₁(a) ∨ ¬A₂(a) ∨ … ∨ ¬Aₙ(a)`` — at least one
    must be false; equivalently, the conjuncts cannot all be true at once.

    For binary disjointness this matches the pairwise OWL semantics. For
    ``n ≥ 3``, the single n-ary clause is *strictly weaker* than pairwise
    disjointness — that is intended, because the OWL axiom
    ``DisjointClasses(A₁ … Aₙ)`` is normally already broken into pairwise
    binary axioms by the OWL API. A genuine ternary ``A ⊓ B ⊓ C ⊑ ⊥``
    only forbids all-three-at-once.
    """
    handled: list[tuple[str, ...]] = []
    unhandled: list[object] = []

    def flatten(expr) -> list[object] | None:
        """Flatten a (possibly nested) conjunction into its leaf concepts.

        Returns the list of leaves if the conjunction is well-formed,
        or None if any leaf is non-atomic (signal for the caller).
        """
        if isinstance(expr, AtomicConcept):
            return [expr]
        if isinstance(expr, Conjunction):
            left = flatten(expr.left)
            right = flatten(expr.right)
            if left is None or right is None:
                return None
            return left + right
        return None  # non-atomic leaf

    for atom in saturation.subsumptions:
        if not isinstance(atom.sup, Bottom):
            continue
        if not isinstance(atom.sub, Conjunction):
            continue
        leaves = flatten(atom.sub)
        if leaves is None:
            unhandled.append(atom)
            continue
        # Deduplicate while preserving order; sort for canonical form
        names = tuple(sorted({leaf.name for leaf in leaves}))
        if len(names) >= 2:
            handled.append(names)

    # Deduplicate at the tuple level (same flat set may arise from different
    # parenthesisations — they entail the same constraint).
    seen = set()
    deduped = []
    for t in handled:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped, unhandled


def extract_atomic_unsat(saturation: 'ELKSaturation') -> list[str]:
    """Atomic concept unsatisfiability ``A ⊑ ⊥`` from saturation.

    ELK's R⊥ rule propagates inconsistency: ``A ⊑ ⊥`` is derived whenever
    A subsumes (directly or transitively) any concept that subsumes ⊥. If
    this is *not* extracted, the SDD will admit models where ``A(a)`` is
    true even though A cannot have any instance — a silent soundness bug.

    Downstream clause (per individual ``a``)
    ---------------------------------------
    Unit clause ``¬A(a)``.
    """
    return sorted({
        atom.sub.name
        for atom in saturation.subsumptions
        if isinstance(atom.sub, AtomicConcept) and isinstance(atom.sup, Bottom)
    })


def extract_role_links(
        saturation: 'ELKSaturation',
        role: str,
        valid_concepts: set[str] | None = None,
) -> dict[str, set[str]]:
    """All atomic-atomic role links ``E --R--> C`` for the given role.

    Multi-target by design: the previous functional-only API silently
    truncated the successor relation to the first target seen, which is
    incorrect for any non-functional role and silently weakens the
    derived constraints for functional ones (no error if multiple
    targets unexpectedly appear).

    Parameters
    ----------
    saturation : ELKSaturation
        The completed saturation.
    role : str
        The role of interest. Only links whose ``role == role`` are
        returned. Role-hierarchy super-roles are already materialised on
        the link side by the saturator (see ``_add_link_with_role_hierarchy``);
        this extractor does not need to do that propagation.
    valid_concepts : set of str, optional
        If given, restrict to links where BOTH source and target names
        are in this set. Use this when the ontology contains property
        subsumptions that would let R⁺∃ derive spurious links to property
        concepts (e.g. ``Two →succ→ Odd`` from ``Two ⊑ ∃succ.Three`` plus
        ``Three ⊑ Odd``). When the signature side condition on R⁺∃ is
        active these spurious links no longer arise, but the filter
        remains a useful safety net.

    Returns
    -------
    dict mapping ``source_name → set of target_names``.

    Downstream clauses (per ordered pair of individuals ``(a, b)``)
    --------------------------------------------------------------
    For each ``(src → {tgt₁, tgt₂, …})``:

        NF3 (forward): ``src(a) ∧ R(a, b) → ⋁ⱼ tgtⱼ(b)``
            clause: ``¬src(a) ∨ ¬R(a, b) ∨ tgt₁(b) ∨ tgt₂(b) ∨ …``

        NF4 (reverse, only when |targets| == 1):
            ``R(a, b) ∧ tgt(b) → src(a)``
            clause: ``¬R(a, b) ∨ ¬tgt(b) ∨ src(a)``

    NF4 requires the role to be functional on src — when multiple targets
    are entailed, observing the role plus *one* target value does not pin
    down src. Callers must check ``len(targets) == 1`` before emitting NF4.
    """
    result: dict[str, set[str]] = {}
    for link in saturation.links:
        if link.role != role:
            continue
        if not (isinstance(link.source, AtomicConcept) and
                isinstance(link.target, AtomicConcept)):
            continue
        src = link.source.name
        tgt = link.target.name
        if valid_concepts is not None:
            if src not in valid_concepts or tgt not in valid_concepts:
                continue
        result.setdefault(src, set()).add(tgt)
    return result


###############################################################################
#                                                                             #
#   STAGE 7: WEIGHTED MODEL COUNTING                                         #
#                                                                             #
#   Given the compiled circuit and axiom probabilities, compute the           #
#   probability that the query is entailed.                                   #
#                                                                             #
#   Each input variable α_i (representing an ontology axiom) is assigned     #
#   a weight: w(α_i=TRUE) = p_i, w(α_i=FALSE) = 1 - p_i.                   #
#   All other variables get weight 1 for both polarities.                    #
#                                                                             #
#   The WMC is: Σ_{models M of the CNF where query=TRUE} Π_i w(α_i, M)     #
#                                                                             #
#   Two backends:                                                             #
#   - PySDD (if installed): compile to SDD, then use SDD's built-in WMC.    #
#   - Naive enumeration: iterate over all 2^n assignments (only for small    #
#     instances with ≤ 20 variables).                                        #
#                                                                             #
###############################################################################

def naive_wmc(cnf: CNFConverter, weights: dict[str, tuple[float, float]],
              query_var: str | None = None) -> float:
    """
    Naive WMC by brute-force enumeration over all 2^n assignments.

    weights: maps variable name -> (weight_if_true, weight_if_false).
    query_var: if set, only count models where this variable is TRUE.

    Only feasible for small instances (n <= ~25).
    """
    var_map = cnf.get_var_mapping()
    n = cnf._next_int - 1
    total = 0.0

    named_vars = sorted(var_map.items(), key=lambda x: x[1])

    for assignment_bits in range(2**n):
        # Build truth assignment from bit pattern
        vals = {}
        for i in range(1, n + 1):
            vals[i] = bool(assignment_bits & (1 << (i - 1)))

        # Skip if query must be TRUE but isn't
        if query_var and query_var in var_map:
            if not vals[var_map[query_var]]:
                continue

        # Check if all clauses are satisfied
        sat = True
        for clause in cnf.clauses:
            clause_sat = False
            for lit in clause:
                v = abs(lit)
                if (lit > 0 and vals[v]) or (lit < 0 and not vals[v]):
                    clause_sat = True
                    break
            if not clause_sat:
                sat = False
                break

        if sat:
            # Compute weight of this model
            w = 1.0
            for name, idx in named_vars:
                if name in weights:
                    wt, wf = weights[name]
                    w *= wt if vals[idx] else wf
            total += w

    return total


def compile_to_sdd(cnf: CNFConverter, query_var: str | None = None):
    """
    Compile CNF to SDD using the PySDD library.

    Returns (sdd_manager, sdd_node) or None if PySDD is not installed.
    """
    try:
        from pysdd.sdd import SddManager, Vtree
    except ImportError:
        print("  PySDD not installed. Install with: pip install PySDD")
        print("  Falling back to naive WMC.")
        return None

    n = cnf._next_int - 1
    vtree = Vtree(var_count=n, vtree_type="balanced")
    manager = SddManager.from_vtree(vtree)

    # Conjoin all clauses into a single SDD
    alpha = manager.true()
    for clause in cnf.clauses:
        clause_sdd = manager.false()
        for lit in clause:
            v = abs(lit)
            if lit > 0:
                clause_sdd = clause_sdd | manager.literal(v)
            else:
                clause_sdd = clause_sdd | ~manager.literal(v)
        alpha = alpha & clause_sdd

    # Condition on query variable if specified
    if query_var:
        var_map = cnf.get_var_mapping()
        if query_var in var_map:
            alpha = alpha & manager.literal(var_map[query_var])

    return manager, alpha


def sdd_wmc(manager, sdd_node, cnf: CNFConverter,
            weights: dict[str, tuple[float, float]]) -> float:
    """Perform WMC on a compiled SDD with given axiom weights."""
    from pysdd.sdd import WmcManager
    wmc = WmcManager(sdd_node, log_mode=False)
    var_map = cnf.get_var_mapping()
    for name, idx in var_map.items():
        if name in weights:
            wt, wf = weights[name]
            wmc.set_literal_weight(manager.literal(idx), wt)
            wmc.set_literal_weight(~manager.literal(idx), wf)
    return wmc.propagate()


###############################################################################
#                                                                             #
#   FULL PIPELINE: el_to_wmc()                                               #
#                                                                             #
#   Orchestrates all 7 stages and produces a result dict with all             #
#   intermediate representations.                                             #
#                                                                             #
###############################################################################

def el_to_wmc(ontology: ELOntology, query_sub, query_sup,
              axiom_weights: dict[object, float] | None = None,
              use_sdd: bool = True) -> dict:
    """
    Complete pipeline: EL ontology -> WMC result.

    Parameters
    ----------
    ontology : ELOntology
        The input EL+ ontology.
    query_sub, query_sup : concept expressions
        The query: is query_sub ⊑ query_sup entailed?
    axiom_weights : dict, optional
        Maps GCI objects to their probability (0-1).  If None, all axioms
        are assumed certain (standard reasoning).
    use_sdd : bool
        Whether to attempt SDD compilation (requires PySDD).

    Returns
    -------
    dict with keys:
        'saturation'    - the ELKSaturation object
        'clark_formulas' - list of ClarkFormula
        'sccs'          - list of SCCs
        'prop_formulas' - list of propositional Iff formulas
        'compiler'      - the PropositionalCompiler
        'cnf'           - the CNFConverter (with DIMACS output)
        'query_atom'    - the query as a SubsumptionAtom
        'query_var'     - the propositional variable name for the query
        'entailed'      - bool, whether the query is in the saturation closure
        'wmc'           - float, the weighted model count (if computed)
        'dimacs'        - str, the DIMACS CNF representation
    """
    # --- Stage 1 & 2: Saturation ---
    print("=== Stage 1-2: ELK Saturation ===")
    sat = ELKSaturation(ontology)
    sat.saturate()
    print(f"  Derived {len(sat.subsumptions)} subsumptions, "
          f"{len(sat.links)} links, {len(sat.inits)} inits")
    print(f"  Total grounded rule instances: "
          f"{sum(len(v) for v in sat.rules.values())}")

    # --- Stage 3: Clark completion ---
    print("\n=== Stage 3: Clark Completion ===")
    formulas = build_clark_completion(sat)
    print(f"  {len(formulas)} biconditional formulas")

    # --- Stage 4: SCC analysis ---
    print("\n=== Stage 4: SCC Analysis ===")
    dep_graph = build_dependency_graph(formulas)
    sccs = tarjan_scc(dep_graph)
    nontrivial = [s for s in sccs if len(s) > 1 or
                  (len(s) == 1 and s[0] in dep_graph.get(s[0], set()))]
    print(f"  {len(sccs)} SCCs total, {len(nontrivial)} non-trivial (cyclic)")
    for s in nontrivial:
        print(f"    SCC of size {len(s)}: {s[:3]}{'...' if len(s) > 3 else ''}")

    # --- Stage 5: Propositional compilation ---
    print("\n=== Stage 5: Propositional Compilation ===")
    compiler = PropositionalCompiler(formulas)
    prop_formulas = compiler.compile()
    print(f"  {len(prop_formulas)} propositional formulas")
    print(f"  Input (free) variables: {len(compiler.get_input_vars())}")
    print(f"  Derived variables: {len(compiler.get_derived_vars())}")

    query_atom = SubsumptionAtom(query_sub, query_sup)
    query_var_name = compiler.get_query_var(query_atom)
    print(f"\n  Query: {query_atom} -> {query_var_name}")
    entailed = query_atom in sat.subsumptions
    print(f"  {'ENTAILED' if entailed else 'NOT entailed'} "
          f"(in saturation closure)")

    # --- Stage 6: CNF conversion ---
    print("\n=== Stage 6: CNF Conversion (Tseitin) ===")
    cnf = CNFConverter()
    for f in prop_formulas:
        cnf.encode(f)
    print(f"  {cnf._next_int - 1} CNF variables, {len(cnf.clauses)} clauses")

    # --- Stage 7: WMC ---
    print("\n=== Stage 7: Weighted Model Counting ===")
    weights = {}
    if axiom_weights:
        var_mapping = compiler.get_var_mapping()
        for atom, var_name in var_mapping.items():
            if isinstance(atom, InputAxiomVar) and atom.axiom in axiom_weights:
                p = axiom_weights[atom.axiom]
                weights[var_name] = (p, 1.0 - p)

    result = {
        "saturation": sat,
        "clark_formulas": formulas,
        "sccs": sccs,
        "prop_formulas": prop_formulas,
        "compiler": compiler,
        "cnf": cnf,
        "query_atom": query_atom,
        "query_var": query_var_name,
        "entailed": entailed,
        "dimacs": cnf.to_dimacs(),
    }

    if use_sdd:
        sdd_result = compile_to_sdd(cnf, query_var_name)
        if sdd_result:
            manager, sdd_node = sdd_result
            print(f"  SDD size: {sdd_node.size()}")
            if weights:
                wmc_val = sdd_wmc(manager, sdd_node, cnf, weights)
                print(f"  WMC (P(query)): {wmc_val}")
                result["wmc"] = wmc_val
            result["sdd"] = (manager, sdd_node)
        else:
            n = cnf._next_int - 1
            if n <= 25:
                print(f"  Naive enumeration ({n} variables)...")
                wmc_val = naive_wmc(cnf, weights, query_var_name)
                print(f"  WMC (P(query)): {wmc_val}")
                result["wmc"] = wmc_val
            else:
                print(f"  Too many variables ({n}) for naive enumeration.")
                print(f"  Use DIMACS output with an external SDD compiler.")

    return result


###############################################################################
#                                                                             #
#   EXAMPLES                                                                  #
#                                                                             #
###############################################################################

def example_elk_paper():
    """
    Example from the ELK paper (Example 1).

    Ontology:
      ax1: A ⊑ ∃R.(C ⊓ D)
      ax2: B ≡ A ⊓ ∃S.D   (split into two GCIs)
      ax3: ∃S.D ⊑ C
      ax4: R ⊑ S            (role inclusion)

    Queries: A ⊑ ∃S.D?  A ⊑ C?
    Both should be entailed.
    """
    print("=" * 60)
    print("Example from ELK Paper (Example 1)")
    print("=" * 60)

    ont = ELOntology()

    # Define concepts
    A = AtomicConcept("A")
    B = AtomicConcept("B")
    C = AtomicConcept("C")
    D = AtomicConcept("D")
    CD = Conjunction(C, D)          # C ⊓ D
    R_CD = ExistentialRestriction("R", CD)   # ∃R.(C ⊓ D)
    S_D = ExistentialRestriction("S", D)     # ∃S.D
    A_SD = Conjunction(A, S_D)      # A ⊓ ∃S.D

    # Add axioms
    ax1 = ont.add_gci(A, R_CD)           # A ⊑ ∃R.(C ⊓ D)
    ax2a = ont.add_gci(B, A_SD)          # B ⊑ A ⊓ ∃S.D
    ax2b = ont.add_gci(A_SD, B)          # A ⊓ ∃S.D ⊑ B
    ax3 = ont.add_gci(S_D, C)            # ∃S.D ⊑ C
    ont.add_role_inclusion("R", "S")      # R ⊑ S

    print("\nOntology:")
    for gci in ont.gcis:
        print(f"  {gci}")
    for ri in ont.role_inclusions:
        print(f"  {ri}")

    # NOTE: The full forward saturation of this example generates ~11K CNF
    # variables (due to derived complex concepts like ∃S.⊤).  SDD compilation
    # of this size is slow.  In a production system, backward reachability
    # (magic-sets style) from the query atom would dramatically reduce the
    # grounding.  Here we skip SDD compilation and just show the saturation.
    print("\n--- Query 1: A ⊑ ∃S.D ? ---")
    r1 = el_to_wmc(ont, A, S_D, use_sdd=False)

    print("\n--- Query 2: A ⊑ C ? ---")
    r2 = el_to_wmc(ont, A, C, use_sdd=False)

    return r1, r2


def example_probabilistic():
    """
    Probabilistic reasoning example.

    Ontology:
      ax1: A ⊑ B   with probability 0.8
      ax2: B ⊑ C   with probability 0.9

    Query: A ⊑ C ?

    The only way A ⊑ C can be derived is through the chain A ⊑ B ⊑ C,
    which requires both axioms to be active.
    Expected: P(A ⊑ C) = P(ax1) * P(ax2) = 0.8 * 0.9 = 0.72
    """
    print("\n" + "=" * 60)
    print("Probabilistic EL Reasoning via WMC")
    print("=" * 60)

    ont = ELOntology()
    A = AtomicConcept("A")
    B = AtomicConcept("B")
    C = AtomicConcept("C")

    ax1 = ont.add_gci(A, B)    # A ⊑ B
    ax2 = ont.add_gci(B, C)    # B ⊑ C

    print(f"\nOntology:")
    print(f"  {ax1}  [P = 0.8]")
    print(f"  {ax2}  [P = 0.9]")
    print(f"\nQuery: A ⊑ C ?")
    print(f"Expected: P(A ⊑ C) = 0.8 * 0.9 = 0.72\n")

    axiom_weights = {ax1: 0.8, ax2: 0.9}
    result = el_to_wmc(ont, A, C, axiom_weights=axiom_weights, use_sdd=True)

    return result


def example_diamond():
    """
    Diamond-shaped reasoning with two independent paths.

    Ontology:
      ax1: A ⊑ B1   with probability 0.5
      ax2: A ⊑ B2   with probability 0.5
      ax3: B1 ⊑ C   with probability 1.0
      ax4: B2 ⊑ C   with probability 1.0

    Query: A ⊑ C ?

    There are two independent paths from A to C:
      Path 1: A ⊑ B1 ⊑ C  (requires ax1, ax3)
      Path 2: A ⊑ B2 ⊑ C  (requires ax2, ax4)

    P(A ⊑ C) = 1 - P(neither path) = 1 - (1-0.5)(1-0.5) = 0.75
    (This is where WMC shines — it correctly handles the disjunction.)
    """
    print("\n" + "=" * 60)
    print("Diamond Example: Two Independent Paths")
    print("=" * 60)

    ont = ELOntology()
    A = AtomicConcept("A")
    B1 = AtomicConcept("B1")
    B2 = AtomicConcept("B2")
    C = AtomicConcept("C")

    ax1 = ont.add_gci(A, B1)
    ax2 = ont.add_gci(A, B2)
    ax3 = ont.add_gci(B1, C)
    ax4 = ont.add_gci(B2, C)

    print(f"\nOntology:")
    print(f"  {ax1}  [P = 0.5]")
    print(f"  {ax2}  [P = 0.5]")
    print(f"  {ax3}  [P = 1.0]")
    print(f"  {ax4}  [P = 1.0]")
    print(f"\nQuery: A ⊑ C ?")
    print(f"Expected: P(A ⊑ C) = 1 - (1-0.5)(1-0.5) = 0.75\n")

    axiom_weights = {ax1: 0.5, ax2: 0.5, ax3: 1.0, ax4: 1.0}
    result = el_to_wmc(ont, A, C, axiom_weights=axiom_weights, use_sdd=True)

    return result


###############################################################################
#                                                                             #
#   MAIN                                                                      #
#                                                                             #
###############################################################################

if __name__ == "__main__":
    # Run the ELK paper example
    r1, r2 = example_elk_paper()

    # Show some Clark completion formulas
    print("\n" + "-" * 60)
    print("Sample Clark completion formulas:")
    for f in r1["clark_formulas"][:5]:
        print(f"  {f}")
    if len(r1["clark_formulas"]) > 5:
        print(f"  ... ({len(r1['clark_formulas'])} total)")

    # Run the probabilistic example
    r3 = example_probabilistic()

    # Run the diamond example (demonstrates handling of disjunctive paths)
    r4 = example_diamond()
