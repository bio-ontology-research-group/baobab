"""SROIQ-target owl2dl_nesy: a consequence-based, ALCHOQ-first extension of
the EL++ owl2dl_nesy codebase to OWL 2 DL (target fragment: ALCHOQ; full
ALCHOIQ⁺ deferred to follow-up work).

The architecture mirrors ``owl2dl_nesy.elpp`` but with three changes:

1. **Disjunctive heads.** The clausal language permits non-Horn heads,
   so the saturation output is a CNF rather than a definite Horn
   program. :mod:`owl2dl_nesy.sroiq.dlclauses` carries the relevant data
   structures.

2. **Equality as a first-class atom.** Nominals (``{a}``) and at-most
   number restrictions (``≤n R.C``) induce equalities between
   individuals; the calculus treats ``t₁ ≈ t₂`` as a literal in the
   clausal language and emits the congruence axioms during grounding.
   See :mod:`owl2dl_nesy.sroiq.dlclauses` for the literal types.

3. **Auxiliary constants.** The consequence-based calculus of
   Tena Cucala (DPhil thesis, Oxford) introduces structured auxiliary
   constants ``o_ρ`` to materialise the at-most-``n`` witnesses created
   by number restrictions. The set of such constants is bounded by the
   calculus parameter ``Λ`` on the maximum length of the nominal label
   ``ρ``; this gives termination without needing HermiT-style anywhere
   pairwise blocking.

Module layout (top-down):

* :mod:`owl2dl_nesy.sroiq.syntax`         — OWL/DL concept and role syntax,
                                       ABox/TBox/RBox dataclasses.
* :mod:`owl2dl_nesy.sroiq.dlclauses`      — context atoms and clauses.
* :mod:`owl2dl_nesy.sroiq.normalisation`  — syntax → DL-clauses (structural
                                       transformation à la
                                       Motik–Shearer–Horrocks 2009).
* :mod:`owl2dl_nesy.sroiq.cb_saturation`  — consequence-based saturation
                                       (Tena Cucala calculus; ALCH
                                       only in this initial cut).
* :mod:`owl2dl_nesy.sroiq.grounding`      — finite-domain grounding of the
                                       saturated clause set; emits
                                       propositional CNF.
* :mod:`owl2dl_nesy.sroiq.compile_sdd`    — SDD backend via PySDD (re-uses
                                       the existing EL++ compiler).
* :mod:`owl2dl_nesy.sroiq.compile_d4`     — d-DNNF backend via D4
                                       (planned; required for the
                                       ALCHOQ target).

See the top-level ``SROIQ-PLAN.md`` (§11) for the strategic decisions
that shape this layout.
"""

from __future__ import annotations
