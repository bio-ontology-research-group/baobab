"""SDD backend for owl2dl_nesy-SROIQ.

Re-uses :func:`owl2dl_nesy.grounding.circuit.compile_theory` directly — the
grounder in :mod:`owl2dl_nesy.sroiq.grounding` produces the same
:class:`owl2dl_nesy.grounding.ground_horn.GroundTheory` shape that the EL++
pipeline emits. This is the SDD entry point for the ALC / ALCH targets;
the d-DNNF backend planned for the full ALCHOQ target will live alongside
this one (``compile_d4.py``) once the calculus has been extended.
"""

from __future__ import annotations

from ..grounding.circuit import Circuit, compile_theory
from ..grounding.ground_horn import GroundTheory


def compile_to_sdd(theory: GroundTheory) -> Circuit:
    """Compile a SROIQ-grounded theory to an SDD circuit."""
    return compile_theory(theory)
