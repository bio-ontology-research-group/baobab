"""Light-weight EL++ normalisation.

The four ontologies in this project are written directly in normal form
inside :mod:`owl2dl_nesy.ontologies` and so do not need a full OWL → NF
translator. This module provides only the structural rewrites we
actually need:

* equivalences ``A ≡ B`` are split into the two NF1 axioms ``A ⊑ B`` and
  ``B ⊑ A`` (used by the digit ontology where ``Zero ≡ Digit0``);
* a sanity-check pass that confirms every axiom passed to
  :func:`normalise` is already a member of one of the NF1–NF7 classes
  defined in :mod:`owl2dl_nesy.elpp.axioms`.

A full OWL → NF translator (introducing fresh concept names for nested
concept expressions, as in *The Incredible ELK* §3) is out of scope for
this prototype but can be added here later without touching the
saturation engine.
"""

from __future__ import annotations
from collections.abc import Iterable

from .axioms import Axiom, NF1


def equivalence(a: str, b: str) -> tuple[NF1, NF1]:
    """Encode ``A ≡ B`` as two NF1 axioms."""
    return NF1(a, b), NF1(b, a)


def normalise(axioms: Iterable[Axiom]) -> list[Axiom]:
    """Validate that the input is in normal form and return it as a list.

    Raises ``TypeError`` if any axiom is not one of NF1–NF7. The function
    is structured this way so that callers can be confident the
    saturation engine will not be handed an unsupported axiom shape.
    """
    out: list[Axiom] = []
    for ax in axioms:
        cls = type(ax).__name__
        if cls not in {"NF1", "NF2", "NF3", "NF4", "NF5", "NF6", "NF7"}:
            raise TypeError(
                f"axiom of type {cls} is not in EL++ normal form; "
                "use owl2dl_nesy.elpp.normal_form.equivalence() or pre-normalise"
            )
        out.append(ax)
    return out
