"""Finite Herbrand-style domains used by the grounder.

A domain is a list of named individuals plus a naming convention for
ground propositional atoms:

* concept atoms are written ``"C(a)"`` for concept ``C`` and individual
  ``a``;
* role atoms are written ``"r(a, b)"``.

The string form is what the grounder hands to the SDD compiler. We
intentionally keep this human-readable so that the SDD output and any
debugging traces are inspectable; renaming to opaque integers happens
inside the SDD layer.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    """A finite list of named individuals."""
    individuals: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.individuals)) != len(self.individuals):
            raise ValueError(f"duplicate individual names: {self.individuals}")

    def __iter__(self):
        return iter(self.individuals)

    def __len__(self) -> int:
        return len(self.individuals)


def concept_atom(concept: str, individual: str) -> str:
    """Canonical name for the propositional atom ``concept(individual)``."""
    return f"{concept}({individual})"


def role_atom(role: str, source: str, target: str) -> str:
    """Canonical name for the propositional atom ``role(source, target)``."""
    return f"{role}({source},{target})"


def eq_atom(a: str, b: str) -> str:
    """Canonical name for the propositional equality atom ``a ≈ b``."""
    return f"≈({a},{b})"
