"""Load an OWL ontology into NF1–NF7 axioms by shelling out to Groovy.

The reference parser is :file:`owl2dl_nesy/elpp/owl/parse_owl.groovy`. It uses
the OWL API 5 reference implementation (pulled in via Grape on first
run) to read an ontology and emit one normalised axiom per JSON entry.
This module wraps that script with a small Python helper that converts
the JSON back into the dataclasses defined in :mod:`owl2dl_nesy.elpp.axioms`.

Why a Groovy subprocess and not in-process JPype: keeping the Java
runtime out of the Python import graph means that the rest of the
codebase (training loops, perception models, the SDD layer) does not
need a JVM, the test suite can skip OWL-loading tests cleanly when
``groovy`` is not on ``PATH``, and we can swap the parser out without
touching the Python package.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

from .axioms import Axiom, NF1, NF2, NF3, NF4, NF5, NF6, NF7, NFnomR, NFnomL

_PARSER_PATH = Path(__file__).parent / "owl" / "parse_owl.groovy"


class OwlLoaderError(RuntimeError):
    """Raised when the Groovy parser cannot translate an ontology."""


def groovy_available() -> bool:
    """Return ``True`` iff the ``groovy`` executable is on ``PATH``.

    Tests that need the OWL loader gate themselves on this so that
    machines without Groovy + JDK installed can still run the rest of
    the suite.
    """
    return shutil.which("groovy") is not None


def _run_parser(ontology_path: Path) -> dict:
    if not groovy_available():
        raise OwlLoaderError(
            "groovy executable not found on PATH; install Groovy 4 + a JDK"
        )
    if not _PARSER_PATH.exists():
        raise OwlLoaderError(f"parser not found at {_PARSER_PATH}")
    if not ontology_path.exists():
        raise OwlLoaderError(f"ontology not found: {ontology_path}")

    proc = subprocess.run(
        ["groovy", str(_PARSER_PATH), str(ontology_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    if proc.returncode != 0:
        raise OwlLoaderError(
            f"groovy parser failed (exit {proc.returncode}):\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise OwlLoaderError(
            f"could not decode parser output as JSON: {exc}\n"
            f"stdout begins: {proc.stdout[:500]}"
        ) from exc


def _entry_to_axiom(entry: dict) -> Axiom:
    nf = entry["nf"]
    if nf == "NF1":
        return NF1(entry["sub"], entry["sup"])
    if nf == "NF2":
        return NF2(entry["sub1"], entry["sub2"], entry["sup"])
    if nf == "NF3":
        return NF3(entry["sub"], entry["role"], entry["filler"])
    if nf == "NF4":
        return NF4(entry["role"], entry["filler"], entry["sup"])
    if nf == "NF5":
        return NF5(entry["sub"])
    if nf == "NF6":
        return NF6(entry["sub"], entry["sup"])
    if nf == "NF7":
        return NF7(entry["r1"], entry["r2"], entry["sup"])
    if nf == "NFnomR":
        return NFnomR(entry["sub"], entry["indiv"])
    if nf == "NFnomL":
        return NFnomL(entry["indiv"], entry["sup"])
    raise OwlLoaderError(f"unknown normal-form tag: {nf!r}")


def load_ontology(path: str | os.PathLike) -> tuple[list[Axiom], dict]:
    """Parse an OWL file and return its NF1–NF7 axioms.

    Parameters
    ----------
    path
        Path to an OWL ontology in any format the OWL API can read
        (functional syntax, RDF/XML, OBO, OWL/XML, …).

    Returns
    -------
    axioms
        List of normalised axioms ready to feed to
        :class:`owl2dl_nesy.elpp.completion.Completion`.
    metadata
        Dict with the parsed concept names, role names and ontology
        IRI as reported by the OWL API.
    """
    payload = _run_parser(Path(path))
    axioms = [_entry_to_axiom(e) for e in payload["axioms"]]
    metadata = {
        "iri": payload.get("iri", ""),
        "concept_names": list(payload.get("conceptNames", [])),
        "role_names": list(payload.get("roleNames", [])),
    }
    return axioms, metadata


def load_axioms(path: str | os.PathLike) -> list[Axiom]:
    """Convenience: just the axioms, no metadata."""
    axioms, _ = load_ontology(path)
    return axioms
