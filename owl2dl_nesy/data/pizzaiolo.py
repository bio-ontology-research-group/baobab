"""Loader for the Pizzaïolo synthetic pizza dataset.

Dataset source: https://github.com/SysReIC/pizzaiolo (CC BY-NC 4.0).
Expected on disk as:

    <root>/
        csv/pizzaiolo_{train,valid,test}.csv
        images/img_XXXXX.png

Images are 224×224 RGB PNGs. The CSV row for each image gives the
named pizza type, topping counts, base, country, and a ``multilabel``
column (a stringified Python list of inferred pizza-property
classes). Toppings are binarised on load: ``AnchovyTopping=True`` iff
the anchovy count in the CSV is ≥ 1.
"""

from __future__ import annotations

import ast
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from owl2dl_nesy.ontologies.el.pizzaiolo import (
    BASE_OF,
    PROPERTY_CLASSES,
    TOPPING_ORDER,
    TOPPING_PROFILES,
    collect_property_classes,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class PizzaRecord:
    image_path: Path
    pizza_type: str  # e.g. "American"; "None" for the random class
    base: str  # "DeepPanBase" or "ThinAndCrispyBase"
    country: str  # "America" / "England" / "France" / "Italy" / ""
    multilabel: list[str]  # property-class memberships inferred by the ontology
    toppings: dict[str, bool]  # 16-key dict, binarised from CSV counts


def _parse_row(row: dict[str, str], images_dir: Path) -> PizzaRecord:
    toppings = {t: int(row[t]) > 0 for t in TOPPING_ORDER}
    return PizzaRecord(
        image_path=images_dir / row["img_name"],
        pizza_type=row["type"],
        base=row["hasBase"],
        country=row["hasCountryOfOrigin"],
        multilabel=list(ast.literal_eval(row["multilabel"])),
        toppings=toppings,
    )


def load_pizzaiolo(
    root: str | Path,
    split: str = "train",
    pizzas: Iterable[str] | None = None,
) -> list[PizzaRecord]:
    """Load one split of the dataset, optionally filtered to ``pizzas``.

    Parameters
    ----------
    root
        Root path of the unpacked ``pizzaiolo_dataset/``.
    split
        One of ``train``, ``valid``, ``test``.
    pizzas
        If given, keep only rows whose ``type`` is in this set. The
        ``"None"`` class is always dropped.
    """
    root = Path(root)
    csv_path = root / "csv" / f"pizzaiolo_{split}.csv"
    images_dir = root / "images"
    if not csv_path.exists():
        raise FileNotFoundError(f"pizzaiolo split CSV not found: {csv_path}")
    keep = set(pizzas) if pizzas else None
    records: list[PizzaRecord] = []
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["type"] == "None":
                continue
            if keep is not None and row["type"] not in keep:
                continue
            records.append(_parse_row(row, images_dir))
    return records


def load_image(path: Path, imagenet_norm: bool = False) -> torch.Tensor:
    """Load a 224×224 RGB PNG into a ``(3, 224, 224)`` float tensor in [0,1].

    If ``imagenet_norm`` is True, the ImageNet mean/std normalisation is
    applied so the tensor can feed a pretrained torchvision backbone.
    """
    from torchvision import transforms
    from PIL import Image

    img = Image.open(path).convert("RGB")
    t = transforms.ToTensor()(img)
    if imagenet_norm:
        t = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(t)
    return t


def supervision_for_pizza_type(
    record: PizzaRecord,
    pizzas: list[str],
) -> dict[str, bool]:
    """Pizza-identity supervision — the default pizzaiolo experiment.

    Reveals the pizza one-hot: ``{P(a)=True}`` for the true pizza and
    ``{P(a)=False}`` for every other pizza in the active subset. Toppings
    and property classes are latent. Gradient flows through the
    deterministic ontology axioms (``P ⊑ T`` and ``P ⊓ ¬T ⊑ ⊥``) to the
    16 topping atoms, which is where the reasoning-shortcut analysis
    lives: toppings with identical truth patterns across ``pizzas`` are
    logically interchangeable and the encoder cannot ground them
    separately from the pizza label alone.
    """
    return {f"{p}(a)": (p == record.pizza_type) for p in pizzas}


def supervision_for_property_class(
    record: PizzaRecord,
    pizzas: list[str],
    n_observations: int,
    rng: random.Random,
) -> dict[str, bool]:
    """Property-class supervision — the secondary / legacy experiment.

    Samples ``n_observations`` property-class axioms from the pool of
    classes referenced by the active pizza subset. Each sampled axiom
    is revealed at its true value (`CheesyPizza(a)=True` when the
    pizza belongs to `CheesyPizza`, False otherwise). Pizza identity
    and topping presence are both latent — the encoder must recover
    the topping vector from the image while the WMC circuit reasons
    over the property-class constraints.
    """
    all_props = collect_property_classes(pizzas)
    pos_props = set(PROPERTY_CLASSES[record.pizza_type])
    pool: list[tuple[str, bool]] = [
        (f"{c}(a)", c in pos_props) for c in all_props
    ]
    rng.shuffle(pool)
    evidence: dict[str, bool] = {f"{record.base}(a)": True}
    other_base = "ThinAndCrispyBase" if record.base == "DeepPanBase" else "DeepPanBase"
    evidence[f"{other_base}(a)"] = False
    for atom, value in pool[:n_observations]:
        evidence[atom] = value
    return evidence


def supervision_for_is_spicy(record: PizzaRecord) -> dict[str, bool]:
    """Single-binary-label supervision for the is_spicy task.

    Analogous to observing only ``stop(a)`` in the ``stop ⟵ red ∨
    pedestrian`` BEARS example: the model sees only whether the pizza
    belongs to the ``SpicyPizza`` property class, not which specific
    topping(s) caused it. Under the ``build_pizzaiolo_spicy_ontology``
    axioms, any non-empty subset of ``{Jalapeno, Peperonata,
    PeperoniSausage, Prawn}`` is a consistent witness, so BEARS
    ensemble members can and should pick different witnesses.
    """
    is_spicy = "SpicyPizza" in PROPERTY_CLASSES[record.pizza_type]
    return {"SpicyPizza(a)": is_spicy}


def ground_truth_for_is_spicy(record: PizzaRecord) -> dict[str, bool]:
    """Ground-truth latent atoms for is_spicy evaluation.

    Restricted to the six atoms that live in the task's circuit: the
    four spicy toppings, the intermediate ``SpicyTopping``, and the
    observed ``SpicyPizza``. Non-spicy toppings are deliberately
    excluded from the encoder's scope (see ``SPICY_CONCEPT_ORDER``
    docstring) because they have no supervisory or ontological link
    to the task and would only add unconstrained noise to BEARS's
    ensemble-std signal.
    """
    pos_tops = set(TOPPING_PROFILES[record.pizza_type])
    spicy_tops = {"JalapenoPepperTopping", "PeperonataTopping",
                  "PeperoniSausageTopping", "PrawnTopping"}
    gt: dict[str, bool] = {}
    for t in spicy_tops:
        gt[f"{t}(a)"] = (t in pos_tops)
    gt["SpicyTopping(a)"] = bool(pos_tops & spicy_tops)
    gt["SpicyPizza(a)"] = ("SpicyPizza" in PROPERTY_CLASSES[record.pizza_type])
    return gt


def ground_truth_for_pizza(record: PizzaRecord, pizzas: list[str]) -> dict[str, bool]:
    """Ground-truth atoms covering the full encoder concept order.

    Matches the encoder's output scope from
    ``build_pizzaiolo_el_ontology(pizzas)`` (see
    ``owl2dl_nesy/ontologies/el/pizzaiolo.py:114-`` and the
    ``concept_order`` documentation in ``run_pizzaiolo.py``):

    * 16 ``{Topping}(a)`` atoms (binarised from the CSV counts).
    * One ``{PizzaType}(a)`` atom for each pizza in the active subset.
    * One ``{PropertyClass}(a)`` atom for every property referenced by
      the active subset (``collect_property_classes(pizzas)``), with
      truth value ``record.pizza_type ∈ PROPERTY_CLASSES[...]``.
    * Two base atoms ``ThinAndCrispyBase(a)`` and ``DeepPanBase(a)``,
      one True and one False per record (``BASE_OF[record.pizza_type]``).

    Including the property and base atoms is required for Track B
    (``--supervision property_class``): the supervised label there is a
    sampled property atom (plus the two base atoms), and without those
    in ``ground_truth`` the eval harness cannot score them — every atom
    looks "latent" and ``label_accuracy`` is undefined.
    """
    gt: dict[str, bool] = {}
    for t in TOPPING_ORDER:
        gt[f"{t}(a)"] = record.toppings[t]
    for p in pizzas:
        gt[f"{p}(a)"] = (p == record.pizza_type)
    pos_props = set(PROPERTY_CLASSES[record.pizza_type])
    for c in collect_property_classes(pizzas):
        gt[f"{c}(a)"] = (c in pos_props)
    true_base = BASE_OF[record.pizza_type]
    for b in ("ThinAndCrispyBase", "DeepPanBase"):
        gt[f"{b}(a)"] = (b == true_base)
    return gt
