"""Perception encoders for the four benchmarks.

Two encoders are needed:

* :class:`MnistEncoder` — a small CNN that maps a 28×28 grayscale
  image to a vector of per-concept logits.
* :class:`ProteinEncoder` — wraps a frozen ESM-2 model and adds a
  linear head over the mean-pooled residue embeddings.

Both encoders expose the same shape contract: the forward pass takes
a batch of inputs and returns a ``(B, n_concepts)`` tensor of
per-concept logits in a fixed concept order. The caller is
responsible for binding that order to the atom indices used by the
WMC layer (the experiment drivers do this once at startup).

The perception net never predicts relational atoms — relational
ABox axioms enter the loss as observations supplied to
:meth:`WmcLayer.wmc_with_evidence`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:  # pragma: no cover
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


# ---------------------------------------------------------------------------
# MNIST encoder
# ---------------------------------------------------------------------------


class MnistEncoder(nn.Module):
    """Small CNN producing per-concept logits for an MNIST image.

    Architecture: two conv blocks (32 and 64 channels) with 2×2
    max-pooling, then two fully-connected layers, then a linear
    output to ``n_concepts`` logits. The encoder is trained from
    scratch by every benchmark; it is small enough that the symbolic
    layer's effect dominates the runtime.
    """

    LATENT_DIM: int = 128

    def __init__(self, n_concepts: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, self.LATENT_DIM)
        self.fc2 = nn.Linear(self.LATENT_DIM, n_concepts)
        self.n_concepts = n_concepts

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate latent: ``(B, LATENT_DIM)`` post-ReLU FC1 output."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        return F.relu(self.fc1(x))

    def head(self, latent: torch.Tensor) -> torch.Tensor:
        """Concept logits from the latent: ``(B, LATENT_DIM) → (B, n_concepts)``."""
        return self.fc2(latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 28, 28)
        return self.head(self.features(x))

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        """Per-concept Bernoulli probabilities (independent across concepts)."""
        return torch.sigmoid(self.forward(x))


# ---------------------------------------------------------------------------
# Protein encoder
# ---------------------------------------------------------------------------


class ProteinEncoder(nn.Module):
    """Frozen ESM-2-small + linear head over per-concept logits.

    The ESM-2 weights are loaded once and frozen. The trainable
    parameters are the per-concept linear head only — this isolates
    the contribution of the symbolic layer from representation
    learning, exactly as the plan specifies.

    Loading ESM-2 requires the ``transformers`` package and a network
    connection on first use; subsequent runs use the local
    HuggingFace cache. To keep the unit test suite cheap and offline,
    construction is split into ``__init__`` (which only stores the
    model name) and :meth:`load`, which actually pulls the weights.
    Tests that exercise the encoder mark themselves with
    ``pytest.mark.slow`` and skip when the model isn't cached.
    """

    DEFAULT_MODEL = "facebook/esm2_t6_8M_UR50D"

    def __init__(self, n_concepts: int, model_name: str | None = None):
        super().__init__()
        self.n_concepts = n_concepts
        self.model_name = model_name or self.DEFAULT_MODEL
        self._esm: "PreTrainedModel | None" = None
        self._tokenizer: "PreTrainedTokenizerBase | None" = None
        # The linear head is allocated up front so its parameters
        # appear in ``parameters()`` from the start; the ESM weights
        # are loaded lazily.
        self.head = nn.Linear(self._embed_dim(), n_concepts)

    def _embed_dim(self) -> int:
        # facebook/esm2_t6_8M_UR50D has hidden size 320; hard-code
        # rather than load the model just to read the config so that
        # constructing the encoder costs nothing.
        return 320

    def load(self) -> None:
        """Materialise the ESM weights and freeze them."""
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._esm = AutoModel.from_pretrained(self.model_name)
        for p in self._esm.parameters():
            p.requires_grad_(False)
        self._esm.eval()

    def forward(self, sequences: list[str]) -> torch.Tensor:
        if self._esm is None:
            self.load()
        assert self._esm is not None and self._tokenizer is not None
        tokens = self._tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(next(self.head.parameters()).device)
        with torch.no_grad():
            out = self._esm(**tokens)
        # Mean-pool residue embeddings, ignoring padding tokens.
        mask = tokens["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.head(pooled)

    def probs(self, sequences: list[str]) -> torch.Tensor:
        return torch.sigmoid(self.forward(sequences))


# ---------------------------------------------------------------------------
# Pizza encoders (224×224 RGB images)
# ---------------------------------------------------------------------------


class PizzaCnnEncoder(nn.Module):
    """Small from-scratch CNN for 224×224 RGB pizza images.

    Four Conv→ReLU→MaxPool blocks (32/64/128/128 channels) reduce the
    spatial dimension to 14×14, followed by global average pooling and
    two fully-connected layers to ``n_concepts`` logits.
    """

    LATENT_DIM: int = 128

    def __init__(self, n_concepts: int):
        super().__init__()
        self.n_concepts = n_concepts
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(128, self.LATENT_DIM)
        self.fc2 = nn.Linear(self.LATENT_DIM, n_concepts)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate latent (post-FC1, post-ReLU); shape (B, LATENT_DIM)."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        x = F.max_pool2d(F.relu(self.conv4(x)), 2)
        x = self.pool(x).flatten(1)  # (B, 128)
        return F.relu(self.fc1(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.features(x))


class PizzaResnetEncoder(nn.Module):
    """Frozen torchvision ResNet-18 backbone + trainable linear head.

    Expects images normalised with the ImageNet mean/std (see
    ``owl2dl_nesy.data.pizzaiolo.load_image``). The backbone is frozen so
    only the final ``Linear(512, n_concepts)`` head receives gradients.
    """

    def __init__(self, n_concepts: int):
        super().__init__()
        from torchvision import models

        self.n_concepts = n_concepts
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for p in backbone.parameters():
            p.requires_grad_(False)
        backbone.eval()
        self.backbone = backbone
        self.head = nn.Linear(512, n_concepts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.backbone.conv1(x)
            feats = self.backbone.bn1(feats)
            feats = self.backbone.relu(feats)
            feats = self.backbone.maxpool(feats)
            feats = self.backbone.layer1(feats)
            feats = self.backbone.layer2(feats)
            feats = self.backbone.layer3(feats)
            feats = self.backbone.layer4(feats)
            feats = self.backbone.avgpool(feats).flatten(1)  # (B, 512)
        return self.head(feats)


# ---------------------------------------------------------------------------
# Helper: lift per-concept logits into the SDD atom layout
# ---------------------------------------------------------------------------


def project_to_atoms(
    concept_logits: torch.Tensor,
    concept_to_atom_index: dict[int, list[int]],
    n_atoms: int,
) -> torch.Tensor:
    """Place per-concept logits at the right atom positions.

    The perception encoder emits a logit per *concept*, but the SDD
    sees one Bernoulli per *ground atom* (one per (concept, individual)
    pair). The experiment driver passes a map from each encoder
    output index to the list of atom indices that should receive its
    sigmoid value (typically one per individual in the per-example
    domain). Atoms not covered by the map default to a flat 0.5,
    which the WMC layer interprets as "unknown" — these are the
    atoms whose value is unconstrained by perception (e.g. role
    atoms, latent NF4 fillers, etc.).

    Returns a ``(B, n_atoms)`` tensor of probabilities.
    """
    B = concept_logits.shape[0]
    probs = concept_logits.new_full((B, n_atoms), 0.5)
    sig = torch.sigmoid(concept_logits)
    for src_idx, dst_indices in concept_to_atom_index.items():
        for dst in dst_indices:
            probs[:, dst] = sig[:, src_idx]
    return probs
