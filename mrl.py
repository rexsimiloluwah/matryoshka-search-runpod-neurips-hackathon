"""Matryoshka Representation Learning (Kusupati et al., NeurIPS 2022).

The paper trains one embedding so that every prefix of it is a good
embedding on its own. Its loss is the ordinary task loss applied to each
nested prefix and summed (eq. 1 of the paper, with equal weights). Here
the task loss is the in-batch contrastive loss used to train retrieval
models, so the whole method is MatryoshkaContrastiveLoss below.

The rest of the file is what makes Matryoshka embeddings useful at
serving time: truncation, int8 and binary quantization, and the paper's
adaptive retrieval (shortlist small, re-rank big).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

CITATION = """@inproceedings{kusupati2022matryoshka,
  title     = {Matryoshka Representation Learning},
  author    = {Kusupati, Aditya and Bhatt, Gantavya and Rege, Aniket and
               Wallingford, Matthew and Sinha, Aditya and Ramanujan, Vivek
               and Howard-Snyder, William and Chen, Kaifeng and Kakade, Sham
               and Jain, Prateek and Farhadi, Ali},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}"""

BYTES_PER_NUMBER = {"float32": 4.0, "int8": 1.0, "binary": 1 / 8}


class MatryoshkaContrastiveLoss(nn.Module):
    """In-batch contrastive loss summed over nested embedding prefixes.

    With dims=[768] this is the standard retrieval fine-tuning loss
    (MultipleNegativesRankingLoss). With several dims it is the Matryoshka
    loss: the same model and data, only the nested sizes differ.
    """

    def __init__(
        self,
        model: nn.Module,
        dims: list[int],
        weights: list[float] | None = None,
        scale: float = 20.0,
    ) -> None:
        """Set up the loss.

        Args:
            model: SentenceTransformer being trained.
            dims: Nested prefix sizes, e.g. [768, 512, 256, 128, 64, 32].
            weights: Weight of each size's loss; the paper uses all ones.
            scale: Inverse temperature applied to cosine similarities.
        """
        super().__init__()
        self.model = model
        self.dims = sorted(dims, reverse=True)
        self.weights = weights or [1.0] * len(self.dims)
        self.scale = scale

    def forward(
        self,
        sentence_features: list[dict[str, Tensor]],
        labels: Tensor | None = None,
    ) -> Tensor:
        """Compute the loss for one batch of (query, document) pairs.

        Args:
            sentence_features: Tokenized queries, then tokenized documents.
            labels: Unused; document i is the answer to query i.

        Returns:
            The weighted sum of the contrastive loss at every size.
        """
        # Embed queries and their matching documents at full size
        queries, documents = [
            self.model(features)["sentence_embedding"]
            for features in sentence_features
        ]
        targets = torch.arange(len(queries), device=queries.device)

        # Same loss on every nested prefix: the other documents in the
        # batch are the negatives for each query
        loss = queries.new_zeros(())
        for dim, weight in zip(self.dims, self.weights):
            q = F.normalize(queries[:, :dim], dim=-1)
            d = F.normalize(documents[:, :dim], dim=-1)
            logits = self.scale * q @ d.T
            loss = loss + weight * F.cross_entropy(logits, targets)
        return loss

    def get_config_dict(self) -> dict:
        """Describe the loss for the saved model card.

        Returns:
            The nested sizes, weights and scale.
        """
        return {"dims": self.dims, "weights": self.weights, "scale": self.scale}

    @property
    def citation(self) -> str:
        """BibTeX for the paper this loss implements.

        Returns:
            The citation string.
        """
        return CITATION


def truncate(embeddings: Tensor, dim: int) -> Tensor:
    """Keep the first dim numbers of each embedding and re-normalize.

    Args:
        embeddings: Full-size embeddings, one per row.
        dim: Number of leading dimensions to keep.

    Returns:
        Unit-length embeddings of size dim, in float32.
    """
    return F.normalize(embeddings[:, :dim].float(), dim=-1)


def int8_ranges(corpus: Tensor) -> tuple[Tensor, Tensor]:
    """Calibrate int8 quantization on a corpus, one range per dimension.

    Args:
        corpus: Document embeddings, one per row.

    Returns:
        The per-dimension minimum and maximum.
    """
    return corpus.min(dim=0).values, corpus.max(dim=0).values


def quantize(
    embeddings: Tensor,
    precision: str,
    ranges: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Quantize embeddings to the given precision, kept as float for math.

    Args:
        embeddings: Unit-length embeddings, one per row.
        precision: "float32", "int8" or "binary".
        ranges: Per-dimension (min, max) from int8_ranges, for int8.

    Returns:
        The quantized values: integers in [-128, 127] for int8, and +1/-1
        signs for binary (one bit per number when stored).
    """
    if precision == "float32":
        return embeddings
    if precision == "int8":
        low, high = ranges
        width = (high - low).clamp_min(1e-8)
        steps = (embeddings - low) / width * 255 - 128
        return steps.round().clamp(-128, 127)
    if precision == "binary":
        return torch.where(embeddings > 0, 1.0, -1.0)
    raise ValueError(f"unknown precision: {precision}")


def similarity(
    queries: Tensor,
    documents: Tensor,
    precision: str,
    ranges: tuple[Tensor, Tensor] | None = None,
    seed: int = 0,
) -> Tensor:
    """Score every query against every document at a given precision.

    Args:
        queries: Unit-length query embeddings, one per row.
        documents: Unit-length document embeddings, one per row.
        precision: "float32", "int8" or "binary".
        ranges: int8 calibration from the documents, for int8.
        seed: Seed for breaking ties between equal integer scores.

    Returns:
        A (queries, documents) score matrix; higher is more similar.
        For binary this equals dim minus twice the Hamming distance.
    """
    scores = quantize(queries, precision, ranges) @ quantize(
        documents,
        precision,
        ranges,
    ).T

    # Integer scores tie often at small sizes: break ties at random, with
    # noise below 1 so it never reorders two different scores
    if precision != "float32":
        generator = torch.Generator(device=scores.device).manual_seed(seed)
        noise = torch.rand(
            scores.shape,
            generator=generator,
            device=scores.device,
        )
        scores = scores + noise
    return scores


def bytes_per_vector(dim: int, precision: str) -> float:
    """Storage for one embedding.

    Args:
        dim: Number of dimensions kept.
        precision: "float32", "int8" or "binary".

    Returns:
        Bytes per stored vector.
    """
    return dim * BYTES_PER_NUMBER[precision]


def adaptive_rerank(
    coarse_scores: Tensor,
    queries_full: Tensor,
    documents_full: Tensor,
    shortlist: int,
) -> tuple[Tensor, Tensor]:
    """Adaptive retrieval: shortlist with small embeddings, re-rank big.

    Section 4.3 of the paper: a cheap low-dimensional search picks a
    shortlist, and full-size embeddings re-rank only that shortlist.

    Args:
        coarse_scores: (queries, documents) scores from the small search.
        queries_full: Full-size unit-length query embeddings.
        documents_full: Full-size unit-length document embeddings.
        shortlist: How many candidates to re-rank per query.

    Returns:
        The candidate document indices per query, sorted best first, and
        their full-size scores.
    """
    # Shortlist with the cheap scores
    shortlist = min(shortlist, coarse_scores.shape[1])
    candidates = coarse_scores.topk(shortlist, dim=1).indices

    # Re-rank only the shortlist with full-size embeddings
    fine = torch.einsum(
        "qd,qkd->qk",
        queries_full,
        documents_full[candidates],
    )
    order = fine.argsort(dim=1, descending=True)
    return candidates.gather(1, order), fine.gather(1, order)
