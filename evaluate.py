"""Evaluate an embedding model at every Matryoshka size and precision.

Main benchmark: find a NeurIPS paper's abstract from its title, among all
abstracts of the test year. Every paper is a query with exactly one right
answer, so no hand labels are needed. A second check, NanoBEIR, measures
general retrieval so we can see what fine-tuning costs outside NeurIPS.

Usage:
    python evaluate.py --name base        # EmbeddingGemma as released
"""

from __future__ import annotations

import argparse
import json
import math

import torch

from common import (
    format_document,
    format_query,
    load_config,
    load_model,
    papers_with_abstracts,
    project_path,
    track_gpu_time,
)
from mrl import (
    adaptive_rerank,
    bytes_per_vector,
    int8_ranges,
    similarity,
    truncate,
)


def encode(model, texts: list[str], batch_size: int = 256) -> torch.Tensor:
    """Embed texts in bfloat16 and return unit-length float32 vectors.

    Args:
        model: SentenceTransformer model.
        texts: Texts, already wrapped in their prompts.
        batch_size: Texts per forward pass.

    Returns:
        One embedding per text, as rows of a GPU tensor.
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    return embeddings.float()


def gold_ranks(scores: torch.Tensor) -> torch.Tensor:
    """Rank of the right document for each query; document i answers query i.

    Args:
        scores: (queries, documents) score matrix.

    Returns:
        The 1-based rank of each query's right document.
    """
    gold = scores.diagonal()
    return (scores > gold[:, None]).sum(dim=1) + 1


def adaptive_gold_ranks(
    coarse_scores: torch.Tensor,
    queries_full: torch.Tensor,
    documents_full: torch.Tensor,
    shortlist: int,
    chunk: int = 512,
) -> torch.Tensor:
    """Rank of the right document after adaptive retrieval.

    Args:
        coarse_scores: Scores from the small first-pass search.
        queries_full: Full-size query embeddings.
        documents_full: Full-size document embeddings.
        shortlist: Candidates re-ranked per query.
        chunk: Queries processed at once, to bound GPU memory.

    Returns:
        The 1-based rank per query; a miss from the shortlist counts as
        a rank past every metric's cut-off.
    """
    miss = coarse_scores.shape[1] + 1
    ranks = []
    for start in range(0, len(queries_full), chunk):
        rows = slice(start, start + chunk)
        candidates, _ = adaptive_rerank(
            coarse_scores[rows],
            queries_full[rows],
            documents_full,
            shortlist,
        )

        # Position of the right document in the re-ranked shortlist
        gold = torch.arange(start, start + len(candidates), device=candidates.device)
        hits = candidates == gold[:, None]
        position = hits.float().argmax(dim=1) + 1
        ranks.append(torch.where(hits.any(dim=1), position, miss))
    return torch.cat(ranks)


def retrieval_metrics(ranks: torch.Tensor) -> dict:
    """Standard retrieval metrics for one right answer per query.

    Args:
        ranks: 1-based rank of the right document per query.

    Returns:
        nDCG@10, MRR@10 and recall at 1, 10 and 100.
    """
    ranks = ranks.float()
    top10 = (ranks <= 10).float()
    return {
        "ndcg@10": (top10 / torch.log2(ranks + 1)).mean().item(),
        "mrr@10": (top10 / ranks).mean().item(),
        "recall@1": (ranks <= 1).float().mean().item(),
        "recall@10": top10.mean().item(),
        "recall@100": (ranks <= 100).float().mean().item(),
    }


def evaluate_retrieval(
    queries: torch.Tensor,
    documents: torch.Tensor,
    config: dict,
) -> list[dict]:
    """Score one model at every size, precision and search method.

    Args:
        queries: Full-size query embeddings.
        documents: Full-size document embeddings, aligned with queries.
        config: Parsed config.yaml.

    Returns:
        One row of metrics per (method, size, precision).
    """
    dims = config["matryoshka"]["dims"]
    full = dims[0]
    rows = []

    # Flat search: every document compared at the chosen size
    for precision in config["evaluate"]["precisions"]:
        for dim in dims:
            q, d = truncate(queries, dim), truncate(documents, dim)
            ranges = int8_ranges(d) if precision == "int8" else None
            ranks = gold_ranks(similarity(q, d, precision, ranges))
            rows.append({
                "method": "flat",
                "dim": dim,
                "precision": precision,
                "bytes_per_doc": bytes_per_vector(dim, precision),
                **retrieval_metrics(ranks),
            })

    # Adaptive retrieval: shortlist small, re-rank the shortlist at full size
    q_full, d_full = truncate(queries, full), truncate(documents, full)
    for precision in ("float32", "binary"):
        for dim in config["evaluate"]["adaptive_dims"]:
            q, d = truncate(queries, dim), truncate(documents, dim)
            coarse = similarity(q, d, precision)
            ranks = adaptive_gold_ranks(
                coarse,
                q_full,
                d_full,
                config["evaluate"]["shortlist"],
            )
            rows.append({
                "method": "adaptive",
                "dim": dim,
                "precision": precision,
                "bytes_per_doc": bytes_per_vector(dim, precision),
                **retrieval_metrics(ranks),
            })
    return rows


def evaluate_nanobeir(model, config: dict) -> list[dict]:
    """General-retrieval check on NanoBEIR at several sizes.

    Args:
        model: SentenceTransformer model.
        config: Parsed config.yaml.

    Returns:
        One row per size with the mean nDCG@10 and each dataset's score.
    """
    from sentence_transformers.evaluation import NanoBEIREvaluator

    rows = []
    for dim in config["evaluate"]["nanobeir_dims"]:
        evaluator = NanoBEIREvaluator(
            dataset_names=config["evaluate"]["nanobeir"],
            truncate_dim=dim,
            batch_size=128,
            query_prompts=config["model"]["query_prompt"],
            corpus_prompts=format_document(config, ""),
            show_progress_bar=False,
            write_csv=False,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = evaluator(model)

        # Keep the nDCG@10 keys: one mean and one per dataset
        ndcg = {k: v for k, v in scores.items() if k.endswith("ndcg@10")}
        mean = [v for k, v in ndcg.items() if "mean" in k]
        rows.append({
            "dim": dim,
            "ndcg@10": mean[0] if mean else sum(ndcg.values()) / len(ndcg),
            "per_dataset": {k: v for k, v in ndcg.items() if "mean" not in k},
        })
        print(f"  NanoBEIR @{dim}: {rows[-1]['ndcg@10']:.4f}", flush=True)
    return rows


def evaluate_model(
    model,
    config: dict,
    name: str,
    nanobeir: bool = True,
    extra: dict | None = None,
) -> dict:
    """Run every evaluation for one model and save the results.

    Args:
        model: SentenceTransformer model.
        config: Parsed config.yaml.
        name: Run name, used for the results file, e.g. "matryoshka-s0".
        nanobeir: Also run the NanoBEIR general-retrieval check.
        extra: More fields to store with the results, e.g. the seed.

    Returns:
        The saved results.
    """
    model.eval()
    papers = papers_with_abstracts(config, config["data"]["test_year"])

    # Titles are the queries; abstracts (without titles) are the documents
    queries = encode(model, [format_query(config, p["title"]) for p in papers])
    documents = encode(
        model,
        [format_document(config, p["abstract"]) for p in papers],
    )
    results = {
        "name": name,
        "test_year": config["data"]["test_year"],
        "n_queries": len(papers),
        **(extra or {}),
        "retrieval": evaluate_retrieval(queries, documents, config),
    }
    if nanobeir:
        try:
            results["nanobeir"] = evaluate_nanobeir(model, config)
        except Exception as error:  # a download failure must not lose a run
            print(f"NanoBEIR skipped: {error}", flush=True)

    # Print the headline numbers and save everything
    for row in results["retrieval"]:
        if row["method"] == "flat" and row["precision"] == "float32":
            print(f"  {name} @{row['dim']}: nDCG@10 {row['ndcg@10']:.4f}")
    path = project_path(config, "results") / "eval" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1))
    return results


def main() -> None:
    """Evaluate a model given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="base")
    parser.add_argument("--model", default=None, help="id or folder")
    parser.add_argument("--no-nanobeir", action="store_true")
    args = parser.parse_args()

    config = load_config()
    model = load_model(args.model or config["model"]["id"], config)
    with track_gpu_time(config, f"evaluate {args.name}"):
        evaluate_model(
            model,
            config,
            args.name,
            nanobeir=not args.no_nanobeir,
            extra={"mode": args.name, "seed": None},
        )


if __name__ == "__main__":
    main()
