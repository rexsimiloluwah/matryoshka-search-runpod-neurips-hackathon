"""Measure embedding throughput on the pod's GPU and price it.

Matryoshka truncation saves storage and search time, not encoding time:
the model always computes all 768 numbers. This script measures what one
embedding costs on Runpod, so the README can price an index end to end.
"""

from __future__ import annotations

import json
import time

import torch

from common import (
    format_document,
    format_query,
    gpu_name,
    load_config,
    load_model,
    papers_with_abstracts,
    project_path,
    track_gpu_time,
)
from evaluate import encode


def measure_throughput(model, texts: list[str], batch_size: int) -> float:
    """Embed texts once to warm up, then time a second pass.

    Args:
        model: SentenceTransformer model.
        texts: Texts to embed, already wrapped in their prompts.
        batch_size: Texts per forward pass.

    Returns:
        Texts embedded per second.
    """
    encode(model, texts[:batch_size], batch_size)
    torch.cuda.synchronize()
    started = time.perf_counter()
    encode(model, texts, batch_size)
    torch.cuda.synchronize()
    return len(texts) / (time.perf_counter() - started)


def main() -> None:
    """Benchmark documents and queries and save the prices."""
    config = load_config()
    price = float(config["runpod"]["price_per_hr"])
    model = load_model(config["model"]["id"], config, bf16=True)
    papers = papers_with_abstracts(config, config["data"]["test_year"])

    with track_gpu_time(config, "throughput benchmark"):
        documents = [format_document(config, p["abstract"]) for p in papers]
        queries = [format_query(config, p["title"]) for p in papers]
        docs_per_sec = measure_throughput(model, documents, 256)
        queries_per_sec = measure_throughput(model, queries, 256)

    # Average document length, to make the numbers comparable
    tokens = model.tokenizer(documents[:1000])["input_ids"]
    avg_tokens = sum(min(len(t), model.max_seq_length) for t in tokens) / len(tokens)

    results = {
        "gpu": gpu_name(),
        "price_per_hr": price,
        "documents_per_sec": round(docs_per_sec, 1),
        "queries_per_sec": round(queries_per_sec, 1),
        "avg_document_tokens": round(avg_tokens, 1),
        "usd_per_million_documents": round(price / 3600 * 1e6 / docs_per_sec, 3),
        "usd_per_million_queries": round(price / 3600 * 1e6 / queries_per_sec, 3),
    }
    path = project_path(config, "results") / "throughput.json"
    path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
