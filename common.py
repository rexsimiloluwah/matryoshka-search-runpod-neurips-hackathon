"""Shared helpers: config, papers, text formats, models and the GPU ledger."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    """Read the project config.

    Args:
        path: YAML file to read.

    Returns:
        The parsed config.
    """
    return yaml.safe_load(path.read_text())


def project_path(config: dict, key: str) -> Path:
    """Resolve a folder from the config's paths section, creating it.

    Args:
        config: Parsed config.yaml.
        key: Name of the folder in the paths section, e.g. "results".

    Returns:
        The absolute folder path.
    """
    path = ROOT / config["paths"][key]
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_papers(config: dict, year: int) -> list[dict]:
    """Load the cleaned papers for one NeurIPS year, as written by data.py.

    Args:
        config: Parsed config.yaml.
        year: Conference year, e.g. 2025.

    Returns:
        One dict per paper with title, abstract, authors, topic and url.
    """
    path = project_path(config, "data") / f"neurips_{year}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def papers_with_abstracts(config: dict, year: int) -> list[dict]:
    """Load one year's papers, keeping those with a usable abstract.

    Args:
        config: Parsed config.yaml.
        year: Conference year.

    Returns:
        The papers whose abstract is long enough to search.
    """
    min_chars = config["data"]["min_abstract_chars"]
    papers = load_papers(config, year)
    return [p for p in papers if len(p["abstract"]) >= min_chars]


def format_query(config: dict, text: str) -> str:
    """Wrap a search query in EmbeddingGemma's query prompt.

    Args:
        config: Parsed config.yaml.
        text: The query.

    Returns:
        The text the model should embed.
    """
    return config["model"]["query_prompt"] + text


def format_document(config: dict, text: str, title: str | None = None) -> str:
    """Wrap a document in EmbeddingGemma's document prompt.

    Args:
        config: Parsed config.yaml.
        text: Body of the document.
        title: Title to include, or None for EmbeddingGemma's "none".

    Returns:
        The text the model should embed.
    """
    prompt = config["model"]["document_prompt"].format(title=title or "none")
    return prompt + text


def gpu_name() -> str:
    """Name the GPU this process runs on.

    Returns:
        The CUDA device name, or "cpu" without a GPU.
    """
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return torch.cuda.get_device_name(0)


def load_model(name_or_path: str, config: dict, bf16: bool = False):
    """Load a SentenceTransformer embedding model onto the GPU.

    Args:
        name_or_path: Hugging Face model id or a local folder.
        config: Parsed config.yaml.
        bf16: Cast the weights to bfloat16, for serving.

    Returns:
        The model, with prompts left to the caller.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    # Load, and make sure no prompt is added behind our back
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(name_or_path, device=device)
    model.max_seq_length = config["model"]["max_seq_length"]
    model.default_prompt_name = None

    if bf16:
        model = model.bfloat16()
    return model


@contextmanager
def track_gpu_time(config: dict, stage: str) -> Iterator[None]:
    """Time one pipeline stage and append it to the GPU ledger.

    Args:
        config: Parsed config.yaml, for the GPU price.
        stage: Name of the stage, e.g. "train matryoshka seed 0".

    Returns:
        A context manager; the stage is logged when the block exits.
    """
    started = time.time()
    yield
    seconds = time.time() - started

    # One JSON line per stage, priced at the pod's hourly rate
    price = float(config["runpod"]["price_per_hr"])
    record = {
        "stage": stage,
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(
            timespec="seconds",
        ),
        "seconds": round(seconds, 1),
        "gpu_hours": round(seconds / 3600, 5),
        "cost_usd": round(seconds / 3600 * price, 4),
        "gpu": gpu_name(),
    }
    ledger = project_path(config, "results") / "ledger.jsonl"
    with ledger.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"[ledger] {stage}: {seconds:.1f} s", flush=True)
