"""Fine-tune EmbeddingGemma on NeurIPS papers, the standard way or the
Matryoshka way, then evaluate it.

Both modes use the same data, steps, seed and contrastive loss. The only
difference is the nested sizes the loss is applied to:

    standard:   [768]
    matryoshka: [768, 512, 256, 128, 64, 32]

Usage:
    python train.py --mode matryoshka --seed 0 --save --nanobeir
"""

from __future__ import annotations

import argparse
import json

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.training_args import BatchSamplers

from common import (
    format_document,
    format_query,
    load_config,
    load_model,
    papers_with_abstracts,
    project_path,
    track_gpu_time,
)
from evaluate import evaluate_model
from mrl import MatryoshkaContrastiveLoss


def build_pairs(config: dict) -> Dataset:
    """Make (title, abstract) training pairs from the training year.

    Any paper whose title also appears in the test year is dropped, so the
    test set stays unseen.

    Args:
        config: Parsed config.yaml.

    Returns:
        A dataset with "anchor" (query) and "positive" (document) columns.
    """
    test_titles = {
        p["title"].lower()
        for p in papers_with_abstracts(config, config["data"]["test_year"])
    }
    papers = [
        p
        for p in papers_with_abstracts(config, config["data"]["train_year"])
        if p["title"].lower() not in test_titles
    ]
    return Dataset.from_dict({
        "anchor": [format_query(config, p["title"]) for p in papers],
        "positive": [format_document(config, p["abstract"]) for p in papers],
    })


def train_model(config: dict, mode: str, seed: int):
    """Fine-tune EmbeddingGemma with the standard or Matryoshka loss.

    Args:
        config: Parsed config.yaml.
        mode: "standard" or "matryoshka".
        seed: Random seed for initialisation order and batching.

    Returns:
        The trained model and the trainer's log history.
    """
    train = config["train"]
    model = load_model(config["model"]["id"], config)

    # Shuffle with the run's seed: the trainer's no-duplicates sampler gave
    # the same batches for every seed, so seeds would not be independent
    pairs = build_pairs(config).shuffle(seed=seed)
    print(f"{mode} seed {seed}: {len(pairs)} training pairs", flush=True)

    # The only difference between the two modes
    dims = config["matryoshka"]["dims"] if mode == "matryoshka" else [768]
    loss = MatryoshkaContrastiveLoss(model, dims=dims, scale=train["scale"])

    args = SentenceTransformerTrainingArguments(
        output_dir=str(project_path(config, "models") / f"tmp-{mode}-{seed}"),
        num_train_epochs=train["epochs"],
        per_device_train_batch_size=train["batch_size"],
        learning_rate=train["learning_rate"],
        warmup_ratio=train["warmup_ratio"],
        bf16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        logging_steps=5,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=pairs,
        loss=loss,
    )
    trainer.train()
    return model, trainer.state.log_history


def main() -> None:
    """Train one run, evaluate it and optionally keep the weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["standard", "matryoshka"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--nanobeir", action="store_true")
    args = parser.parse_args()

    config = load_config()
    name = f"{args.mode}-s{args.seed}"

    # Train, timing it for the GPU ledger
    with track_gpu_time(config, f"train {name}"):
        model, history = train_model(config, args.mode, args.seed)
    logs = project_path(config, "results") / "train" / f"{name}.json"
    logs.parent.mkdir(parents=True, exist_ok=True)
    logs.write_text(json.dumps(history, indent=1))

    # Evaluate on the held-out year
    with track_gpu_time(config, f"evaluate {name}"):
        evaluate_model(
            model,
            config,
            name,
            nanobeir=args.nanobeir,
            extra={"mode": args.mode, "seed": args.seed},
        )

    if args.save:
        model.save(str(project_path(config, "models") / name))
        print(f"saved models/{name}", flush=True)


if __name__ == "__main__":
    main()
