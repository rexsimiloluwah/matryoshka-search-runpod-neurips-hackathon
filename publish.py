"""Publish the Matryoshka fine-tune to the Hugging Face Hub.

Usage:
    python publish.py --repo <user>/embeddinggemma-300m-matryoshka-neurips
"""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi

from common import load_config, load_model, project_path

CARD_NOTE = """
## Matryoshka Search

Fine-tuned from `google/embeddinggemma-300m` with a from-scratch
implementation of the Matryoshka loss (Kusupati et al., NeurIPS 2022) on
NeurIPS 2024 title → abstract pairs, nested at 768, 512, 256, 128, 64 and
32 dimensions. Truncate the embedding to any of those sizes and
re-normalise.

Use EmbeddingGemma's prompts: `task: search result | query: ` for queries
and `title: none | text: ` for documents.

Code, results and a live endpoint: see the project README.
Weights are a derivative of EmbeddingGemma and are subject to the Gemma
Terms of Use (https://ai.google.dev/gemma/terms).
"""


def main() -> None:
    """Push the seed-0 Matryoshka model and note how to use it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    # Push the weights with the model card written at training time
    config = load_config()
    folder = project_path(config, "models") / "matryoshka-s0"
    model = load_model(str(folder), config)
    url = model.push_to_hub(
        args.repo,
        private=args.private,
        exist_ok=True,
        commit_message="Matryoshka fine-tune of EmbeddingGemma on NeurIPS papers",
    )

    # Prepend our usage note to the generated card
    api = HfApi()
    card_path = folder / "README.md"
    card = card_path.read_text() if card_path.exists() else "\n# Model\n"
    head, _, rest = card.partition("\n# ")
    api.upload_file(
        path_or_fileobj=(head + CARD_NOTE + "\n# " + rest).encode(),
        path_in_repo="README.md",
        repo_id=args.repo,
        commit_message="Add usage notes and licence",
    )
    print(url)


if __name__ == "__main__":
    main()
