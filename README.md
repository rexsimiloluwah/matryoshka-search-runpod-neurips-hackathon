# 🪆 Matryoshka Search

**Paper → endpoint.** We implemented *Matryoshka Representation Learning*
(Kusupati et al., NeurIPS 2022) from scratch, used it to fine-tune Google's
EmbeddingGemma on NeurIPS papers, measured it against a standard fine-tune,
and served both as a live embedding endpoint and paper finder on Runpod.

- **Live demo:** https://sjs4nclkd6xbvr-7860.proxy.runpod.net
- **API docs:** https://sjs4nclkd6xbvr-7860.proxy.runpod.net/docs
- **Paper:** [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147), NeurIPS 2022
- **Base model:** [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)
- **Our model:** [Similoluwa/embeddinggemma-300m-matryoshka-neurips](https://huggingface.co/Similoluwa/embeddinggemma-300m-matryoshka-neurips)

![Matryoshka Search block diagram: NeurIPS papers flow into a Runpod H100 pod that fine-tunes, evaluates and serves EmbeddingGemma, producing results, a Hugging Face model and a public endpoint](docs/architecture.svg)

## Headline

> **At 32 numbers per paper (24× smaller), the Matryoshka fine-tune scores
> 0.866 nDCG@10, against 0.790 for a standard fine-tune and 0.410 for
> EmbeddingGemma as released.** It gives up 0.006 at full size (0.968 vs
> 0.974). Add the paper's adaptive retrieval and a 32-number first pass
> reaches 0.960, 99% of full-size quality.

![Search quality as the embedding shrinks](docs/plots/1_quality_vs_size.png)

- **Recall@1 at 32 numbers:** 79.9% (Matryoshka) vs 70.8% (standard) vs
  29.5% (no fine-tune). The right paper is the first hit 4 times in 5.
- **Seeds:** spreads are ≤ 0.002 at full precision; the 0.076 gap at 32 is
  about 40× the spread.
- **Cost of the whole study:** 26.5 GPU-minutes on one H100, $1.94.

## The idea in 30 seconds

- An embedding is a list of numbers: 768 for EmbeddingGemma. Storing and
  scanning them is the main cost of semantic search at scale.
- MRL trains the model so the **first 32, 64, 128… numbers are a good
  embedding on their own**. Cut the vector, keep the quality.
- The loss is the usual retrieval loss, applied to every prefix and summed.
  Our implementation is ~15 lines: [`MatryoshkaContrastiveLoss`](mrl.py).

```python
for dim, weight in zip(self.dims, self.weights):
    q = F.normalize(queries[:, :dim], dim=-1)
    d = F.normalize(documents[:, :dim], dim=-1)
    loss = loss + weight * F.cross_entropy(self.scale * q @ d.T, targets)
```

## What we did

1. **Data:** NeurIPS accepted papers from neurips.cc.
   - 2024: 4,537 papers for training.
   - 2025: 5,857 papers for testing.
   - 2026: 9,109 papers (titles and topics) for the demo.
2. **Task:** find a paper's abstract from its title, among every 2025
   abstract. One right answer per query, no hand labels, and no test paper
   is seen in training.
3. **Two fine-tunes of EmbeddingGemma**, identical except for the loss sizes:
   - **Standard:** contrastive loss at 768
   - **Matryoshka:** the same loss summed over 768, 512, 256, 128, 64, 32
   - 3 epochs, batch 128, lr 2e-5, bf16, 3 seeds each
4. **Evaluate** every model at 6 sizes × 3 precisions (float32, int8,
   binary), plus the paper's adaptive retrieval and a NanoBEIR check.
5. **Serve** on one Runpod H100 pod: a FastAPI endpoint and a Gradio demo.

## Results

All numbers: NeurIPS 2025 title → abstract search over 5,857 papers,
nDCG@10, mean ± sd over 3 seeds for the fine-tunes. Raw results per run are
in [`results/eval/`](results/eval).

### 1. The Matryoshka loss wins where EmbeddingGemma was never trained

| Size | Bytes (float32) | No fine-tune | Standard fine-tune | Matryoshka fine-tune |
|---|---|---|---|---|
| 768 | 3,072 | 0.964 | **0.974** ± 0.002 | 0.968 ± 0.001 |
| 512 | 2,048 | 0.960 | **0.973** ± 0.001 | 0.966 ± 0.001 |
| 256 | 1,024 | 0.948 | **0.967** ± 0.002 | 0.962 ± 0.001 |
| 128 | 512 | 0.915 | **0.957** ± 0.002 | 0.953 ± 0.001 |
| 64 | 256 | 0.790 | 0.921 ± 0.001 | **0.931** ± 0.002 |
| 32 | 128 | 0.410 | 0.790 ± 0.002 | **0.866** ± 0.001 |

- At 128 and above, the standard fine-tune is slightly better (by
  0.004–0.007). Below 128, the sizes EmbeddingGemma was not trained for,
  the Matryoshka loss wins: +0.010 at 64 and +0.076 at 32.
- **A surprise:** we expected a standard fine-tune to damage the small
  sizes. It does not: it lifts 32 from 0.410 to 0.790, because
  EmbeddingGemma was already trained the Matryoshka way. The Matryoshka
  loss adds +0.076 on top.

### 2. Adaptive retrieval recovers almost everything

The paper's §4.3: search a small index for 100 candidates, then re-rank
only those with all 768 numbers.

![Adaptive retrieval](docs/plots/3_adaptive_retrieval.png)

| First-pass index | Bytes per paper | Standard: flat → adaptive | Matryoshka: flat → adaptive |
|---|---|---|---|
| 32 × float32 | 128 | 0.790 → 0.947 | 0.866 → **0.960** |
| 64 × float32 | 256 | 0.921 → **0.972** | 0.931 → 0.967 |
| 32 × binary | **4** | 0.339 → 0.752 | 0.471 → **0.847** |
| 64 × binary | **8** | 0.667 → 0.921 | 0.744 → **0.938** |
| 128 × binary | 16 | 0.865 → **0.966** | 0.881 → 0.962 |

- **8 bytes per paper**, a first-pass index 384× smaller than 768 × float32,
  reaches 0.938 with the Matryoshka model: 97% of its full-size score.
- Tiny binary indexes are where the Matryoshka loss matters most:
  +0.095 at 4 bytes and +0.017 at 8 bytes after re-ranking.

### 3. Per byte, quantize before you truncate

![Quality per byte](docs/plots/2_quality_vs_bytes.png)

- At 128 bytes per paper: 128 × int8 scores 0.951, while 32 × float32
  scores 0.866 (Matryoshka model).
- **Sweet spot:** 256 × int8 = 256 bytes, 0.961 (Matryoshka), 99% of
  full-size quality in a 12× smaller index.

| Size | Standard int8 | Matryoshka int8 | Standard binary | Matryoshka binary |
|---|---|---|---|---|
| 768 | 0.974 | 0.967 | 0.967 | 0.960 |
| 256 | 0.965 | 0.961 | 0.935 | 0.934 |
| 128 | 0.953 | 0.951 | 0.865 | 0.881 |
| 64 | 0.911 | 0.925 | 0.667 | 0.744 |
| 32 | 0.768 | 0.854 | 0.339 | 0.471 |

### 4. The price of specialising: general retrieval

![NanoBEIR](docs/plots/4_nanobeir.png)

| Model (seed 0) | 768 | 256 | 128 | 64 | 32 |
|---|---|---|---|---|---|
| No fine-tune | **0.553** | **0.543** | **0.488** | **0.435** | 0.266 |
| Standard fine-tune | 0.516 | 0.506 | 0.474 | 0.406 | 0.299 |
| Matryoshka fine-tune | 0.505 | 0.487 | 0.441 | 0.402 | **0.318** |

- Fine-tuning on NeurIPS papers costs 0.04–0.05 on general retrieval
  (NanoBEIR SciFact, SCIDOCS, NFCorpus) at full size. Use the fine-tunes
  for NeurIPS-style search, not as general embedders.
- At 32 numbers both fine-tunes beat the original even outside NeurIPS,
  the Matryoshka one most.

Full tables, including recall@1: [`results/tables.md`](results/tables.md).

## The endpoint

One process serves the API and the demo on port 7860, behind the Runpod
proxy.

| Route | What it does |
|---|---|
| `GET /search` | Search NeurIPS 2025 + 2026 papers at any size, precision, model |
| `POST /embed` | Embed any text at any size (8–768) and precision |
| `GET /health` | Status, GPU, loaded models, traffic |
| `GET /docs` | Interactive API docs |
| `/` | The demo |

```bash
URL=https://sjs4nclkd6xbvr-7860.proxy.runpod.net

# Search at 64 numbers, then re-rank the top 100 at 768
curl "$URL/search?q=kv+cache+compression&dim=64&adaptive=true&k=5"

# 128-number binary embedding: 16 bytes
curl -X POST $URL/embed -H "Content-Type: application/json" \
  -d '{"texts": ["Matryoshka embeddings"], "kind": "query", "dim": 128, "precision": "binary"}'
```

**The demo** puts the standard and Matryoshka fine-tunes side by side. Drag
the size from 768 to 32 and watch which results survive: each column shows
how many of its top 10 match its own full-size search. Toggle int8 or
binary, or switch on adaptive retrieval.

![The demo: standard vs Matryoshka fine-tune, side by side](docs/plots/0_demo.png)

## GPU hours and cost

Every experiment stage times itself on the GPU and appends to
[`results/ledger.jsonl`](results/ledger.jsonl). Runpod Secure Cloud,
NVIDIA H100 80GB HBM3, EU-FR-1, **$4.39/hr** (from the create-pod response).

| Stage | Time | GPU-hours | Cost |
|---|---|---|---|
| Download papers | 1.0 min | 0.016 | $0.07 |
| Train: 2 losses × 3 seeds, 81 s each | 8.1 min | 0.135 | $0.59 |
| Evaluate: 7 models × 24 settings + NanoBEIR | 5.6 min | 0.093 | $0.41 |
| Throughput benchmark | 0.1 min | 0.002 | $0.01 |
| First attempt, discarded (see notes) | 11.7 min | 0.195 | $0.86 |
| **Total experiments** | **26.5 min** | **0.442** | **$1.94** |

- **Whole pod session** (setup, experiments, debugging, writing): pod
  created 20:35 UTC; about 45 minutes and $3.26 by the time results were
  final (21:20 UTC). Serving the demo afterwards costs $4.39/hr on this GPU.
- **Serving needs about 7 GB of GPU memory**, so a much smaller GPU would
  serve it; the H100 was for training speed.
- **Embedding cost on Runpod** (measured, `benchmark.py`):

| GPU | Documents/s | Queries/s | $ per 1M documents | $ per 1M queries |
|---|---|---|---|---|
| H100 80GB | 1,045 (avg 260 tokens) | 5,518 | $1.17 | $0.22 |

- Matryoshka sizes do not change embedding cost (the model always computes
  768 numbers). They shrink storage and search: per million papers, 3.07 GB
  at 768 × float32, 128 MB at 32 × float32, 8 MB at 64 × binary.

## Reproduce

```bash
# On a Runpod PyTorch pod (we used runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404)
git clone <this repo> && cd <repo>
echo <your HF token> > $HF_HOME/token   # EmbeddingGemma is gated: accept its licence first
bash scripts/setup.sh                   # pip install
bash scripts/run_experiments.sh         # data, baseline, 6 fine-tunes, benchmark, plots
bash scripts/serve.sh                   # endpoint + demo on :7860
```

All settings live in [`config.yaml`](config.yaml).

## Project layout

| File | Purpose |
|---|---|
| [`mrl.py`](mrl.py) | **The paper:** Matryoshka loss, truncation, int8/binary quantization, adaptive retrieval |
| [`train.py`](train.py) | Standard vs Matryoshka fine-tune (same everything but the loss sizes) |
| [`evaluate.py`](evaluate.py) | Title → abstract benchmark at every size and precision, NanoBEIR |
| [`data.py`](data.py) | Downloads and cleans NeurIPS 2024–2026 papers |
| [`benchmark.py`](benchmark.py) | Embedding throughput and $ per 1M embeddings on the pod |
| [`plots.py`](plots.py) | Figures, tables and the demo's score lookup |
| [`server.py`](server.py) | FastAPI endpoint + Gradio demo |
| [`publish.py`](publish.py) | Pushes the fine-tuned model to the Hugging Face Hub |
| [`common.py`](common.py) | Config, prompts, model loading, GPU-time ledger |
| [`results/`](results) | Raw results per run, ledger, tables |
| [`docs/plots/`](docs/plots) | Figures |
| [`docs/architecture.svg`](docs/architecture.svg) | Block diagram |

## Notes and limits

- **One domain, one task.** Title → abstract on NeurIPS papers is clean
  and label-free, and nearly saturated at full size (0.96+). The
  interesting range is the small sizes. NanoBEIR is the general check.
- **Same recipe for both losses, not tuned:** 3 epochs, batch 128,
  lr 2e-5, scale 20, equal loss weights across sizes (as in the paper).
- **Discarded first attempt.** The trainer's no-duplicates batch sampler
  gave identical batches for every seed, so the three seeds agreed to four
  decimals. We now shuffle the pairs with each run's seed
  ([`train.py`](train.py)) and reran everything. The first attempt's
  results are kept in [`results/discarded/`](results/discarded) and its GPU
  time is in the ledger.
- **Adaptive retrieval** needs the full 768-number vectors for the 100
  candidates. The bytes quoted are for the first-pass index; the full
  vectors can live on disk.
- **Index sizes are computed**, not measured with a vector database. The
  demo searches 14,967 papers by brute force on the GPU.
- **2026 papers have no abstracts** in the public NeurIPS feed, so the demo
  indexes their titles and topics; 2025 papers are indexed with abstracts.
- **Published model:**
  [Similoluwa/embeddinggemma-300m-matryoshka-neurips](https://huggingface.co/Similoluwa/embeddinggemma-300m-matryoshka-neurips)
  (seed 0, Gemma licence).

## Citation

```bibtex
@inproceedings{kusupati2022matryoshka,
  title     = {Matryoshka Representation Learning},
  author    = {Kusupati, Aditya and Bhatt, Gantavya and Rege, Aniket and
               Wallingford, Matthew and Sinha, Aditya and Ramanujan, Vivek and
               Howard-Snyder, William and Chen, Kaifeng and Kakade, Sham and
               Jain, Prateek and Farhadi, Ali},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}
```

## Licence

- Code: MIT.
- Fine-tuned weights derive from EmbeddingGemma and are subject to the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- Paper metadata comes from the public NeurIPS virtual site.
