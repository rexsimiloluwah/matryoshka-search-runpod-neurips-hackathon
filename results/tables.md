### nDCG@10 by embedding size (float32, flat search)

| Size | EmbeddingGemma (no fine-tune) | Standard fine-tune | Matryoshka fine-tune |
|---|---|---|---|
| 768 | 0.964 | 0.974 ± 0.002 | 0.968 ± 0.001 |
| 512 | 0.960 | 0.973 ± 0.001 | 0.966 ± 0.001 |
| 256 | 0.948 | 0.967 ± 0.002 | 0.962 ± 0.001 |
| 128 | 0.915 | 0.957 ± 0.002 | 0.953 ± 0.001 |
| 64 | 0.790 | 0.921 ± 0.001 | 0.931 ± 0.002 |
| 32 | 0.410 | 0.790 ± 0.002 | 0.866 ± 0.001 |

### Size × precision (nDCG@10)

| Size | Bytes (f32 / int8 / bin) | Standard f32 | Matryoshka f32 | Standard int8 | Matryoshka int8 | Standard binary | Matryoshka binary |
|---|---|---|---|---|---|---|---|
| 768 | 3072 / 768 / 96 | 0.974 ± 0.002 | 0.968 ± 0.001 | 0.974 ± 0.002 | 0.967 ± 0.001 | 0.967 ± 0.001 | 0.960 ± 0.001 |
| 512 | 2048 / 512 / 64 | 0.973 ± 0.001 | 0.966 ± 0.001 | 0.972 ± 0.002 | 0.965 ± 0.001 | 0.961 ± 0.002 | 0.954 ± 0.001 |
| 256 | 1024 / 256 / 32 | 0.967 ± 0.002 | 0.962 ± 0.001 | 0.965 ± 0.001 | 0.961 ± 0.000 | 0.935 ± 0.001 | 0.934 ± 0.000 |
| 128 | 512 / 128 / 16 | 0.957 ± 0.002 | 0.953 ± 0.001 | 0.953 ± 0.002 | 0.951 ± 0.001 | 0.865 ± 0.002 | 0.881 ± 0.001 |
| 64 | 256 / 64 / 8 | 0.921 ± 0.001 | 0.931 ± 0.002 | 0.911 ± 0.003 | 0.925 ± 0.002 | 0.667 ± 0.003 | 0.744 ± 0.004 |
| 32 | 128 / 32 / 4 | 0.790 ± 0.002 | 0.866 ± 0.001 | 0.768 ± 0.009 | 0.854 ± 0.001 | 0.339 ± 0.005 | 0.471 ± 0.005 |

### Adaptive retrieval (shortlist 100, re-rank at 768)

| First pass | Standard: flat → adaptive | Matryoshka: flat → adaptive |
|---|---|---|
| 32 × float32 | 0.790 ± 0.002 → 0.947 ± 0.000 | 0.866 ± 0.001 → 0.960 ± 0.002 |
| 64 × float32 | 0.921 ± 0.001 → 0.972 ± 0.002 | 0.931 ± 0.002 → 0.967 ± 0.002 |
| 128 × float32 | 0.957 ± 0.002 → 0.974 ± 0.002 | 0.953 ± 0.001 → 0.968 ± 0.001 |
| 32 × binary | 0.339 ± 0.005 → 0.752 ± 0.005 | 0.471 ± 0.005 → 0.847 ± 0.003 |
| 64 × binary | 0.667 ± 0.003 → 0.921 ± 0.002 | 0.744 ± 0.004 → 0.938 ± 0.002 |
| 128 × binary | 0.865 ± 0.002 → 0.966 ± 0.001 | 0.881 ± 0.001 → 0.962 ± 0.002 |

### Recall@1: the right paper is the first result

| Model | 768 | 128 | 64 | 32 |
|---|---|---|---|---|
| EmbeddingGemma (no fine-tune) | 93.5% | 86.5% | 70.4% | 29.5% |
| Standard fine-tune | 95.3% | 92.7% | 87.7% | 70.8% |
| Matryoshka fine-tune | 94.3% | 92.1% | 89.0% | 79.9% |

### NanoBEIR nDCG@10 (SciFact, SCIDOCS, NFCorpus; seed 0)

| Model | 768 | 256 | 128 | 64 | 32 |
|---|---|---|---|---|---|
| EmbeddingGemma (no fine-tune) | 0.553 | 0.543 | 0.488 | 0.435 | 0.266 |
| Standard fine-tune | 0.516 | 0.506 | 0.474 | 0.406 | 0.299 |
| Matryoshka fine-tune | 0.505 | 0.487 | 0.441 | 0.402 | 0.318 |

### GPU time (NVIDIA H100 80GB HBM3, $4.39/hr)

| Stage | Time | GPU-hours | Cost |
|---|---|---|---|
| download papers | 1.0 min | 0.016 | $0.07 |
| evaluate (7 models) | 5.6 min | 0.093 | $0.41 |
| first attempt, discarded (seeds gave identical batches) | 11.7 min | 0.195 | $0.86 |
| throughput benchmark | 0.1 min | 0.002 | $0.01 |
| train (6 runs) | 8.1 min | 0.135 | $0.59 |
| **Total** | **26.5 min** | **0.442** | **$1.94** |

### Embedding throughput and cost on Runpod

| GPU | Documents/s | Queries/s | $ per 1M documents | $ per 1M queries |
|---|---|---|---|---|
| NVIDIA H100 80GB HBM3 | 1,045 (avg 260 tokens) | 5,518 | $1.167 | $0.221 |
