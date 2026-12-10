#!/usr/bin/env bash
# The whole study: data, baseline, 2 losses x 3 seeds, throughput, plots.
# Seed 0 runs first and is saved, so the demo can start early.
set -euo pipefail
cd "$(dirname "$0")/.."
# Hugging Face token and model cache live on the persistent volume
export HF_HOME="${HF_HOME:-/workspace/hf}"
mkdir -p logs

python data.py
python evaluate.py --name base

for seed in 0 1 2; do
  for mode in matryoshka standard; do
    extra=""
    if [ "$seed" = 0 ]; then extra="--save --nanobeir"; fi
    python train.py --mode "$mode" --seed "$seed" $extra
  done
done

python benchmark.py
python plots.py
echo "ALL EXPERIMENTS DONE"
