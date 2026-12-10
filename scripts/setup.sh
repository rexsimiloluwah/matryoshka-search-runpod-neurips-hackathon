#!/usr/bin/env bash
# Install the Python packages on a Runpod PyTorch pod (torch is already there)
set -euo pipefail
cd "$(dirname "$0")/.."
# Hugging Face token and model cache live on the persistent volume
export HF_HOME="${HF_HOME:-/workspace/hf}"

# Runpod images install torch system-wide; add to it (PEP 668 opt-in)
export PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q -r requirements.txt
python -c "import torch, transformers, sentence_transformers as st; \
print('torch', torch.__version__, '| transformers', transformers.__version__, \
'| sentence-transformers', st.__version__, '| GPU', torch.cuda.get_device_name(0))"
