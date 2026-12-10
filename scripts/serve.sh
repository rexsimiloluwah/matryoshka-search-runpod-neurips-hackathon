#!/usr/bin/env bash
# Start the endpoint and demo in the background on port 7860
set -euo pipefail
cd "$(dirname "$0")/.."
# Hugging Face token and model cache live on the persistent volume
export HF_HOME="${HF_HOME:-/workspace/hf}"
mkdir -p logs

if [ -f server.pid ] && kill -0 "$(cat server.pid)" 2>/dev/null; then
  kill "$(cat server.pid)" && sleep 2
fi
PYTHONUNBUFFERED=1 nohup python server.py > logs/server.log 2>&1 &
echo $! > server.pid
echo "server pid $(cat server.pid); log: logs/server.log"
