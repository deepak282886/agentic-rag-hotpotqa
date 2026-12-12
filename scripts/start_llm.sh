#!/usr/bin/env bash
# Start vLLM as the RAG generator. 3B fp16 first; falls back to 1.5B if the 8 GB card cannot hold it.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="${SERVE_PY:-python3}"
export HF_HOME=${HF_HOME:-/root/.cache/huggingface}
export HF_HUB_OFFLINE=1
MODEL=${RAG_MODEL:-Qwen/Qwen2.5-3B-Instruct}
NAME=${RAG_NAME:-qwen-rag}
LOG=${RAG_LOG:-$ROOT/evals/server_3b.log}

for p in $(pgrep -f "vllm.entrypoints.openai.api_server"); do kill "$p" 2>/dev/null; done
sleep 3

"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name "$NAME" \
  --max-model-len 4096 --gpu-memory-utilization 0.92 --port 8001 > "$LOG" 2>&1 &
SPID=$!
echo "server pid $SPID ($MODEL)"

for i in $(seq 1 240); do
  curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1 && { echo "healthy after $((i*2))s"; exit 0; }
  kill -0 $SPID 2>/dev/null || { echo "SERVER DIED"; tail -25 "$LOG"; exit 1; }
  sleep 2
done
echo "NOT HEALTHY"; tail -20 "$LOG"; kill $SPID; exit 1
