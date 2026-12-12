#!/usr/bin/env bash
# Project 2 deps, installed into the existing torch env with transformers pinned so Project 1's
# eval environment is not upgraded underneath us.
set -uo pipefail
export PATH="/root/.local/bin:${PATH}"
MIRROR=https://mirrors.aliyun.com/pypi/simple
PY=${PY:-python3}

uv pip install --python "$PY" --index-url "$MIRROR" \
  sentence-transformers faiss-cpu rank_bm25 langgraph openai tqdm "transformers==4.57.1" 2>&1 | tail -6

"$PY" -c "import sentence_transformers, faiss, rank_bm25, langgraph, openai, transformers; \
print('st', sentence_transformers.__version__, '| faiss ok | langgraph', langgraph.__version__, \
'| transformers', transformers.__version__)"
echo "RAG_ENV_DONE"
