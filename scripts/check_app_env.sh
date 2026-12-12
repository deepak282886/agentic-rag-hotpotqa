#!/usr/bin/env bash
PY=${PY:-python3}
for v in "$(dirname "$PY")/.."; do
  echo "== $v"
  "$v"/bin/python - <<'PY'
import importlib
for m in ["gradio", "faiss", "langgraph", "rank_bm25", "sentence_transformers", "openai"]:
    try:
        importlib.import_module(m)
        print("  ok", m)
    except Exception:
        print("  MISSING", m)
PY
done
