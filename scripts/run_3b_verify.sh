#!/usr/bin/env bash
set -uo pipefail
ROOT=<repo>
PY=<portfolio-venv>/bin/python
cd "$ROOT"
"$PY" scripts/run_eval.py --config agentic_verify --n 1000 --workers 8 \
  --out "$ROOT/results/preds_3b_agentic_verify.jsonl"
echo DONE_3B_VERIFY
