#!/usr/bin/env bash
set -uo pipefail
ROOT=<repo>
PY=<portfolio-venv>/bin/python
cd "$ROOT"
for w in 32 48; do
  echo "== workers=$w"
  "$PY" scripts/run_eval.py --config agentic_verify --n 40 --workers "$w" \
    --out "/tmp/probe_${w}.jsonl" 2>&1 | grep -E 'per_question_s|minutes|Error|error' | head -3
done
