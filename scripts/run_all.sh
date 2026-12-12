#!/usr/bin/env bash
# Run the ablation in order, cheapest first. Each config writes results/preds_<name>.jsonl
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-${EVAL_PY:-python3}}
N=${N:-1000}
W=${W:-16}

for c in closed_book naive hybrid hybrid_rerank agentic agentic_verify; do
  echo "=== $c ($N questions) ==="
  "$PY" "$ROOT/scripts/run_eval.py" --config "$c" --n "$N" --workers "$W" \
    --out "$ROOT/results/preds_$c.jsonl" 2>&1 | tail -5
done
echo "ALL_CONFIGS_DONE"
