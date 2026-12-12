#!/usr/bin/env bash
# Stage 1: re-run the two best configurations with the 3B AWQ generator (v2 citation prompt).
# Outputs are tagged so the 1.5B rows stay comparable and untouched.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}
N=${N:-1000}
W=${W:-16}

for cfg in hybrid_rerank agentic_verify; do
  echo "=== 3b_$cfg ($N questions) ==="
  "$PY" "$ROOT/scripts/run_eval.py" --config "$cfg" --n "$N" --workers "$W" \
    --out "$ROOT/results/preds_3b_$cfg.jsonl" 2>&1 | tail -4
done
echo "THREE_B_DONE"
