"""Paired bootstrap over questions for the F1 difference between two configurations.

Same 1,000 questions, so resample questions (not predictions) and report the 95% interval of the
difference. Honest way to ask "is this ablation delta bigger than question-sampling noise?"
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.score import f1_score  # noqa: E402


def load(p: Path) -> dict[str, dict]:
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    A, B = load(Path(a.a)), load(Path(a.b))
    qids = sorted(set(A) & set(B))
    fa = [f1_score(A[q]["answer"], A[q]["gold_answer"]) for q in qids]
    fb = [f1_score(B[q]["answer"], B[q]["gold_answer"]) for q in qids]
    diffs = [y - x for x, y in zip(fa, fb)]

    rng = random.Random(a.seed)
    boot = []
    for _ in range(a.n):
        idx = [rng.randrange(len(diffs)) for _ in range(len(diffs))]
        boot.append(sum(diffs[i] for i in idx) / len(idx))
    boot.sort()
    lo, hi = boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]

    print(json.dumps({
        "n_questions": len(qids),
        "f1_a": round(sum(fa) / len(fa), 4),
        "f1_b": round(sum(fb) / len(fb), 4),
        "delta": round(sum(diffs) / len(diffs), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "significant_at_95": bool(lo > 0 or hi < 0),
    }, indent=2))


if __name__ == "__main__":
    main()
