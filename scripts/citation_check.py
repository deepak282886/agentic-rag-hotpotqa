#!/usr/bin/env python
"""Build the 100-answer manual citation sample and the automatic unsupported-claim proxy.

The manual sample is a JSONL + a readable text file with, for each item: the question, the model's
answer, the passages it cited, and the gold supporting titles. A human marks each row's
`claim_supported` and `citation_correct` fields (left empty on purpose — the file is published with
those columns empty and the README explains how to fill and rescore them).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "results" / "preds_agentic_verify.jsonl"))
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.preds, encoding="utf-8")]
    rng = random.Random(a.seed)
    sample = rng.sample(rows, min(a.n, len(rows)))

    out_jsonl = ROOT / "results" / f"citation_sample_{len(sample)}.jsonl"
    out_txt = ROOT / "results" / f"citation_sample_{len(sample)}.txt"

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps({
                "qid": r["qid"], "question": r["question"], "answer": r["answer"],
                "gold_answer": r["gold_answer"], "citations": r["citations"],
                "cited_passages": [r["evidence"][i - 1] for i in r["citations"]
                                   if 0 < i <= len(r["evidence"])],
                "gold_supporting_titles": sorted({t for t, _ in r["gold_sp"]}),
                "claim_supported": None,       # human fills: true | false
                "citation_correct": None,      # human fills: true | false
            }, ensure_ascii=False) + "\n")

    with out_txt.open("w", encoding="utf-8") as f:
        f.write(f"Manual citation check — {len(sample)} answers (seed {a.seed})\n")
        f.write("For each: is the answer's claim supported by the passages it cited, and is at least one "
                "citation a genuinely supporting passage?\n\n")
        for i, r in enumerate(sample, 1):
            cites = [r["evidence"][j - 1]["title"] for j in r["citations"] if 0 < j <= len(r["evidence"])]
            gold = sorted({t for t, _ in r["gold_sp"]})
            f.write(f"[{i}] qid={r['qid']}\n  Q: {r['question']}\n  pred: {r['answer']}\n"
                    f"  gold: {r['gold_answer']}\n  cited: {cites}\n  gold titles: {gold}\n"
                    f"  claim_supported=___  citation_correct=___\n\n")

    unsup = sum(r.get("unsupported_claims", 0) for r in rows)
    claims = sum(r.get("claims", 0) for r in rows)
    cited = sum(len(r.get("citations", [])) for r in rows)
    print(json.dumps({
        "n_all": len(rows), "n_sample": len(sample),
        "auto_unsupported_claim_rate": round(unsup / claims, 4) if claims else None,
        "claims_checked": claims, "citations_total": cited,
        "sample_jsonl": str(out_jsonl), "sample_txt": str(out_txt)}, indent=2))


if __name__ == "__main__":
    main()
