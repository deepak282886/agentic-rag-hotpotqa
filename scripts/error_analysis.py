"""Group 30 failed questions by cause and emit a markdown table for the README.

Cause labels (deterministic, from the recorded evidence, then spot-checked by hand):
  retrieval_miss      none of the gold supporting titles made it into the cited evidence
  reading_failure     gold title present, but the answer is wrong and non-empty
  abstained           the model answered "unknown"/"" while the gold title was retrievable
  comparison_logic    question type is comparison and the answer is wrong despite the gold title
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys_path_fix = True


def normalize(s: str) -> str:
    import re
    import string
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def label(r: dict) -> str:
    gold_titles = {t for t, _ in r["gold_sp"]}
    cited_titles = {r["evidence"][i - 1]["title"] for i in r["citations"] if 0 < i <= len(r["evidence"])}
    got = normalize(r.get("answer", ""))
    if not got or got == "unknown":
        return "abstained" if cited_titles & gold_titles else "retrieval_miss"
    if not (cited_titles & gold_titles):
        return "retrieval_miss"
    if r.get("type") == "comparison":
        return "comparison_logic"
    return "reading_failure"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "results" / "preds_agentic_verify.jsonl"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.preds, encoding="utf-8")]
    fails = [r for r in rows if normalize(r.get("answer", "")) != normalize(r["gold_answer"])]
    random.Random(a.seed).shuffle(fails)
    sel = fails[: a.n]

    labelled = [(label(r), r) for r in sel]
    counts = Counter(l for l, _ in labelled)

    out = ROOT / "results" / "error_analysis.md"
    with out.open("w", encoding="utf-8") as f:
        f.write(f"# Error analysis — {a.n} failures from `{Path(a.preds).stem}`\n\n")
        f.write(f"Sampled from {len(fails)} failures out of {len(rows)} questions (seed {a.seed}).\n\n")
        f.write("| cause | count |\n|---|---|\n")
        for cause, c in counts.most_common():
            f.write(f"| {cause} | {c} |\n")
        f.write("\n| # | cause | question | pred | gold | cited |\n|---|---|---|---|---|---|\n")
        for i, (cause, r) in enumerate(labelled, 1):
            cites = [r["evidence"][j - 1]["title"] for j in r["citations"] if 0 < j <= len(r["evidence"])]
            q = r["question"].replace("|", "/")[:110]
            f.write(f"| {i} | {cause} | {q} | {r['answer'][:40] or '(empty)'} | {r['gold_answer'][:40]} | "
                    f"{', '.join(cites)[:60]} |\n")
    print(json.dumps({"n": len(sel), "of_failures": len(fails), "counts": dict(counts),
                      "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
