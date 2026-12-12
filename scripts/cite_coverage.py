"""Citation coverage: how many answers cite anything, and how many cite a gold article.

This is the metric the citation-prompt fix targets. The usual 'citation precision' conditions on an
answer citing at all and hides the rest, so both are reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import normalize_answer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    a = ap.parse_args()
    out = []
    for p in a.preds:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        n = len(rows)
        cites = sum(1 for r in rows if r["citations"])
        gold = 0
        for r in rows:
            gold_titles = {t for t, _ in r["gold_sp"]}
            cited = {r["evidence"][i - 1]["title"] for i in r["citations"] if 0 < i <= len(r["evidence"])}
            gold += bool(cited & gold_titles)
        out.append({"file": Path(p).name, "n": n,
                    "answers_with_citation": cites, "cite_rate": round(cites / n, 3),
                    "answers_citing_gold": gold, "gold_cite_rate": round(gold / n, 3),
                    "mean_citations": round(sum(len(r["citations"]) for r in rows) / n, 2),
                    "abstain_rate": round(sum(1 for r in rows
                                              if normalize_answer(r["answer"]) in ("unknown", "")) / n, 3)})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
