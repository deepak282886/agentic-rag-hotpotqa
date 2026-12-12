"""Apply the human labels from reading the 100-answer sample, and report per-answer citation stats.

Labels were assigned by reading each row (question, predicted answer, gold answer, cited article titles,
gold supporting titles) and applying these rules, stated in the README:
  citation_correct : at least one cited passage belongs to a gold supporting article
  claim_supported  : the final answer is substantively correct AND citation_correct
This second criterion is stricter than the model verifier's, which only asks whether the justification
sentence is backed by the cited passages.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "results" / "citation_sample_100.jsonl"

# index 1..100 -> (claim_supported, citation_correct); "-" rows cited nothing at all
LABELS = {
    1: (0, 0), 2: (0, 0), 3: (1, 1), 4: (0, 0), 5: (0, 0), 6: (0, 0), 7: (0, 0), 8: (1, 1),
    9: (1, 1), 10: (0, 1), 11: (0, 1), 12: (1, 1), 13: (0, 0), 14: (1, 1), 15: (1, 1),
    16: (0, 0), 17: (0, 1), 18: (0, 1), 19: (0, 1), 20: (0, 1), 21: (0, 0), 22: (1, 1),
    23: (0, 0), 24: (0, 0), 25: (1, 1), 26: (1, 1), 27: (0, 1), 28: (0, 0), 29: (0, 0),
    30: (0, 0), 31: (0, 1), 32: (0, 1), 33: (1, 1), 34: (0, 1), 35: (1, 1), 36: (0, 0),
    37: (0, 0), 38: (0, 1), 39: (0, 0), 40: (0, 1), 41: (0, 0), 42: (1, 1), 43: (0, 0),
    44: (1, 1), 45: (0, 0), 46: (0, 1), 47: (0, 1), 48: (0, 0), 49: (0, 0), 50: (0, 1),
    51: (1, 1), 52: (0, 0), 53: (0, 1), 54: (0, 1), 55: (1, 1), 56: (1, 1), 57: (1, 1),
    58: (1, 1), 59: (0, 1), 60: (0, 0), 61: (1, 1), 62: (0, 0), 63: (0, 0), 64: (1, 1),
    65: (0, 0), 66: (0, 0), 67: (0, 0), 68: (1, 1), 69: (0, 1), 70: (0, 0), 71: (0, 1),
    72: (0, 0), 73: (1, 1), 74: (0, 0), 75: (0, 0), 76: (0, 0), 77: (0, 0), 78: (0, 0),
    79: (0, 0), 80: (0, 0), 81: (0, 1), 82: (0, 1), 83: (0, 0), 84: (0, 1), 85: (0, 0),
    86: (0, 0), 87: (1, 1), 88: (0, 0), 89: (0, 1), 90: (0, 1), 91: (0, 1), 92: (0, 0),
    93: (0, 0), 94: (0, 1), 95: (0, 1), 96: (0, 0), 97: (0, 1), 98: (1, 1), 99: (0, 0),
    100: (1, 1),
}


def main() -> None:
    rows = [json.loads(l) for l in SAMPLE.open(encoding="utf-8")]
    for i, r in enumerate(rows, 1):
        sup, cit = LABELS[i]
        r["claim_supported"] = bool(sup)
        r["citation_correct"] = bool(cit)
    SAMPLE.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    n = len(rows)
    sup = sum(1 for r in rows if r["claim_supported"])
    cit = sum(1 for r in rows if r["citation_correct"])
    any_cite = sum(1 for r in rows if r["cited_passages"])

    # population-level: how many of the 1,000 answers cite anything at all?
    allrows = [json.loads(l) for l in (ROOT / "results" / "preds_agentic_verify.jsonl").open(encoding="utf-8")]
    pop_any = sum(1 for r in allrows if r["citations"])
    out = {
        "manual_n": n,
        "manual_claim_supported": sup,
        "manual_claim_supported_rate": round(sup / n, 3),
        "manual_citation_correct": cit,
        "manual_citation_correct_rate": round(cit / n, 3),
        "manual_sample_cites_anything": any_cite,
        "population_answers_with_a_citation": pop_any,
        "population_answers_with_a_citation_rate": round(pop_any / len(allrows), 3),
    }
    (ROOT / "results" / "manual_citation_labels.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
