"""HotpotQA scoring: official answer EM/F1 + supporting-fact EM/F1, plus citation precision.

The normalisation and supporting-fact logic follow the official `hotpot_evaluate_v1.py`
(string normalisation from SQuAD v1.1, set-based supporting-fact P/R/F1). Re-implemented here so the
scoring runs without cloning the eval repo; the formulas are unchanged.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space(remove_articles(remove_punc(s.lower())))


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gold_toks = normalize_answer(ground_truth).split()
    common = collections.Counter(pred_toks) & collections.Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def update_sp(pred_sp: list[tuple[str, int]], gold_sp: list[tuple[str, int]]) -> tuple[float, float, float]:
    pred_set, gold_set = set(map(tuple, pred_sp)), set(map(tuple, gold_sp))
    tp = len(pred_set & gold_set)
    precision = 1.0 * tp / len(pred_set) if pred_set else 0.0
    recall = 1.0 * tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def score_file(path: Path) -> dict:
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    em = f1 = sp_em = sp_p = sp_r = sp_f1 = 0.0
    cited = cited_ok = 0
    unsupported = claims = 0
    n_top5_gold = 0
    by_type: dict[str, list[float]] = collections.defaultdict(list)

    for r in rows:
        a, gold = r.get("answer", ""), r.get("gold_answer", "")
        e = exact_match(a, gold)
        em += e
        f = f1_score(a, gold)
        f1 += f
        by_type[r.get("type", "?")].append(f)

        sp = [tuple(x) for x in r.get("retrieved_sp", [])]
        gs = [tuple(x) for x in r.get("gold_sp", [])]
        p, rc, sf = update_sp(sp, gs)
        sp_p += p
        sp_r += rc
        sp_f1 += sf
        sp_em += float(set(sp) == set(gs))

        gold_titles = {t for t, _ in gs}
        ev = r.get("evidence", [])
        cites = [ev[i - 1] for i in r.get("citations", []) if 0 < i <= len(ev)]
        cited += len(cites)
        cited_ok += sum(1 for c in cites if c.get("title") in gold_titles)
        if {e["title"] for e in ev} & gold_titles:
            n_top5_gold += 1

        unsupported += r.get("unsupported_claims", 0)
        claims += r.get("claims", 0)

    n = len(rows)
    return {
        "config": rows[0].get("config", path.stem) if rows else path.stem,
        "n": n,
        "answer_em": round(em / n, 4),
        "answer_f1": round(f1 / n, 4),
        "sp_em": round(sp_em / n, 4),
        "sp_precision": round(sp_p / n, 4),
        "sp_recall": round(sp_r / n, 4),
        "sp_f1": round(sp_f1 / n, 4),
        "evidence_contains_gold_title": round(n_top5_gold / n, 4),
        "citation_precision": round(cited_ok / cited, 4) if cited else None,
        "citations_total": cited,
        "unsupported_claim_rate": round(unsupported / claims, 4) if claims else None,
        "f1_by_type": {k: round(sum(v) / len(v), 4) for k, v in by_type.items()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "results" / "scores.json"))
    a = ap.parse_args()
    out = [score_file(Path(p)) for p in a.preds]
    Path(a.out).parent.mkdir(exist_ok=True, parents=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in out:
        print(json.dumps(r))
