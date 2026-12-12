"""Download HotpotQA dev (distractor) and build the fixed 1,000-question sample + pooled corpus.

seed 42, first 1000 questions after a seeded shuffle of the dev set.
Corpus = union of every paragraph attached to those 1000 questions (the standard distractor setting),
which is far easier than open-domain retrieval over all of Wikipedia — stated in the README.

Outputs (gitignored, regenerable):
  data/questions_1000.jsonl   id, question, answer, type, level, supporting_facts, context titles
  data/corpus.jsonl           title, paragraphs (list of sentences), text
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 42
N = 1000


def main() -> None:
    DATA.mkdir(exist_ok=True)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    print("dev rows:", len(ds))

    idx = list(range(len(ds)))
    random.Random(SEED).shuffle(idx)
    idx = idx[:N]

    questions, corpus = [], {}
    for i in idx:
        r = ds[i]
        ctx = r["context"]
        paras = []
        for title, sentences in zip(ctx["title"], ctx["sentences"]):
            text = " ".join(sentences).strip()
            paras.append({"title": title, "text": text})
            corpus.setdefault(title, text)
        questions.append({
            "id": r["id"],
            "question": r["question"],
            "answer": r["answer"],
            "type": r["type"],
            "level": r["level"],
            "supporting_facts": [[t, s] for t, s in zip(r["supporting_facts"]["title"],
                                                        r["supporting_facts"]["sent_id"])],
            "titles": [p["title"] for p in paras],
            "paragraphs": paras,
        })

    with (DATA / "questions_1000.jsonl").open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    with (DATA / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for title, text in sorted(corpus.items()):
            f.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")

    n_paras = sum(len(q["paragraphs"]) for q in questions) / len(questions)
    print(json.dumps({"questions": len(questions), "unique_paragraphs": len(corpus),
                      "avg_paragraphs_per_question": round(n_paras, 1),
                      "seed": SEED}, indent=2))


if __name__ == "__main__":
    main()
