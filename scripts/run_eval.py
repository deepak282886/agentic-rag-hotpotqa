"""Run one RAG configuration over the fixed 1,000-question sample and write predictions.

    python scripts/run_eval.py --config naive --n 1000 --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from rag.data import load_questions
from rag.graph import CONFIGS, Pipeline
from rag.retrievers import Retriever

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = CONFIGS[a.config]
    qs = load_questions(a.n)
    retriever = None if cfg.closed_book else Retriever(mode=cfg.mode, rerank=cfg.rerank)
    pipe = Pipeline(cfg, retriever)

    out = Path(a.out or ROOT / "results" / f"preds_{a.config}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    done = 0
    with out.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        def work(q):
            try:
                res = pipe.run(q["question"])
            except Exception as e:  # noqa: BLE001
                res = {"answer": "", "citations": [], "evidence": [], "supported": False,
                       "unsupported_claims": 0, "claims": 0, "trace": [f"error: {e}"]}
            # evidence chunks already carry their (title, sentence) spans
            sp = []
            for ev in res["evidence"]:
                sp.extend([tuple(x) for x in ev.get("spans", [])])
            rec = {
                "qid": q["id"], "question": q["question"], "type": q["type"], "level": q["level"],
                "gold_answer": q["answer"], "gold_sp": q["supporting_facts"],
                "config": a.config,
                "answer": res["answer"], "citations": res["citations"],
                "evidence": res["evidence"], "retrieved_sp": sp,
                "supported": res["supported"], "unsupported_claims": res["unsupported_claims"],
                "claims": res["claims"], "trace": res["trace"],
            }
            return rec

        futs = [ex.submit(work, q) for q in qs]
        for fu in tqdm(futs, total=len(futs)):
            f.write(json.dumps(fu.result(), ensure_ascii=False) + "\n")
            done += 1

    dt = time.time() - t0
    print(json.dumps({"config": a.config, "n": done, "minutes": round(dt / 60, 1),
                      "per_question_s": round(dt / done, 2), "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
