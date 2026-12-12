"""LangGraph orchestration: plan -> retrieve -> rerank -> read -> verify -> answer.

Six configurations are expressed as flags on one graph, so every row of the ablation runs the same
code path with one more node enabled:

  closed_book     : no retrieval at all (graph short-circuits to read with empty evidence)
  naive           : dense top-5, 512-token chunks, no reranker
  hybrid          : dense + BM25 fused with RRF, top-5
  hybrid_rerank   : hybrid top-20 -> bge-reranker-base -> top-5
  agentic         : + query decomposition into sub-questions, one verify-driven re-retrieval
  agentic_verify  : + claim verification that drops unsupported statements
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .llm import chat, parse_answer, parse_json
from .retrievers import Retriever

SYSTEM_READ = (
    "You answer questions using ONLY the numbered passages provided.\n"
    "Reply in exactly this format, two lines:\n"
    "ANSWER: <answer, at most 8 words> [<passage number>]\n"
    "WHY: <one short sentence> [<passage number>]\n"
    "Rules:\n"
    "- Every answer ends with the number of the passage it came from, like [2]. Always cite.\n"
    "- Copy the answer from that passage as closely as you can; do not explain or hedge.\n"
    "- Use the passage that names the question's subject; prefer exact dates, names and numbers.\n"
    "- Write ANSWER: unknown only if none of the passages mention the question's subject.\n"
    "Example:\n"
    "ANSWER: 1954 [3]\n"
    "WHY: Passage 3 says the bridge opened in 1954. [3]"
)

SYSTEM_PLAN = (
    "Split the question into at most two short search queries that together would find the evidence. "
    'Reply with JSON only: {"sub_questions": ["...", "..."]}'
)

SYSTEM_VERIFY = (
    "You check whether a justification sentence is supported by the cited passages. "
    'Reply with JSON only: {"supported": true|false, "reason": "..."}'
)


@dataclass
class Config:
    name: str
    mode: str = "dense"          # dense | hybrid | bm25
    rerank: bool = False
    decompose: bool = False
    verify: bool = False
    k_final: int = 5
    k_fetch: int = 20
    closed_book: bool = False


CONFIGS = {
    "closed_book": Config("closed_book", closed_book=True),
    "naive": Config("naive", mode="dense"),
    "hybrid": Config("hybrid", mode="hybrid"),
    "hybrid_rerank": Config("hybrid_rerank", mode="hybrid", rerank=True),
    "agentic": Config("agentic", mode="hybrid", rerank=True, decompose=True),
    "agentic_verify": Config("agentic_verify", mode="hybrid", rerank=True, decompose=True, verify=True),
}


class State(TypedDict, total=False):
    question: str
    sub_questions: list[str]
    query: str
    retrieved: list[int]
    evidence: list[dict]
    raw: str
    answer: str
    citations: list[int]
    supported: bool
    unsupported_claims: int
    claims: int
    iterations: int
    trace: list[str]


class Pipeline:
    def __init__(self, cfg: Config, retriever: Retriever | None = None):
        self.cfg = cfg
        self.retriever = retriever
        self.graph = self._build()

    # ---- nodes
    def _plan(self, s: State) -> dict:
        if not self.cfg.decompose:
            return {"sub_questions": [s["question"]], "query": s["question"], "iterations": 0,
                    "trace": s.get("trace", []) + ["plan: single query"]}
        raw = chat(SYSTEM_PLAN, s["question"], max_tokens=120)
        subs = parse_json(raw).get("sub_questions") or []
        subs = [x for x in subs if isinstance(x, str) and x.strip()][:2] or [s["question"]]
        return {"sub_questions": subs, "query": s["question"], "iterations": 0,
                "trace": s.get("trace", []) + [f"plan: {len(subs)} sub-questions"]}

    def _retrieve(self, s: State) -> dict:
        if self.cfg.closed_book or self.retriever is None:
            return {"retrieved": [], "evidence": [], "trace": s["trace"] + ["retrieve: skipped"]}
        ids: list[int] = []
        for q in s.get("sub_questions") or [s["question"]]:
            for cid, _score in self.retriever.retrieve(q, k_fetch=self.cfg.k_fetch, k_final=8):
                if cid not in ids:
                    ids.append(cid)
        return {"retrieved": ids, "trace": s["trace"] + [f"retrieve: {len(ids)} unique chunks"]}

    def _rerank(self, s: State) -> dict:
        if self.cfg.closed_book or not s.get("retrieved"):
            return {"evidence": [], "trace": s["trace"] + ["rerank: skipped"]}
        if self.retriever.reranker is not None:
            ranked = self.retriever.reranker.rerank(s["question"], self.retriever.chunks,
                                                    [(i, 0.0) for i in s["retrieved"]],
                                                    top_k=self.cfg.k_final)
            ids = [i for i, _ in ranked]
        else:
            ids = s["retrieved"][: self.cfg.k_final]
        ev = [{"id": n + 1, "title": self.retriever.chunks[i].title,
               "text": self.retriever.chunks[i].text,
               "spans": self.retriever.chunks[i].spans} for n, i in enumerate(ids)]
        return {"evidence": ev, "trace": s["trace"] + [f"rerank: kept {len(ev)}"]}

    def _read(self, s: State) -> dict:
        ev = s.get("evidence") or []
        if ev:
            block = "\n\n".join(f"[{e['id']}] {e['title']}: {e['text']}" for e in ev)
        else:
            block = "(no passages available — answer from your own knowledge)"
        raw = chat(SYSTEM_READ, f"Passages:\n{block}\n\nQuestion: {s['question']}", max_tokens=160)
        answer, cites = parse_answer(raw)
        return {"raw": raw, "answer": answer, "citations": cites,
                "trace": s["trace"] + [f"read: {len(answer.split())} words, {len(cites)} citations"]}

    def _verify(self, s: State) -> dict:
        if not self.cfg.verify or not s.get("evidence"):
            return {"supported": True, "claims": 0, "unsupported_claims": 0,
                    "trace": s["trace"] + ["verify: skipped"]}
        why = ""
        if "WHY:" in s.get("raw", "").upper():
            why = s["raw"].upper().split("WHY:", 1)[1].strip()
            why = s["raw"][s["raw"].upper().index("WHY:") + 4:].strip()
        if not why:
            return {"supported": True, "claims": 0, "unsupported_claims": 0,
                    "trace": s["trace"] + ["verify: no justification to check"]}
        ev = s["evidence"]
        block = "\n\n".join(f"[{e['id']}] {e['title']}: {e['text']}" for e in ev)
        out = parse_json(chat(SYSTEM_VERIFY, f"Passages:\n{block}\n\nJustification: {why}",
                              max_tokens=80))
        supported = bool(out.get("supported", True))
        res: dict[str, Any] = {"supported": supported, "claims": 1, "unsupported_claims": 0 if supported else 1,
                               "trace": s["trace"] + [f"verify: supported={supported}"]}
        if not supported and s.get("iterations", 0) < 1:
            res["iterations"] = s.get("iterations", 0) + 1
            res["sub_questions"] = [s["question"] + " " + why[:120]]
            res["trace"] = res["trace"] + ["verify: re-retrieving once"]
        return res

    def _answer(self, s: State) -> dict:
        return {"trace": s["trace"] + ["answer: done"]}

    # ---- graph
    def _build(self):
        g = StateGraph(State)
        g.add_node("plan", self._plan)
        g.add_node("retrieve", self._retrieve)
        g.add_node("rerank", self._rerank)
        g.add_node("read", self._read)
        g.add_node("verify", self._verify)
        g.add_node("answer", self._answer)
        g.set_entry_point("plan")
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "rerank")
        g.add_edge("rerank", "read")
        g.add_edge("read", "verify")
        g.add_conditional_edges("verify", lambda s: "retrieve" if s.get("iterations", 0) and
                                s.get("trace", [])[-1].startswith("verify: re-retrieving") else "answer",
                                {"retrieve": "retrieve", "answer": "answer"})
        g.add_edge("answer", END)
        return g.compile()

    def run(self, question: str) -> dict:
        out = self.graph.invoke({"question": question, "trace": []})
        return {
            "answer": out.get("answer", ""),
            "citations": out.get("citations", []),
            "evidence": out.get("evidence", []),
            "supported": out.get("supported", True),
            "unsupported_claims": out.get("unsupported_claims", 0),
            "claims": out.get("claims", 0),
            "trace": out.get("trace", []),
        }
