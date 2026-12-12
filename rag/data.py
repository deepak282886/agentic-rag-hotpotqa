"""Corpus, chunking and indexes for the HotpotQA agentic-RAG project.

Corpus = the union of every paragraph attached to the 1,000 sampled dev questions (distractor setting).
That is much easier than open-domain Wikipedia retrieval and the README says so.

Chunking: greedy packing of consecutive paragraphs from the SAME article into chunks of <= 512 tokens.
Each chunk keeps the (title, sentence_index) pairs it contains so supporting-fact scoring stays exact.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MAX_TOKENS = 512


def load_questions(n: int | None = None) -> list[dict]:
    with (DATA / "questions_1000.jsonl").open(encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    return qs[:n] if n else qs


def load_corpus() -> list[dict]:
    with (DATA / "corpus.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def approx_tokens(text: str) -> int:
    """~1.3 tokens per whitespace word for English; only used for packing decisions."""
    return int(len(text.split()) * 1.3)


@dataclass
class Chunk:
    chunk_id: int
    title: str
    text: str
    spans: list[tuple[str, int]] = field(default_factory=list)   # (title, sentence index)


def build_chunks(corpus: list[dict], max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    chunks: list[Chunk] = []
    cid = 0
    for art in corpus:
        title = art["title"]
        sents = _sentences(art["text"])
        buf: list[str] = []
        spans: list[tuple[str, int]] = []
        used = 0
        for i, s in enumerate(sents):
            t = approx_tokens(s)
            if buf and used + t > max_tokens:
                chunks.append(Chunk(cid, title, " ".join(buf), spans))
                cid += 1
                buf, spans, used = [], [], 0
            buf.append(s)
            spans.append((title, i))
            used += t
        if buf:
            chunks.append(Chunk(cid, title, " ".join(buf), spans))
            cid += 1
    return chunks


def save_chunks(chunks: list[Chunk]) -> None:
    with (DATA / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"chunk_id": c.chunk_id, "title": c.title, "text": c.text,
                                "spans": c.spans}, ensure_ascii=False) + "\n")


def load_chunks() -> list[Chunk]:
    with (DATA / "chunks.jsonl").open(encoding="utf-8") as f:
        return [Chunk(d["chunk_id"], d["title"], d["text"], [tuple(x) for x in d["spans"]])
                for d in (json.loads(l) for l in f)]


if __name__ == "__main__":
    cs = build_chunks(load_corpus())
    save_chunks(cs)
    lens = [approx_tokens(c.text) for c in cs]
    print(json.dumps({"chunks": len(cs), "mean_tokens": round(sum(lens) / len(lens), 1),
                      "max_tokens": max(lens), "titles": len({c.title for c in cs})}, indent=2))
