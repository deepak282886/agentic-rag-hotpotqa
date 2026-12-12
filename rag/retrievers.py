"""Retrievers: dense (bge-small + FAISS), BM25, hybrid fusion, and a cross-encoder reranker."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .data import Chunk, load_chunks

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EMB_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"


class DenseIndex:
    def __init__(self, chunks: list[Chunk], model_name: str = EMB_MODEL):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        idx = DATA / "faiss.index"
        emb = DATA / "emb.npy"
        if idx.exists() and emb.exists():
            self.index = faiss.read_index(str(idx))
            self.emb = np.load(emb)
        else:
            texts = [c.text for c in chunks]
            self.emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                         show_progress_bar=True, convert_to_numpy=True)
            self.index = faiss.IndexFlatIP(self.emb.shape[1])
            self.index.add(self.emb.astype("float32"))
            faiss.write_index(self.index, str(idx))
            np.save(emb, self.emb)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, ids = self.index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # include the article title: HotpotQA questions name entities, and a body-only BM25 index
        # cannot match them, which would make the hybrid row a straw man rather than a fair comparison
        self.tokens = [f"{c.title} {c.text}".lower().split() for c in chunks]
        self.bm25 = BM25Okapi(self.tokens)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(query.lower().split())
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order]


def rrf_fuse(rankings: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion over several ranked lists."""
    agg: dict[int, float] = {}
    for ranked in rankings:
        for rank, (cid, _score) in enumerate(ranked):
            agg[cid] = agg.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(agg.items(), key=lambda x: -x[1])


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[Chunk], cands: list[tuple[int, float]],
               top_k: int = 5) -> list[tuple[int, float]]:
        if not cands:
            return []
        pairs = [(query, chunks[cid].text) for cid, _ in cands]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        ranked = sorted(zip([c for c, _ in cands], scores), key=lambda x: -float(x[1]))
        return [(int(c), float(s)) for c, s in ranked[:top_k]]


class Retriever:
    """Holds all indexes once, exposes the four retrieval modes used by the ablation."""

    def __init__(self, mode: str = "hybrid", rerank: bool = False):
        self.chunks = load_chunks()
        self.mode = mode
        self.dense = None
        self.bm25 = None
        self.reranker = None
        if mode in ("dense", "hybrid"):
            self.dense = DenseIndex(self.chunks)
        if mode == "hybrid" or mode == "bm25":
            self.bm25 = BM25Index(self.chunks)
        if rerank:
            self.reranker = Reranker()

    def retrieve(self, query: str, k_fetch: int = 20, k_final: int = 5) -> list[tuple[int, float]]:
        if self.mode == "dense":
            cands = self.dense.search(query, k_fetch)
        elif self.mode == "bm25":
            cands = self.bm25.search(query, k_fetch)
        else:
            cands = rrf_fuse([self.dense.search(query, k_fetch), self.bm25.search(query, k_fetch)])
            cands = cands[:k_fetch]
        if self.reranker is not None:
            return self.reranker.rerank(query, self.chunks, cands, top_k=k_final)
        return cands[:k_final]

    def texts(self, ids: list[int]) -> list[str]:
        return [self.chunks[i].text for i in ids]
