"""Build chunks + FAISS/BM25 indexes once, so every eval run reuses them."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.data import build_chunks, load_corpus, save_chunks  # noqa: E402
from rag.retrievers import Retriever  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    chunks = build_chunks(load_corpus())
    save_chunks(chunks)
    print(json.dumps({"chunks": len(chunks)}, indent=2), flush=True)
    r = Retriever(mode="hybrid", rerank=True)          # builds FAISS + BM25 + loads the reranker
    print(json.dumps({"faiss_vectors": int(r.dense.index.ntotal),
                      "chunks": len(r.chunks)}, indent=2))


if __name__ == "__main__":
    main()
