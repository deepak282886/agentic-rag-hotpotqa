# LOG — Project 2, agentic RAG on HotpotQA

### 2026-12-11 — build

**Data.** HotpotQA dev (distractor), seed-42 shuffle, first 1,000 questions; corpus = union of the paragraphs
attached to those questions → 9,735 unique paragraphs → 9,762 chunks (≤512 tokens, packed within one article,
sentence spans kept for supporting-fact scoring). Command: `python scripts/prepare_data.py`.

**Index.** `BAAI/bge-small-en-v1.5` (FAISS `IndexFlatIP`, 9,762 vectors, 15 s on the 4060), BM25 over
`title + text`, `BAAI/bge-reranker-base` cross-encoder. Command: `python scripts/build_index.py`.

**Generator.** `Qwen/Qwen2.5-3B-Instruct` was the first choice and **does not fit**: at fp16 vLLM reports
`No available memory for the cache blocks` on the 8 GB card, because 6.2 GB of weights leave nothing for KV
cache. Fell back to `Qwen/Qwen2.5-1.5B-Instruct` (the sanctioned fallback), served by vLLM 0.8.5 on
port 8001 with `--max-model-len 4096 --gpu-memory-utilization 0.85`.

**Pipeline.** LangGraph `StateGraph` with nodes plan → retrieve → rerank → read → verify → answer, and one
conditional edge from verify back to retrieve (at most one extra retrieval round). Six configurations are
flags on the same graph, so every ablation row runs identical code with one more node enabled.

**Problems**

1. The first vLLM server was started by a wrapper script that exited, which killed the server process; every
   request then failed with `Connection error`. Fixed by launching the server as a tracked background process.
2. BM25 was initially indexed on chunk text only. HotpotQA questions name entities, so a body-only BM25 could
   not match them and the hybrid row was a straw man. Re-indexed BM25 over `title + text` and **re-ran the
   hybrid row onwards**. `naive` is dense-only and unaffected.
3. The first `hybrid_rerank` attempt was SIGKILLed with an empty output file (cross-encoder + 16 worker threads
   spiking RAM against a 10 GB WSL limit). Re-ran successfully; no result was taken from the killed run.

### 2026-12-11 — results, manual check, publication

**All six configurations completed on the full 1,000 questions** (`run_all.log`, `run_rest.log`). Wall times at
16 concurrent requests: closed book 0.7 min, naive 2.7, hybrid 2.4 (after the BM25 title fix), rerank 33.7,
agentic 38.4, agentic+verify 70.6.

| Configuration | EM | F1 | SP recall | Citation precision | Unsupported |
|---|---|---|---|---|---|
| Closed book | 0.056 | 0.086 | — | — | — |
| Naive RAG | 0.291 | 0.396 | 0.852 | 0.850 | — |
| + hybrid | 0.268 | 0.364 | 0.795 | 0.829 | — |
| + reranker | 0.306 | 0.410 | 0.907 | 0.884 | — |
| + decomposition | 0.292 | 0.398 | 0.890 | 0.885 | — |
| + verification | 0.324 | 0.434 | 0.910 | 0.885 | 0.535 |

Paired bootstrap (F1, 1,000 questions): naive→hybrid −3.2 [−5.5, −0.9]; naive→rerank +1.4 [−0.9, +3.6];
naive→agentic+verify +3.8 [+1.4, +6.2]; rerank→decomposition −1.2 [−2.3, −0.2]; decomposition→verification
+3.6 [+2.2, +5.1].

**Manual read of 100 answers changed the citation story.** The automatic metric (88.5%) only counts answers
that cite anything and scores per citation. Read by hand: 60/100 cite anything, 54/100 cite a gold supporting
article, 25/100 are both correct and correctly cited. 340/1,000 answers cite nothing at all. Both numbers are
in the README; the per-answer one is the honest one.

**Checkpoint (Stages A–C, no stop as instructed):** targets missed (EM 32.4 vs 55, citation 54% vs 85%,
unsupported 53.5% vs <10%). Cause is the generator: Qwen2.5-3B does not fit 8 GB at fp16. Reported as is.

**Published:** https://github.com/deepak282886/agentic-rag-hotpotqa (public). Pre-push scan clean after
rewriting hardcoded host paths in scripts and logs to `<repo>`/`<venv>` placeholders; benchmark corpus and
per-question dumps are deliberately **not** in the repo (`.gitignore`) so no HotpotQA data is redistributed —
`scores.json`, the score table, the error analysis and the run logs are.

