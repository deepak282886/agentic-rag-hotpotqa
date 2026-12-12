# Agentic RAG with citations on HotpotQA

A multi-hop retrieval pipeline (plan → hybrid retrieve → cross-encoder rerank → read → verify → answer with
citations) measured against naive RAG on a fixed HotpotQA sample, with every component ablated on the same
1,000 questions.

**Corpus caveat, stated up front:** the retriever searches the union of paragraphs belonging to the sampled
questions (the distractor setting) — 9,735 paragraphs, not all of Wikipedia. This is **much easier** than
open-domain retrieval, and none of these numbers are comparable to open-domain HotpotQA results.

**Headline, plainly:** the agentic stack gains **+3.8 F1 points over naive RAG** (39.6 → 43.4, paired
bootstrap 95% CI [+1.4, +6.2]) — and that is **far below the original targets** (EM 55+, citation precision 85%+,
unsupported claims under 10%). Measured here: EM 32.4, per-answer citation correctness 54%, unsupported claims
53.5% by the model verifier and 75% by my own reading of 100 answers. The targets assume a larger generator;
they were missed, and the reasons are under "What failed".

## Setup

| | |
|---|---|
| Benchmark | HotpotQA dev, distractor setting, first 1,000 after a seed-42 shuffle |
| Corpus | 9,735 paragraphs → 9,762 chunks (≤512 tokens, packed within one article) |
| Embeddings | `BAAI/bge-small-en-v1.5` + FAISS `IndexFlatIP` (cosine), 9,762 vectors |
| Sparse | BM25 over `title + text` (title included deliberately — see "What failed") |
| Reranker | `BAAI/bge-reranker-base` cross-encoder, top-20 → 5 |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` on vLLM 0.8.5 (`--max-model-len 4096`, port 8001) |
| Orchestration | LangGraph `StateGraph`: plan → retrieve → rerank → read → verify → answer, one conditional verify→retrieve edge |
| Hardware | RTX 4060 Laptop 8 GB, WSL2 Ubuntu 24.04 |

The first choice, `Qwen2.5-3B-Instruct`, **does not fit**: at fp16 its 6.2 GB of weights leave no room
for KV-cache blocks on an 8 GB card (vLLM: *"No available memory for the cache blocks"*). The 1.5B fallback the
brief allows was used. That is a capacity limit, not a tuning choice, and it is the main reason answer quality is
low.

## Ablation — same 1,000 questions, same prompt per generator

| # | Configuration | Generator | EM | F1 | SP recall | Citation precision* | Unsupported claims† | Cite rate‡ |
|---|---|---|---|---|---|---|---|---|
| 1 | Closed book (no retrieval) | 1.5B | 0.056 | 0.086 | — | — | — | — |
| 2 | Naive RAG (dense, 512-token chunks, top-5) | 1.5B | 0.291 | 0.396 | 0.852 | 0.850 | — | 0.66 |
| 3 | + hybrid (dense + BM25, RRF) | 1.5B | 0.268 | 0.364 | 0.795 | 0.829 | — | — |
| 4 | + reranker (bge-reranker-base) | 1.5B | 0.306 | 0.410 | 0.907 | 0.884 | — | — |
| 5 | + query decomposition & iterative retrieval | 1.5B | 0.292 | 0.398 | 0.890 | 0.885 | — | — |
| 6 | + claim verification | 1.5B | **0.324** | **0.434** | **0.910** | 0.885 | 0.535 | 0.66 |
| 7 | Same config, 3B AWQ + citation-first prompt | 3B | 0.286 | 0.396 | 0.894 | 0.809 | **0.186** | **1.00** |

\* Citation precision as usually computed: share of *cited passages* whose article is a gold supporting
article. **Read the manual table below before believing it.**
† The model verifier's own judgement that the justification sentence is backed by the cited passages.
‡ Share of answers that cite anything at all.

### The 3B re-run, and what it actually changed

Row 7 swaps **two things at once** — the generator (1.5B → 3B AWQ) and the prompt (v1 → v2, which forbids
answering without a citation). So it cannot be read as "the bigger model is worse". What it does show is a
clean trade-off, and it is the more useful result:

| | 1.5B, v1 prompt | 3B AWQ, v2 prompt |
|---|---|---|
| Answers that cite anything | 66% | **100%** |
| Answers citing a gold article | 59.8% | **81.1%** |
| Unsupported claims (verifier) | 53.5% | **18.6%** |
| Abstentions | 27.7% | **10.5%** |
| Answer F1 | **43.4** | 39.6 |
| Manual: answer correct + cited | 25/100 | **37/100** |
| Manual: cited a gold article | 54/100 | **78/100** |

Paired bootstrap on F1, row 6 → row 7: **−3.81, 95% CI [−6.83, −0.66]** — the accuracy drop is real, not noise.

**The prompt also broke something.** Forcing a citation on every answer made the model emit the passage
*index* as the answer in **109 of 1,000 cases (10.9%)** — `ANSWER: 1 [3]` instead of the entity. Twelve of the
100 audited answers are exactly that. That single failure mode accounts for a large part of the F1 drop and is
the first thing to fix in a next iteration (a parser guard, or a prompt that shows the answer before the index
with a distinct separator).

The honest summary: **the citation fix worked, the accuracy did not improve, and the two are entangled.**
Isolating them needs two more runs (1.5B + v2 prompt, and 3B + v1 prompt); they were not run in this block.


Supporting-fact precision is low by construction: a 512-token chunk covers several sentences while HotpotQA
labels two, so a retrieved chunk almost always includes sentences that are not gold. **Recall is the meaningful
column** (whether the gold sentences were retrievable at all); the precision column is not comparable to
paragraph-level retrieval papers.

### Paired bootstrap over the 1,000 questions (F1 difference, 95% CI)

| Comparison | Δ F1 | 95% CI | Significant |
|---|---|---|---|
| naive → hybrid | **−3.2** | [−5.5, −0.9] | **yes, hybrid is worse** |
| naive → hybrid + rerank | +1.4 | [−0.9, +3.6] | no |
| naive → agentic + verify | **+3.8** | [+1.4, +6.2] | **yes** |
| hybrid + rerank → agentic + verify | **+2.4** | [+0.9, +4.0] | **yes** |

## Citation and grounding check — 100 answers read by hand

All 100 sampled answers were read against their question, their cited articles and the gold supporting
articles. The sample itself is **not committed** (it contains HotpotQA question text, which this repo does not
redistribute); regenerate it with `python scripts/citation_check.py --preds results/preds_agentic_verify.jsonl`.
My labels are in `results/manual_citation_labels.json` and `results/manual_citation_labels_3b.json`.

| Measure | Value |
|---|---|
| Sample answers that cite anything at all | 60 / 100 |
| All 1,000 answers that cite anything at all | 660 / 1,000 (66%) |
| Cited article is a gold supporting article (per answer, manual) | **54 / 100 = 54%** |
| Answer correct **and** citation correct (manual) | **25 / 100 = 25%** |
| Automatic "citation precision" (per citation, only over answers that cite) | 88.5% |
| Unsupported claims, model verifier (all 1,000) | 53.5% |
| Unsupported claims, my reading (100) | 75 / 100 |

The 88.5% and the 54% answer different questions, and the gap is the finding: the automatic number counts only
answers that cited something (66% of them) and scores per citation rather than per answer. **A third of answers
cite nothing, and only about half of the sampled answers cite a supporting article.** Reporting just 88.5%
would be misleading, so both are here.

## Error analysis — 30 failures from `agentic_verify` (676 failures of 1,000)

| Cause | Count | What it looks like |
|---|---|---|
| Retrieval miss | 15 | Neither gold article reached the cited set; usually a bridge question whose second-hop entity never appears in the top-5 |
| Reading failure | 9 | Gold article retrieved and cited, wrong answer extracted — dates, titles and comparison questions dominate |
| Abstained | 6 | Model answered `unknown` even though the gold article was cited |

Full table with all 30 questions: `results/error_analysis.md`. `f1_by_type` for the winning row: bridge 0.433,
comparison 0.313 — bridge questions are easier once retrieval works; comparison questions fail at the final
comparison step.

## The demo

`app.py` is a Gradio app: it shows the plan, each retrieval round, the reranked passages, the verifier's
verdict, and the final answer with clickable numbered citations that expand the cited passage. It talks to the
vLLM endpoint (`RAG_LLM_URL`, default `http://127.0.0.1:8001/v1`) and runs the same `rag/` code the evaluation
runs, so the demo cannot drift from the measured pipeline. `Dockerfile` is CPU-only (retrieval is FAISS + BM25;
generation is remote) and was written but **not built** in this run.

## Reproduce

```bash
python scripts/prepare_data.py      # 1,000 questions + pooled corpus (seed 42)
python scripts/build_index.py       # chunks, FAISS, BM25, reranker
bash   scripts/start_llm.sh         # vLLM generator on :8001
bash   scripts/run_all.sh           # all six configurations (~2.5 h on the 4060)
python scripts/score.py results/preds_*.jsonl --out results/scores.json
python scripts/bootstrap.py --a results/preds_naive.jsonl --b results/preds_agentic_verify.jsonl
python scripts/citation_check.py    # 100-answer sample
python scripts/apply_manual_labels.py  # applies the hand labels, reports per-answer rates
python scripts/error_analysis.py    # 30 failures grouped
```

## What failed

1. **Every target.** EM 32.4 vs a 55 goal, citation correctness 54% vs 85%, unsupported claims 53.5% vs <10%.
   The generator is 1.5B because 3B does not fit; a 7B-class model is the obvious fix and cannot be tested on
   this card at fp16.
2. **Hybrid retrieval made things worse**, significantly (−3.2 F1 vs dense-only). The corpus is small and the
   questions name entities, so BM25 mostly adds near-duplicate articles that dilute the top-5 under RRF. It was
   measured twice: the first attempt indexed body text only, which was a real implementation flaw (a straw man),
   so BM25 was re-indexed over `title + text` and the row re-run. The result held.
3. **Query decomposition did not help** (row 5 is 1.2 F1 *below* row 4: 0.410 → 0.398). Extra sub-queries mostly re-retrieve
   the same articles; on a 10-paragraph-per-question corpus there is little to decompose.
4. **The verifier is not a judge.** It marks 46.5% of answers supported; my reading finds 25% both correct and
   correctly cited. A 1.5B model grading its own justification is lenient, and the 53.5% number should be read
   with that in mind.
5. **A third of answers carry no citation at all**, which the usual citation-precision metric silently excludes.

## Limitations

- Distractor-setting corpus — do not compare to open-domain numbers, and do not compare the EM here to the
  brief's targets without noting the generator.
- The 100-answer manual check has one annotator (me), with the labelling rules stated above.
- Unsupported-claim rate is model-judged for all 1,000 and human-judged for 100; the 21.5-point disagreement
  between them is the honest uncertainty on that metric.
- One greedy generation per question; no variance estimate on the generator itself.
