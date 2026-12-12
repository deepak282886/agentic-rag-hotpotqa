"""Gradio demo for the agentic RAG pipeline: answer + reasoning trace + clickable citations.

Needs a vLLM server on http://127.0.0.1:8001 (see scripts/start_llm.sh). Run the app with:
    python app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from rag.data import load_questions
from rag.graph import CONFIGS, Pipeline
from rag.retrievers import Retriever

ROOT = Path(__file__).resolve().parent.parent
_cfg_name = os.environ.get("RAG_CONFIG", "agentic_verify")
_pipe: Pipeline | None = None


def pipe() -> Pipeline:
    global _pipe
    if _pipe is None:
        cfg = CONFIGS[_cfg_name]
        retriever = None if cfg.closed_book else Retriever(mode=cfg.mode, rerank=cfg.rerank)
        _pipe = Pipeline(cfg, retriever)
    return _pipe


def run(question: str):
    if not question.strip():
        return "", "", ""
    res = pipe().run(question.strip())
    trace = "\n".join(f"{i+1}. {t}" for i, t in enumerate(res["trace"]))
    ev = res["evidence"]
    cited = set(res["citations"])
    lines = []
    for i, e in enumerate(ev, start=1):
        mark = "**cited**" if i in cited else "not cited"
        lines.append(f"### [{i}] {e['title']}  ({mark})\n{e['text']}")
    return res["answer"], trace, "\n\n".join(lines) or "_no retrieval in this configuration_"


EXAMPLES = [q["question"] for q in load_questions(8)]

with gr.Blocks(title="Agentic RAG over HotpotQA") as demo:
    gr.Markdown(
        "# Agentic RAG on HotpotQA\n"
        "plan → hybrid retrieve (dense + BM25) → cross-encoder rerank → read → verify → answer with citations.\n\n"
        "Corpus is the pooled paragraphs from the sampled questions (distractor setting), not all of Wikipedia."
    )
    with gr.Row():
        with gr.Column(scale=3):
            q = gr.Textbox(label="Question", lines=2)
            btn = gr.Button("Answer", variant="primary")
            gr.Examples(EXAMPLES, inputs=q)
        with gr.Column(scale=4):
            ans = gr.Textbox(label="Answer", lines=2)
            with gr.Accordion("Reasoning steps", open=True):
                trace = gr.Textbox(lines=7, show_label=False)
            with gr.Accordion("Citations (click to expand)", open=True):
                ev = gr.Markdown()
    btn.click(run, inputs=q, outputs=[ans, trace, ev])
    q.submit(run, inputs=q, outputs=[ans, trace, ev])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7861")))
