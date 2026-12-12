"""Thin client for the vLLM OpenAI-compatible server used as the RAG generator."""
from __future__ import annotations

import json
import os
import re
import time

from openai import OpenAI

BASE_URL = os.environ.get("RAG_LLM_URL", "http://127.0.0.1:8001/v1")
MODEL = os.environ.get("RAG_LLM_MODEL", "qwen-rag")
_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=BASE_URL, api_key="EMPTY", timeout=120)
    return _client


def chat(system: str, user: str, max_tokens: int = 256, temperature: float = 0.0,
         stop: list[str] | None = None) -> str:
    for attempt in range(3):
        try:
            r = client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=max_tokens, temperature=temperature, stop=stop)
            return r.choices[0].message.content or ""
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5)


def parse_answer(raw: str) -> tuple[str, list[int]]:
    """Extract 'ANSWER: ...' and the [n] citation ids from a model response."""
    m = re.search(r"ANSWER\s*:\s*(.+)", raw, flags=re.IGNORECASE)
    answer = m.group(1).strip() if m else raw.strip().split("\n")[0].strip()
    answer = re.split(r"\s*\[", answer)[0].strip().rstrip(".")
    cites = sorted({int(x) for x in re.findall(r"\[(\d+)\]", raw)})
    return answer, cites


def parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}
