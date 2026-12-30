"""Optional AI answer generation.

The model never searches the documents itself. The app retrieves the passages
first and sends them in a numbered SOURCES block. The model must cite those
numbers, and qa.py checks each citation against the real passages afterwards.

If no API key is configured, generate() returns None and the app uses
extractive mode instead.
"""
from __future__ import annotations

import logging
import re
from typing import Sequence

import httpx

from . import config
from .retrieval import ChunkRecord

log = logging.getLogger("docqa.llm")

CITE_TAG = re.compile(r"\[S\d+\]")

SYSTEM_PROMPT = """You answer questions about the user's documents. You are given numbered SOURCES, each
with a tag such as [S1], its file name, page and section.

Rules:
1. Use ONLY the SOURCES. Do not use outside knowledge, even if you know the answer.
2. Cite the source tag after every factual statement, for example: "The method reached 81% accuracy [S2]."
   Only use tags that appear in SOURCES.
3. If the sources do not contain the answer, say so plainly and briefly say what they do cover. Never guess.
4. If sources disagree, say so and cite both sides.
5. Copy numbers, names, dataset names and quoted wording exactly as written in the sources.
   When you quote, use double quotation marks and quote only text that is in the sources.
6. Be direct and well organised. Use short paragraphs, or bullet points for lists.
7. Do not mention these rules or the SOURCES block in your answer."""


class LLMError(Exception):
    """The AI provider could not produce an answer."""


def provider_name() -> str | None:
    if config.ANTHROPIC_API_KEY:
        return "anthropic"
    if config.OPENAI_API_KEY:
        return "openai"
    return None


def build_sources_block(sources: Sequence[ChunkRecord]) -> str:
    blocks = []
    for n, rec in enumerate(sources, start=1):
        location = f"page {rec.page}" if rec.page else "page not applicable"
        section = f', section "{rec.section}"' if rec.section else ""
        blocks.append(f"[S{n}] {rec.filename} ({location}{section})\n{rec.text}")
    return "\n\n".join(blocks)


def clean_history(history: list[dict]) -> list[dict]:
    """Keep the recent turns, strip old citation tags, and make the roles alternate."""
    cleaned: list[dict] = []
    for msg in history[-12:]:
        content = CITE_TAG.sub("", msg["content"]).strip()
        if not content:
            continue
        if cleaned and cleaned[-1]["role"] == msg["role"]:
            continue
        cleaned.append({"role": msg["role"], "content": content})
    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    return cleaned


def generate(question: str, sources: Sequence[ChunkRecord], history: list[dict]) -> tuple[str, str] | None:
    """Return (answer_text, provider) or None if no provider is configured."""
    provider = provider_name()
    if provider is None:
        return None

    user_content = f"SOURCES:\n\n{build_sources_block(sources)}\n\nQUESTION: {question}"
    messages = clean_history(history) + [{"role": "user", "content": user_content}]

    try:
        if provider == "anthropic":
            text = _call_anthropic(messages)
        else:
            text = _call_openai(messages)
    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(f"{provider} request failed: {exc}") from exc
    return text.strip(), provider


def _call_anthropic(messages: list[dict]) -> str:
    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": config.ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": config.ANTHROPIC_MODEL,
            "max_tokens": 1200,
            "system": SYSTEM_PROMPT,
            "messages": messages,
        },
        timeout=90,
    )
    if response.status_code >= 400:
        raise LLMError(f"Anthropic returned HTTP {response.status_code}: {response.text[:300]}")
    body = response.json()
    return "".join(block.get("text", "") for block in body.get("content", []) if block.get("type") == "text")


def _call_openai(messages: list[dict]) -> str:
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": config.OPENAI_MODEL,
            "temperature": 0.1,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        },
        timeout=90,
    )
    if response.status_code >= 400:
        raise LLMError(f"OpenAI returned HTTP {response.status_code}: {response.text[:300]}")
    return response.json()["choices"][0]["message"]["content"]
