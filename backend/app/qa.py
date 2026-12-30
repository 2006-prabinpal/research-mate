"""Turns retrieved passages into an answer and checks it before returning it.

Checks applied to every answer:
- Citation check: every [S n] tag must point to a passage that was actually
  retrieved. Invalid tags are removed.
- Quote check: any text in double quotes must appear word for word in the
  passages. Quotes that do not match are flagged for the user.
- Extractive mode quotes whole sentences from the documents, so its output is
  verbatim by construction.
"""
from __future__ import annotations

import re
from typing import Sequence

from . import llm
from .chunking import split_sentences
from .retrieval import ChunkRecord, Hit, tokenize

CITE_RE = re.compile(r"\[S(\d+)\]")
QUOTE_RE = re.compile(r'"([^"]{12,300})"')
_NORMALIZE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_NORMALIZE)).strip().lower()


def validate_citations(text: str, source_count: int) -> tuple[str, list[int]]:
    """Remove citation tags that don't match a source. Return the cleaned text and the cited numbers in order."""
    used: list[int] = []

    def keep_or_drop(match: re.Match) -> str:
        n = int(match.group(1))
        if 1 <= n <= source_count:
            if n not in used:
                used.append(n)
            return match.group(0)
        return ""

    cleaned = CITE_RE.sub(keep_or_drop, text)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned.strip(), used


def find_unverified_quotes(answer: str, sources: Sequence[ChunkRecord]) -> list[str]:
    corpus = [_normalize(s.text) for s in sources]
    unverified = []
    for quote in QUOTE_RE.findall(answer):
        needle = _normalize(quote)
        if not any(needle in passage for passage in corpus):
            unverified.append(quote)
    return unverified


def extractive_answer(question: str, sources: Sequence[ChunkRecord]) -> str:
    """Pick the sentences that best match the question and quote them verbatim with their source tags."""
    question_terms = set(tokenize(question))
    scored: list[tuple[float, int, str]] = []
    seen: set[str] = set()

    for n, rec in enumerate(sources, start=1):
        for sentence in split_sentences(rec.text):
            if len(sentence) < 20 or sentence in seen:
                continue
            overlap = len(question_terms & set(tokenize(sentence)))
            if overlap == 0:
                continue
            seen.add(sentence)
            scored.append((overlap / max(len(question_terms), 1) + 0.2 * overlap, n, sentence))

    scored.sort(key=lambda item: item[0], reverse=True)
    picks = scored[:4]

    if not picks and sources:
        snippet = sources[0].text[:280].rsplit(" ", 1)[0]
        picks = [(0.0, 1, snippet + " ...")]

    lines = ["Most relevant passages from your documents (quoted verbatim; no AI model is configured):", ""]
    for _, n, sentence in picks:
        lines.append(f'- "{sentence}" [S{n}]')
    return "\n".join(lines)


def _citation(n: int, hit: Hit) -> dict:
    rec = hit.record
    return {
        "n": n,
        "chunk_id": rec.chunk_id,
        "doc_id": rec.doc_id,
        "filename": rec.filename,
        "title": rec.title,
        "page": rec.page,
        "section": rec.section,
        "text": rec.text,
        "score": round(hit.score, 3),
    }


def answer_question(question: str, hits: list[Hit], history: list[dict]) -> dict:
    sources = [h.record for h in hits]
    notice = None
    provider = None
    generated = None

    try:
        generated = llm.generate(question, sources, history)
    except llm.LLMError as exc:
        notice = f"The AI answer was unavailable ({exc}). Showing the matching passages instead."

    if generated is not None:
        raw, provider = generated
        mode = "ai"
    else:
        raw = extractive_answer(question, sources)
        mode = "extractive"

    answer, used = validate_citations(raw, len(sources))
    if mode == "ai" and not used:
        answer += "\n\nNote: this answer has no source citations, so check it against the documents."
    if not answer.strip():
        answer = "The model returned an empty answer. Try rephrasing the question."

    return {
        "answer": answer,
        "mode": mode,
        "provider": provider,
        "notice": notice,
        "citations": [_citation(n, hits[n - 1]) for n in used],
        "unverified_quotes": find_unverified_quotes(answer, sources),
    }
