"""Split extracted text into passages for search.

Rules that keep citations accurate:
- A passage never spans two pages or two sections, so its page and section
  label is always correct.
- Passages are packed on sentence boundaries, so no sentence is cut in half.
- Neighbouring passages share a little overlapping text, so a fact at a
  boundary is still findable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby

from .extract import Segment

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass
class Chunk:
    index: int
    page: int | None
    section: str | None
    text: str


def chunk_segments(segments: list[Segment], size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    # Segments are already in reading order, so grouping consecutive items
    # with the same (page, section) keeps each group within one location.
    for (page, section), group in groupby(segments, key=lambda s: (s.number, s.section)):
        text = "\n".join(seg.text for seg in group)
        for piece in split_text(text, size, overlap):
            chunks.append(Chunk(index=len(chunks), page=page, section=section, text=piece))
    return chunks


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Newlines also count as boundaries."""
    sentences: list[str] = []
    for line in re.split(r"\n+", text):
        line = line.strip()
        if not line:
            continue
        sentences.extend(part.strip() for part in _SENTENCE_END.split(line) if part.strip())
    return sentences


def split_text(text: str, size: int, overlap: int) -> list[str]:
    # Break any sentence longer than `size` at a word boundary.
    units: list[str] = []
    for sentence in split_sentences(text):
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            if cut < size // 2:
                cut = size
            units.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            units.append(sentence)

    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    has_new = False  # True once the current piece contains text not carried over as overlap

    for unit in units:
        if has_new and current_len + len(unit) + 1 > size:
            pieces.append(" ".join(current))
            # Carry the trailing sentences that fit inside `overlap` into the next piece.
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current = tail
            current_len = tail_len
            has_new = False
        current.append(unit)
        current_len += len(unit) + 1
        has_new = True

    if has_new:
        pieces.append(" ".join(current))
    return pieces
