"""Keyword search over passages using BM25 with Porter stemming.

BM25 is the standard ranking function behind most search engines. It rewards
passages that contain the question's distinctive words, weighted by how rare
those words are across all documents. Stemming makes "limitations" match
"limitation" and "evaluated" match "evaluation".

Each hit also reports *coverage*: the share of the question's keywords that
the passage actually contains. The answer step uses coverage to decide
whether the documents contain anything relevant at all.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()
_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from
further had has have having he her here hers him his how i if in into is it its itself just
me more most my no nor not now of off on once only or other our out over own same she should
so some such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your
s t d ll m o re ve y
""".split())


@lru_cache(maxsize=100_000)
def _stem(word: str) -> str:
    return _stemmer.stem(word)


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords and single letters, then stem."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        if len(raw) == 1 and not raw.isdigit():
            continue
        tokens.append(_stem(raw))
    return tokens


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: int
    doc_id: str
    filename: str
    title: str
    page: int | None
    section: str | None
    text: str


@dataclass
class Hit:
    record: ChunkRecord
    score: float
    coverage: float  # 0..1, share of distinct query keywords found in this passage


def keyword_coverage(query_terms: set[str], record: ChunkRecord) -> float:
    """Share of the given question keywords that appear in one passage (0..1)."""
    if not query_terms:
        return 0.0
    passage_terms = set(tokenize(f"{record.section or ''} {record.text}"))
    return len(query_terms & passage_terms) / len(query_terms)


class SearchIndex:
    """In-memory BM25 index. Rebuilt whenever documents are added or removed."""

    def __init__(self, records: list[ChunkRecord], k1: float = 1.5, b: float = 0.75):
        self.records = records
        self.k1 = k1
        self.b = b
        self.n = len(records)
        self.doc_len: list[int] = []
        self.term_sets: list[set[str]] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for i, rec in enumerate(records):
            # The section heading is indexed too, so a question about "limitations"
            # finds a passage under a "Limitations" heading even if the body doesn't repeat the word.
            tokens = tokenize(f"{rec.section or ''} {rec.text}")
            counts = Counter(tokens)
            self.doc_len.append(len(tokens))
            self.term_sets.append(set(counts))
            for term, freq in counts.items():
                self.postings[term].append((i, freq))

        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.idf = {
            term: math.log(1 + (self.n - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def search(self, query: str, top_k: int, doc_ids: set[str] | None = None) -> list[Hit]:
        terms = list(dict.fromkeys(tokenize(query)))  # unique, order kept
        if not terms or not self.n:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            weight = self.idf[term]
            for i, freq in plist:
                if doc_ids is not None and self.records[i].doc_id not in doc_ids:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl) if self.avgdl else self.k1
                scores[i] += weight * freq * (self.k1 + 1) / (freq + norm)

        query_set = set(terms)
        hits: list[Hit] = []
        for i, score in scores.items():
            coverage = len(query_set & self.term_sets[i]) / len(query_set)
            # Favour passages that contain more of the distinct question keywords.
            hits.append(Hit(record=self.records[i], score=score * (0.5 + coverage), coverage=coverage))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
