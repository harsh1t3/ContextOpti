"""Lexical "semantic" baseline: sliding-window chunks ranked by Jaccard or BM25 (M2).

This is the classic repository RAG baseline: no graph, no structure, just text
similarity between the code before the cursor and fixed-size windows of every other file.

* Windows of 20 lines with stride 10 and a query of the last 20 lines before the cursor
  follow RepoCoder (arXiv 2303.12570) and Repoformer's evaluation setup (2403.10059).
* ``jaccard`` is RepoCoder's sparse bag-of-words similarity; ``bm25`` is CrossCodeEval's
  retriever (2310.11248). Both are here so the baseline is the published one, not a
  strawman.
* Only other files are searched (CrossCodeEval: "code snippets in other files").

Dense embeddings are deliberately not used -- they would add a model download to every
run and are not what the claim is about.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from ..optimize import Candidate

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def subtokens(name: str) -> List[str]:
    """``get_orderById`` -> ``["get", "order", "by", "id"]``."""
    return [p.lower() for part in name.split("_") for p in _CAMEL.findall(part) if p]


def terms(text: str) -> List[str]:
    """BM25 terms: each identifier, lower-cased, plus its sub-tokens."""
    out: List[str] = []
    for name in IDENT.findall(text):
        low = name.lower()
        out.append(low)
        subs = subtokens(name)
        if len(subs) > 1:
            out.extend(subs)
    return out


@dataclass
class Chunk:
    id: str
    file: str
    start: int  # 1-based, inclusive
    end: int
    text: str


def chunk_file(file: str, lines: Sequence[str], size: int, overlap: int) -> List[Chunk]:
    """Fixed windows of ``size`` lines advancing by ``size - overlap``."""
    if size <= 0 or overlap >= size:
        raise ValueError("need size > overlap >= 0, got size=%d overlap=%d" % (size, overlap))
    stride = size - overlap
    chunks: List[Chunk] = []
    start = 0
    while start < len(lines):
        end = min(len(lines), start + size)
        text = "\n".join(lines[start:end])
        if text.strip():
            chunks.append(Chunk("chunk:%s:%d" % (file, start + 1), file, start + 1, end, text))
        if end == len(lines):
            break
        start += stride
    return chunks


class BM25Index:
    """Okapi BM25 over chunks, with an inverted index so a query only touches matches."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._len: List[int] = []
        for i, chunk in enumerate(self.chunks):
            counts = Counter(terms(chunk.text))
            self._len.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings[term].append((i, tf))
        n = max(1, len(self.chunks))
        self._avg = (sum(self._len) / n) or 1.0
        self._idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()
        }

    def scores(self, query: str, exclude_file: str = "") -> List[Tuple[float, Chunk]]:
        """All matching chunks, best first. The query file is excluded (no leakage)."""
        acc: Dict[int, float] = defaultdict(float)
        for term, qtf in Counter(terms(query)).items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in self._postings[term]:
                norm = tf + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg)
                acc[i] += qtf * idf * tf * (self.k1 + 1) / norm
        ranked = [
            (s, self.chunks[i]) for i, s in acc.items() if self.chunks[i].file != exclude_file
        ]
        ranked.sort(key=lambda pair: (-pair[0], pair[1].id))
        return ranked

    def retrieve(self, query: str, exclude_file: str, top_k: int) -> List[Candidate]:
        return [
            Candidate(c.id, c.file, c.text, "semantic", score=s)
            for s, c in self.scores(query, exclude_file)[:top_k]
        ]


class JaccardIndex(BM25Index):
    """RepoCoder's sparse retriever: |Q & C| / |Q | C| over bags of identifier terms."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._sets = [set(terms(c.text)) for c in self.chunks]

    def scores(self, query: str, exclude_file: str = "") -> List[Tuple[float, Chunk]]:
        q = set(terms(query))
        ranked = [
            (len(q & s) / len(q | s), c)
            for c, s in zip(self.chunks, self._sets)
            if c.file != exclude_file and q & s
        ]
        ranked.sort(key=lambda pair: (-pair[0], pair[1].id))
        return ranked


def build_index(chunks: Sequence[Chunk], backend: str) -> BM25Index:
    if backend == "bm25":
        return BM25Index(chunks)
    if backend == "jaccard":
        return JaccardIndex(chunks)
    raise ValueError("unknown semantic backend: %r (bm25 | jaccard)" % (backend,))
