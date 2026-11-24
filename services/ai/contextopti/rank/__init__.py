"""Hybrid candidate ranking -- ABLATION ONLY (M5 row 6).

Fuses the semantic and structural candidate lists with reciprocal rank fusion. This is
the *old* headline of the project, deliberately demoted: it answers "what do we retrieve
once we have decided to retrieve?", which is orthogonal to the claim in
``docs/paper2_claim.md``. RRF needs no tuned weights, so the ablation cannot be won or
lost by weight search.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..optimize import Candidate


def rrf(*ranked_lists: Sequence[Candidate], k: int = 60) -> List[Candidate]:
    """Reciprocal rank fusion: ``score(c) = sum(1 / (k + rank))`` over the lists."""
    score: Dict[str, float] = {}
    first: Dict[str, Candidate] = {}
    for ranked in ranked_lists:
        for rank, cand in enumerate(ranked, 1):
            score[cand.id] = score.get(cand.id, 0.0) + 1.0 / (k + rank)
            first.setdefault(cand.id, cand)
    return [first[i] for i in sorted(score, key=lambda i: (-score[i], i))]
