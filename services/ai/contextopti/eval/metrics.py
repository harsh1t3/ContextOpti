"""Completion and statistics metrics.

ES follows RepoCoder / DraCo: ``1 - Lev(pred, ref) / max(|pred|, |ref|)`` over
characters. EM compares whitespace-stripped lines.
"""

from __future__ import annotations

import random
from functools import lru_cache
from typing import List, Sequence, Tuple


@lru_cache(maxsize=None)
def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(pred: str, ref: str) -> float:
    pred, ref = pred.strip(), ref.strip()
    if not pred and not ref:
        return 1.0
    return 1.0 - levenshtein(pred, ref) / max(len(pred), len(ref))


def exact_match(pred: str, ref: str) -> float:
    return float(pred.strip() == ref.strip())


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0
) -> Tuple[float, float, float]:
    """Mean of ``a - b`` with a 95% paired-bootstrap interval."""
    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap needs two equal, non-empty samples")
    diffs: List[float] = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return mean(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1]
