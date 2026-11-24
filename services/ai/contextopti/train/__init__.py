"""Policy fitting (M4): a small logistic gate, fit on the dev split, scored on test.

Labels follow Repoformer (arXiv 2403.10059): retrieval *helps* a task when it raises edit
similarity over the no-retrieval completion (threshold T = 0). The decision threshold is
then chosen on the same dev tasks to maximise ``quality - lambda * cost``. Splits are
grouped by file (:func:`group_folds`), so near-duplicate lines from one file never sit on
both sides.

Plain gradient descent in the standard library: the feature count is tiny and a
dependency on scikit-learn would buy nothing here.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass
class Logistic:
    mu: List[float]
    sd: List[float]
    w: List[float]
    b: float

    def prob(self, x: Sequence[float]) -> float:
        z = self.b + sum(wi * (xi - m) / s for wi, xi, m, s in zip(self.w, x, self.mu, self.sd))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def fit_logistic(
    X: Sequence[Sequence[float]], y: Sequence[int], l2: float = 0.01, epochs: int = 400,
    lr: float = 0.5,
) -> Logistic:
    n, d = len(X), len(X[0])
    mu = [sum(r[j] for r in X) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in X) / n) or 1.0 for j in range(d)]
    Z = [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in X]
    w, b = [0.0] * d, 0.0
    for _ in range(epochs):
        gw, gb = [l2 * wj for wj in w], 0.0
        for z, t in zip(Z, y):
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, b + sum(a * c for a, c in zip(w, z))))))
            err = (p - t) / n
            gb += err
            for j in range(d):
                gw[j] += err * z[j]
        w = [wj - lr * g for wj, g in zip(w, gw)]
        b -= lr * gb
    return Logistic(mu, sd, w, b)


def group_folds(groups: Sequence[str], k: int, seed: int) -> List[int]:
    """Fold index per row; every row of a group lands in the same fold."""
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return [fold_of[g] for g in groups]


def fit_gate(
    X: Sequence[Sequence[float]],
    helps: Sequence[int],
    u_on: Sequence[float],
    u_off: Sequence[float],
) -> Tuple[Logistic, float]:
    """Fit the gate and pick the probability threshold that maximises dev utility."""
    if len(set(helps)) < 2:
        raise ValueError("gate needs both helped and not-helped examples to learn from")
    model = fit_logistic(X, helps)
    probs = [model.prob(x) for x in X]
    grid = [i / 20 for i in range(1, 20)]
    best = max(
        grid,
        key=lambda t: (sum(on if p >= t else off for p, on, off in zip(probs, u_on, u_off)), -t),
    )
    return model, best
