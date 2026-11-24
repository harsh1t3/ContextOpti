"""Token-budget context assembly (M3+).

Takes a ranked candidate pool and a token budget ``tok`` chosen by the policy, and
produces the context block that goes into the prompt: dedupe, keep rank order, skip
what does not fit, and account for every token.

The budget is an input here, never a decision -- deciding ``tok`` belongs to
:mod:`contextopti.policy`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List

# One token ~= four characters of source code. The same constant the fixture's
# ``shop.utils.tokens`` uses, so budgets mean the same thing everywhere.
# ponytail: char heuristic, swap for the generator's real tokenizer when a real LLM runs.
CHARS_PER_TOKEN = 4


def count_tokens(text: str) -> int:
    """Approximate token count, rounded up; zero only for empty text."""
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def tail_tokens(text: str, budget: int) -> str:
    """The last ``budget`` tokens of ``text`` -- how a prompt keeps the code nearest the cursor."""
    limit = budget * CHARS_PER_TOKEN
    return text if len(text) <= limit else text[-limit:]


@dataclass
class Candidate:
    """One retrievable unit of context, from any retriever."""

    id: str
    file: str
    text: str
    source: str  # "structure" | "semantic"
    score: float = 0.0
    hop: int = 0
    via: str = ""  # structure only: "dep" (callee/import/base/member) or "use" (caller)
    rendered: str = field(init=False)
    tokens: int = field(init=False)

    def __post_init__(self) -> None:
        self.rendered = "# %s\n%s\n" % (self.file, self.text.rstrip("\n"))
        self.tokens = count_tokens(self.rendered)


def pack(candidates: Iterable[Candidate], budget: int) -> List[Candidate]:
    """Greedily take candidates in rank order, skipping duplicates and what does not fit.

    Skipping (rather than stopping at) an oversized candidate lets a small, relevant
    unit further down still use the remaining budget.
    """
    chosen: List[Candidate] = []
    seen = set()
    used = 0
    for cand in candidates:
        if cand.id in seen or used + cand.tokens > budget:
            continue
        seen.add(cand.id)
        chosen.append(cand)
        used += cand.tokens
    return chosen


def render(chosen: Iterable[Candidate]) -> str:
    return "".join(c.rendered for c in chosen)
