"""The ``(retrieve?, hops, tok)`` decision -- the ContextOpti research contribution (M4).

Interface the rest of the system codes against::

    decision = policy.decide(features)          # -> Decision(retrieve, hops, tok)
    context  = select_context(signatures, decision.hops, local_vocab)

Deciding costs one graph walk and no model call. The rule below was designed on the
**dev** split only (``docs/results.md`` lists what was tried) and frozen before the test
split was scored.

* **Whether** -- retrieve only when the function written so far already touches other
  files: a visible cross-file call, or an imported repository symbol used in its body
  (``g_xf_edges >= min_cross_file_edges``). Code that has not reached across files yet
  rarely needs to on its next line.
* **Where** -- the dependency side of the cursor's ego-graph (callees, imported symbols,
  bases, their members) within ``max_hops``; callers and importers are left out.
* **How much** -- a larger budget when the evidence is a direct cross-file call, a smaller
  one when it is only an import.

:func:`select_context` is the context optimizer that goes with it: API signatures
instead of bodies (RepoFuse's "rationale context"), and only units that define a name the
local prompt does not already show.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from ..generate import Vocab
from ..optimize import Candidate
from ..state import defined_api


@dataclass(frozen=True)
class Decision:
    retrieve: bool
    hops: int = 0
    tok: int = 0


SKIP = Decision(False)


def select_context(signatures: Sequence[Candidate], hops: int, local: Vocab) -> List[Candidate]:
    """Dependency-side units within ``hops`` that define a name the prompt lacks."""
    return [
        c for c in signatures
        if c.hop <= hops and c.via == "dep"
        and any(not local.knows(n, False) for n in defined_api(c.text))
    ]


class HeuristicPolicy:
    """Thresholds over graph state. Shipped first on purpose: if a rule over graph
    features already beats always-on retrieval, that *is* the result."""

    def __init__(self, max_hops: int = 2, min_cross_file_edges: int = 1,
                 tok_call: int = 256, tok_import: int = 128) -> None:
        self.max_hops = max_hops
        self.min_cross_file_edges = min_cross_file_edges
        self.tok_call = tok_call
        self.tok_import = tok_import

    def gate(self, features: Dict[str, float]) -> bool:
        return features.get("g_xf_edges", 0) >= self.min_cross_file_edges

    def budget(self, features: Dict[str, float]) -> Decision:
        """Where and how much, assuming we retrieve."""
        tok = self.tok_call if features.get("g_xf_callees", 0) >= 1 else self.tok_import
        return Decision(True, self.max_hops, tok)

    def decide(self, features: Dict[str, float]) -> Decision:
        return self.budget(features) if self.gate(features) else SKIP
