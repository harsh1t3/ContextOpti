"""Frozen mock generator: a *grounded oracle* (M2+).

No network, no model weights, fully deterministic -- the generator stays frozen across
every row of the M5 table, as ``docs/paper2_claim.md`` section 7 requires.

What it models. A strong code model usually knows *what* the next line should do; what
it gets wrong across files is *names* -- it cannot spell an API it has never seen. So the
oracle is handed the target line and re-emits it with every identifier **grounded**:

* names in the prompt (local prefix + retrieved context) are emitted correctly;
* names Python itself supplies are known: keywords, builtins, methods of builtin types,
  and attributes of non-repository imports (``ast.parse``, ``re.compile``);
* with ``compositional=True`` (the default) a name is also known when every sub-token is
  in the prompt -- ``get_order`` next to ``get`` and ``order_id`` -- because real models
  do guess names from local conventions. This makes retrieval *harder* to justify, which
  is the conservative direction for the claim;
* any other name is replaced by the closest name in the prompt (a plausible
  hallucination), or dropped if nothing is close.

What it does not model: distraction by irrelevant context, reasoning errors, and
anything beyond the one line. Quality numbers from this generator measure **context
sufficiency**, not a real model's accuracy -- see ``docs/results.md``.
"""

from __future__ import annotations

import builtins
import difflib
import keyword
import re
from typing import FrozenSet, Iterable, List, Set

from ..retrieve.semantic import IDENT, subtokens

_LEX = re.compile(
    r'''("(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|[A-Za-z_][A-Za-z0-9_]*|\s+|.)'''
)
_STRING_PREFIXES = {"f", "r", "b", "u", "rb", "br", "fr", "rf"}


def _python_vocab() -> FrozenSet[str]:
    names = set(keyword.kwlist) | set(getattr(keyword, "softkwlist", ())) | set(dir(builtins))
    for t in (str, bytes, list, dict, set, frozenset, tuple, int, float, complex, object,
              type, BaseException):
        names.update(dir(t))
    names.update({"self", "cls"})
    return frozenset(names)


PYTHON_VOCAB = _python_vocab()
PYTHON_SUBTOKENS = frozenset(s for n in PYTHON_VOCAB for s in subtokens(n))


def lex(line: str) -> List[str]:
    return _LEX.findall(line)


def is_name(tok: str) -> bool:
    return bool(tok) and (tok[0].isalpha() or tok[0] == "_")


def free_positions(toks: List[str], external: Iterable[str]) -> Set[int]:
    """Token positions that need no grounding: string prefixes, and attributes of
    non-repository modules (``np.zeros`` when ``numpy`` is imported as ``np``)."""
    ext = set(external)
    free: Set[int] = set()
    for i, tok in enumerate(toks):
        if not is_name(tok):
            continue
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if tok.lower() in _STRING_PREFIXES and nxt[:1] in ("'", '"'):
            free.add(i)
        elif i >= 2 and toks[i - 1] == "." and (toks[i - 2] in ext or i - 2 in free):
            free.add(i)  # chains through: os.path.join
    return free


class Vocab:
    """Names a prompt makes available, plus their sub-tokens."""

    def __init__(self, text: str = "", parent: "Vocab | None" = None) -> None:
        own = set(IDENT.findall(text))
        self.names: Set[str] = own | (parent.names if parent else set())
        own_subs = {s for n in own for s in subtokens(n)}
        self.subs: Set[str] = own_subs | (parent.subs if parent else set())
        self._sorted: List[str] = []

    def knows(self, name: str, compositional: bool) -> bool:
        if name in self.names or name in PYTHON_VOCAB:
            return True
        if compositional:
            parts = subtokens(name)
            return bool(parts) and all(p in self.subs or p in PYTHON_SUBTOKENS for p in parts)
        return False

    def guess(self, name: str) -> str:
        """Closest seen name -- what an ungrounded model would plausibly write instead."""
        if not self._sorted:
            self._sorted = sorted(self.names)
        first = name[:1].lower()
        pool = [n for n in self._sorted if n[:1].lower() == first and abs(len(n) - len(name)) <= 4]
        match = difflib.get_close_matches(name, pool, n=1, cutoff=0.6)
        return match[0] if match else ""


class GroundedOracle:
    """The frozen generator used for every row of every table."""

    name = "grounded-oracle-v1"

    def __init__(self, compositional: bool = True) -> None:
        self.compositional = compositional

    def unknown_names(self, target: str, vocab: Vocab, external: Iterable[str]) -> Set[str]:
        toks = lex(target)
        free = free_positions(toks, external)
        return {
            t for i, t in enumerate(toks)
            if is_name(t) and i not in free and not vocab.knows(t, self.compositional)
        }

    def complete(self, target: str, vocab: Vocab, external: Iterable[str]) -> str:
        toks = lex(target)
        free = free_positions(toks, external)
        out = [
            vocab.guess(t)
            if is_name(t) and i not in free and not vocab.knows(t, self.compositional)
            else t
            for i, t in enumerate(toks)
        ]
        return "".join(out)
