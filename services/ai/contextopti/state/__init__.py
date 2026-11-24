"""State encoding for the policy: ``s <- EncodeState(X, Ego(G, X))`` (M4).

Two feature families, kept apart because comparing them *is* RQ2:

* **graph** (``g_*``) -- read off the cursor's ego-graph: the cross-file call and import
  edges the function body has already used (``g_xf_edges``, the policy's gate signal),
  how much cross-file code sits one and two hops out, and how much of the API it defines
  the local prompt has not mentioned yet (local-context coverage of referenced symbols).
* **chunk** (``c_*``) -- what a selective policy over plain text can see with no graph:
  prompt length, position in the function, imports, attribute calls, rare names, and the
  lexical retriever's own top score (its confidence).

Every feature is computed from what exists at the cursor -- no peeking at the target.
"""

from __future__ import annotations

import math
import re
import sys
from typing import Dict, List, Sequence

from ..generate import Vocab
from ..index.schema import CodeGraph, EdgeKind
from ..optimize import Candidate

GRAPH_FEATURES = (
    "g_xf_edges",
    "g_imports_used",
    "g_hop1_units",
    "g_hop1_log_tokens",
    "g_hop2_units",
    "g_hop1_new_api",
    "g_hop2_new_api",
    "g_hop1_coverage",
    "g_xf_callees",
    "g_xf_callers",
)
CHUNK_FEATURES = (
    "c_log_prompt_tokens",
    "c_body_lines",
    "c_nonstd_imports",
    "c_attr_calls",
    "c_rare_names",
    "c_lexical_top",
)

_DEFINES = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)|^\s*([A-Za-z_]\w*)\s*[:=]", re.M)
_IMPORT = re.compile(r"^\s*(?:from\s+([.\w]+)\s+import|import\s+([\w.]+))", re.M)
_ATTR_CALL = re.compile(r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*\s*\(")
_DEF_LINE = re.compile(r"^\s*(?:async\s+)?def\s", re.M)
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))


def defined_api(text: str) -> List[str]:
    """Names a unit *defines*: def/class names and class-level fields."""
    return [a or b for a, b in _DEFINES.findall(text)]


def _new_api(units: Sequence[Candidate], local: Vocab) -> int:
    names = {n for u in units for n in defined_api(u.text)}
    return sum(1 for n in names if not local.knows(n, compositional=False))


def function_body(prompt: str) -> str:
    """The prompt from the last ``def`` line on: the function written so far."""
    defs = [m.start() for m in _DEF_LINE.finditer(prompt)]
    return prompt[defs[-1]:] if defs else prompt


def graph_features(
    graph: CodeGraph, locus: str, file: str, line: int, ranked: Sequence[Candidate],
    local: Vocab, prompt: str,
) -> Dict[str, float]:
    """``ranked`` is the structure retriever's output at hops=2 for this cursor."""
    module = "module:" + graph.node(locus).module
    used = set(re.findall(r"[A-Za-z_]\w*", function_body(prompt)))
    imports_used = sum(
        1 for e in graph.out_edges(module, EdgeKind.IMPORTS_SYMBOL)
        if e.attrs.get("lineno", 0) < line and graph.node(e.dst).name in used
    )
    hop1 = [c for c in ranked if c.hop == 1]
    hop2 = [c for c in ranked if c.hop <= 2]
    names1 = {n for u in hop1 for n in defined_api(u.text)}
    new1 = _new_api(hop1, local)
    callees = sum(
        1 for e in graph.out_edges(locus, EdgeKind.CALLS)
        if graph.node(e.dst).file != file and e.attrs.get("lineno", 0) < line
    )
    callers = sum(1 for e in graph.in_edges(locus, EdgeKind.CALLS) if graph.node(e.src).file != file)
    return {
        "g_xf_edges": callees + imports_used,
        "g_imports_used": imports_used,
        "g_hop1_units": len(hop1),
        "g_hop1_log_tokens": math.log1p(sum(c.tokens for c in hop1)),
        "g_hop2_units": len(hop2),
        "g_hop1_new_api": new1,
        "g_hop2_new_api": _new_api(hop2, local),
        "g_hop1_coverage": 1.0 - new1 / len(names1) if names1 else 1.0,
        "g_xf_callees": callees,
        "g_xf_callers": callers,
    }


def chunk_features(prompt: str, lexical_top: float) -> Dict[str, float]:
    lines = prompt.split("\n")
    defs = [m.start() for m in _DEF_LINE.finditer(prompt)]
    body = prompt[defs[-1]:] if defs else prompt
    imports = [a or b for a, b in _IMPORT.findall(prompt)]
    nonstd = sum(1 for m in imports if m.startswith(".") or m.split(".")[0] not in _STDLIB)
    names = re.findall(r"[A-Za-z_]\w*", prompt)
    counts: Dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    recent = set(re.findall(r"[A-Za-z_]\w*", "\n".join(lines[-5:])))
    return {
        "c_log_prompt_tokens": math.log1p(len(prompt) / 4),
        "c_body_lines": body.count("\n"),
        "c_nonstd_imports": nonstd,
        "c_attr_calls": len(_ATTR_CALL.findall(body)),
        "c_rare_names": sum(1 for n in recent if counts.get(n, 0) == 1),
        "c_lexical_top": lexical_top,
    }
