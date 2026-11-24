"""Structure retrieval: k-hop expansion over the code graph from the cursor (M3).

The cursor's *locus* is the innermost function containing it (found by the caller). Retrieval walks the
repository graph outward from that locus, undirected, over every edge kind, and returns
entities from **other files** ranked by hop distance (then by how many links tie them to
the closer ring). Classes are returned as their API skeleton -- header, fields and method
signatures -- because that is what a completion needs from a collaborator; functions are
returned whole.

Two rules keep the walk honest about what exists *at the cursor*:

* Code in the current file after the cursor has not been written yet, so nodes there are
  invisible, and edges leaving current-file code at or after the cursor line are dropped.
  Without this, the call on the very line being completed would point straight at its
  own answer.
* The current file is never a retrieval target -- its prefix is already in the prompt
  (the CrossCodeEval protocol).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

from ..index.schema import CodeGraph, EdgeKind, Node, NodeKind
from ..optimize import Candidate


@dataclass(frozen=True)
class Cursor:
    file: str
    line: int  # 1-based line being completed


def _visible(node: Node, cursor: Cursor, seeds: Set[str]) -> bool:
    return node.file != cursor.file or node.id in seeds or node.end_lineno < cursor.line


def seed_set(graph: CodeGraph, cursor: Cursor, locus: Node) -> Set[str]:
    """Distance-0 nodes: the locus, its enclosing scopes, and the enclosing class's
    already-written methods (their ``self.x = Collaborator()`` wiring is in the prompt)."""
    seeds = {locus.id} | {a.id for a in graph.ancestors(locus.id)}
    for ancestor in graph.ancestors(locus.id):
        if ancestor.kind == NodeKind.CLASS:
            for member in graph.children(ancestor.id):
                if member.end_lineno < cursor.line:
                    seeds.add(member.id)
    return seeds


def ego_distances(
    graph: CodeGraph, cursor: Cursor, locus: Node, max_hops: int
) -> Tuple[Dict[str, int], Dict[str, int], Set[str]]:
    """BFS distances from the seed set, link counts into the previous ring, and the
    nodes reached in the *dependency* direction (callees, imported symbols, bases and
    containment) rather than only as dependents (callers, importers, subclasses)."""
    seeds = seed_set(graph, cursor, locus)
    dist: Dict[str, int] = {s: 0 for s in seeds}
    links: Dict[str, int] = {}
    deps: Set[str] = set()
    frontier = sorted(seeds)
    for hop in range(1, max_hops + 1):
        nxt: Dict[str, int] = {}
        for nid in frontier:
            src_node = graph.node(nid)
            for edge in graph.out_edges(nid) + graph.in_edges(nid):
                other = edge.dst if edge.src == nid else edge.src
                if other in dist:
                    continue
                # Edges leaving current-file code at/after the cursor describe code that
                # does not exist yet. Contains edges carry no line and stay visible.
                origin = graph.node(edge.src)
                line = edge.attrs.get("lineno")
                if origin.file == cursor.file and line is not None and line >= cursor.line:
                    continue
                other_node = graph.node(other)
                if not _visible(other_node, cursor, seeds) or not _visible(src_node, cursor, seeds):
                    continue
                nxt[other] = nxt.get(other, 0) + edge.attrs.get("count", 1)
                if edge.src == nid or edge.kind == EdgeKind.CONTAINS:
                    deps.add(other)
        for nid, count in nxt.items():
            dist[nid] = hop
            links[nid] = count
        frontier = sorted(nxt)
    return dist, links, deps


def class_skeleton(graph: CodeGraph, node: Node, lines: Sequence[str]) -> str:
    """Class header, fields and method signatures -- method bodies dropped."""
    bodies: Set[int] = set()
    for child in graph.children(node.id):
        bodies.update(range(child.lineno + 1, child.end_lineno + 1))
    kept = [
        lines[i - 1]
        for i in range(node.lineno, node.end_lineno + 1)
        if i not in bodies and i - 1 < len(lines) and lines[i - 1].strip()
    ]
    return "\n".join(kept)


def function_signature(node: Node, lines: Sequence[str]) -> str:
    """The ``def`` header, through the line that closes it with ``:``."""
    out: List[str] = []
    for i in range(node.lineno, min(node.end_lineno, node.lineno + 5) + 1):
        out.append(lines[i - 1])
        if lines[i - 1].split("#")[0].rstrip().endswith(":"):
            break
    return "\n".join(out)


def unit_text(graph: CodeGraph, node: Node, lines: Sequence[str], signature: bool = False) -> str:
    if node.kind == NodeKind.CLASS:
        return class_skeleton(graph, node, lines)
    if signature:
        return function_signature(node, lines)
    return "\n".join(lines[node.lineno - 1 : node.end_lineno])


class StructureRetriever:
    """Ranks cross-file graph entities around a cursor."""

    def __init__(self, graph: CodeGraph, sources: Dict[str, List[str]]) -> None:
        self.graph = graph
        self.sources = sources  # file -> source lines
        self._text: Dict[Tuple[str, bool], str] = {}

    def text_of(self, node: Node, signature: bool = False) -> str:
        key = (node.id, signature)
        if key not in self._text:
            lines = self.sources.get(node.file, [])
            self._text[key] = unit_text(self.graph, node, lines, signature)
        return self._text[key]

    def retrieve(self, cursor: Cursor, locus: Node, hops: int) -> List[Candidate]:
        dist, links, deps = ego_distances(self.graph, cursor, locus, hops)
        found: List[Tuple[Tuple, Candidate]] = []
        for nid, hop in dist.items():
            node = self.graph.node(nid)
            if hop == 0 or node.file == cursor.file or node.kind == NodeKind.MODULE:
                continue
            text = self.text_of(node)
            if not text.strip():
                continue
            # Same ring: API skeletons before bodies, then tighter coupling first.
            key = (hop, 0 if node.kind == NodeKind.CLASS else 1, -links.get(nid, 0), nid)
            via = "dep" if nid in deps else "use"
            found.append((key, Candidate(nid, node.file, text, "structure", -hop, hop, via)))
        found.sort(key=lambda pair: pair[0])
        return [c for _, c in found]

    def signature(self, cand: Candidate) -> Candidate:
        """The same unit rendered as API only: def headers, class skeletons."""
        text = self.text_of(self.graph.node(cand.id), signature=True)
        return Candidate(cand.id + "#sig", cand.file, text, cand.source, cand.score, cand.hop,
                         cand.via)

