"""Evaluation repositories and line-completion tasks.

CrossCodeEval cannot be downloaded in this environment, so tasks are synthesized -- the
substitution ``docs/paper2_claim.md`` section 7 pre-registers, and ``docs/results.md``
states prominently. Each task is one statement line inside a function body: the prompt is
the file text before that line (tail-truncated to the local budget, as Repoformer's 1024
left-context tokens), and the reference is the line itself.

Repositories are the toy fixture plus real installed packages (pinned versions recorded
with every result). A package is copied into ``outputs/repos/`` first so the indexer sees
it as a self-contained tree rooted at its own name.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import keyword
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Sequence, Set, Tuple

from ..generate import GroundedOracle, Vocab, is_name, lex
from ..index import CodeGraph, build_graph
from ..index.python_ast import analyze_source
from ..index.build import discover_python_files, module_name_for
from ..optimize import tail_tokens
from ..retrieve.semantic import IDENT


@dataclass
class Repo:
    name: str
    root: Path
    version: str
    graph: CodeGraph
    sources: Dict[str, List[str]]  # repo-relative posix path -> lines
    external: Dict[str, FrozenSet[str]]  # file -> aliases bound by non-repo imports
    name_files: Dict[str, Set[str]]  # identifier -> files that mention it


def materialize_package(package: str, dest_root: Path) -> Tuple[Path, str]:
    """Copy an installed package's ``.py`` files under ``dest_root/<package>/``."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("not an installed package: %s" % package)
    src = Path(list(spec.submodule_search_locations)[0])
    dest = dest_root / package
    if dest.exists():
        shutil.rmtree(dest)
    for path in sorted(src.rglob("*.py")):
        if "__pycache__" in path.parts or "tests" in path.relative_to(src).parts:
            continue
        target = dest / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    dists = importlib.metadata.packages_distributions().get(package, [package])
    return dest_root, "%s==%s" % (dists[0], importlib.metadata.version(dists[0]))


def load_repo(name: str, root: Path, version: str, exclude_dirs: Sequence[str]) -> Repo:
    graph = build_graph(root, exclude_dirs=tuple(exclude_dirs))
    repo_modules = {n.qualname for n in graph.nodes if n.kind == "module"}
    sources: Dict[str, List[str]] = {}
    external: Dict[str, FrozenSet[str]] = {}
    name_files: Dict[str, Set[str]] = {}
    for path in discover_python_files(root, tuple(exclude_dirs)):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        sources[rel] = text.splitlines()
        analysis = analyze_source(text, module_name_for(path, root), rel)
        external[rel] = frozenset(
            imp.alias for imp in analysis.imports if imp.target_module not in repo_modules
        )
        for ident in set(IDENT.findall(text)):
            name_files.setdefault(ident, set()).add(rel)
    return Repo(name, root, version, graph, sources, external, name_files)


@dataclass
class Task:
    id: str
    repo: str
    file: str
    line: int
    target: str  # reference line, stripped
    prompt: str  # local context: file prefix up to the cursor, tail-truncated
    locus: str  # enclosing function node id
    category: str  # local | cross_file | in_file | novel
    unknown: Tuple[str, ...]  # names the local prompt alone cannot ground


def _docstring_nodes(tree: ast.AST) -> Set[int]:
    ids: Set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            value = body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                ids.add(id(body[0]))
    return ids


def _worth_completing(target: str) -> bool:
    """At least one identifier that is not a keyword, and a sane length."""
    return len(target) <= 200 and any(
        is_name(t) and not keyword.iskeyword(t) and t not in ("True", "False", "None")
        for t in lex(target)
        if not t.startswith(("'", '"'))
    )


def categorize(unknown: Set[str], repo: Repo, file: str, line: int) -> str:
    """Where the names a local prompt cannot ground actually live.

    ``cross_file`` -- every one appears in another file, so retrieval *can* help.
    ``in_file``    -- some only appear elsewhere in this file (beyond the window or
                      after the cursor), which no cross-file retriever reaches.
    ``novel``      -- some appear nowhere else (a fresh variable, a new string).
    """
    if not unknown:
        return "local"
    elsewhere = {n for n in unknown if repo.name_files.get(n, set()) - {file}}
    rest = unknown - elsewhere
    if not rest:
        return "cross_file"
    lines = repo.sources[file]
    in_file = set(IDENT.findall("\n".join(lines[: line - 1] + lines[line:])))
    return "in_file" if rest <= in_file else "novel"


def extract_tasks(
    repo: Repo, generator: GroundedOracle, local_tok: int, max_n: int, seed: int
) -> List[Task]:
    tasks: List[Task] = []
    functions: Dict[str, List] = {}
    for node in repo.graph.nodes_of_kind("function"):
        functions.setdefault(node.file, []).append(node)
    for file, lines in sorted(repo.sources.items()):
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            continue
        skip = _docstring_nodes(tree)
        seen: Set[int] = set()
        for node in ast.walk(tree):
            if (
                not isinstance(node, ast.stmt)
                or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                or id(node) in skip
                or node.lineno in seen
            ):
                continue
            seen.add(node.lineno)
            raw = lines[node.lineno - 1]
            target = raw.strip()
            if not _worth_completing(target):
                continue
            # Locus: the innermost function whose body holds the line.
            enclosing = [f for f in functions.get(file, ()) if f.lineno < node.lineno <= f.end_lineno]
            if not enclosing:
                continue
            locus = max(enclosing, key=lambda f: f.lineno)
            indent = raw[: len(raw) - len(raw.lstrip())]
            prompt = tail_tokens("\n".join(lines[: node.lineno - 1]) + "\n" + indent, local_tok)
            unknown = generator.unknown_names(target, Vocab(prompt), repo.external[file])
            tasks.append(
                Task(
                    id="%s:%s:%d" % (repo.name, file, node.lineno),
                    repo=repo.name,
                    file=file,
                    line=node.lineno,
                    target=target,
                    prompt=prompt,
                    locus=locus.id,
                    category=categorize(unknown, repo, file, node.lineno),
                    unknown=tuple(sorted(unknown)),
                )
            )
    tasks.sort(key=lambda t: t.id)
    if len(tasks) > max_n:
        tasks = sorted(random.Random("%s:%d" % (repo.name, seed)).sample(tasks, max_n),
                       key=lambda t: t.id)
    return tasks
