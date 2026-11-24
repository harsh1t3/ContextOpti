"""M2-M5 experiment harness: every system, scored on one task set with one frozen generator.

All per-task work that systems share -- structure retrieval at each radius, lexical
retrieval, state features -- is done once in :meth:`Bench.prepare` and timed there, so a
system's latency is the sum of the stages it actually runs. Every system then only
chooses which candidates to pack, and the frozen generator scores the result.

Splits. Development repositories are split by file into **dev** (policy design, the
learned gate's fit and threshold) and **val** (checked during development, so no longer
clean). **test** is every task from the held-out repositories, which were never looked at
while the policy was designed; headline numbers come from test only.

Cost model: ``utility = ES - lambda * context_tokens / T_max`` (``policy.lambda_cost``,
``budgets.T_max``). Local prompt tokens are identical for every system and are reported
separately, never hidden inside the comparison.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..config import REPO_ROOT, Config
from ..generate import GroundedOracle, Vocab
from ..optimize import Candidate, count_tokens, pack, render
from ..policy import Decision, HeuristicPolicy, select_context
from ..rank import rrf
from ..retrieve.semantic import build_index, chunk_file
from ..retrieve.structure import Cursor, StructureRetriever
from ..state import CHUNK_FEATURES, GRAPH_FEATURES, chunk_features, graph_features
from ..train import fit_gate, group_folds
from .metrics import edit_similarity, exact_match, mean, percentile
from .tasks import Repo, Task, extract_tasks, load_repo, materialize_package

GRAPH_AND_CHUNK = tuple(GRAPH_FEATURES) + tuple(CHUNK_FEATURES)
CHUNK_ONLY = tuple(CHUNK_FEATURES)


@dataclass
class Outcome:
    task: str
    system: str
    retrieved: bool
    hops: int
    budget: int
    tokens: int
    es: float
    em: float
    ms: float
    utility: float = 0.0


@dataclass
class Prep:
    local: Vocab
    external: FrozenSet[str]
    ranked: List[Candidate]  # full units at the largest radius, hop-ordered
    signatures: List[Candidate]  # the same units as API signatures
    struct_ms: Dict[int, float]
    lexical: List[Candidate]
    lexical_ms: float
    features: Dict[str, float]
    feature_ms: float
    local_tokens: int


@dataclass
class Summary:
    system: str
    n: int
    em: float
    es: float
    utility: float
    retrieval_rate: float
    tokens: float  # mean context tokens per request; skipped requests count as 0
    tokens_when_retrieved: float
    hops: float
    ms_p50: float
    ms_p95: float
    extra: Dict[str, float] = field(default_factory=dict)


def summarize(system: str, outs: Sequence[Outcome]) -> Summary:
    hit = [o for o in outs if o.retrieved]
    return Summary(
        system=system,
        n=len(outs),
        em=mean([o.em for o in outs]),
        es=mean([o.es for o in outs]),
        utility=mean([o.utility for o in outs]),
        retrieval_rate=len(hit) / len(outs) if outs else 0.0,
        tokens=mean([o.tokens for o in outs]),
        tokens_when_retrieved=mean([o.tokens for o in hit]),
        hops=mean([o.hops for o in hit]),
        ms_p50=percentile([o.ms for o in outs], 0.5),
        ms_p95=percentile([o.ms for o in outs], 0.95),
    )


class Bench:
    def __init__(self, config: Config, quiet: bool = False) -> None:
        self.cfg = config
        self.say = (lambda *a: None) if quiet else print
        self.seed = int(config.get("seed", 0))
        self.lam = float(config.require("policy.lambda_cost"))
        self.t_max = int(config.require("budgets.T_max"))
        self.hop_actions = sorted(config.require("policy.actions.hops"))
        self.tok_actions = sorted(config.require("policy.actions.tok"))
        self.generator = GroundedOracle(bool(config.get("generate.compositional", True)))
        h = config.get("policy.heuristic") or {}
        self.policy = HeuristicPolicy(
            max_hops=int(h.get("max_hops", 2)),
            min_cross_file_edges=int(h.get("min_cross_file_edges", 1)),
            tok_call=int(h.get("tok_call", 256)),
            tok_import=int(h.get("tok_import", 128)),
        )
        self.repos: Dict[str, Repo] = {}
        self.tasks: List[Task] = []
        self.split: Dict[str, str] = {}
        self._structure: Dict[str, StructureRetriever] = {}
        self._lexical: Dict[str, object] = {}
        self.prep: Dict[str, Prep] = {}
        self._memo: Dict[Tuple[str, Tuple[str, ...]], Tuple[float, float]] = {}
        self._load()

    # -- setup ------------------------------------------------------------

    def _load(self) -> None:
        cfg = self.cfg
        exclude = cfg.get("index.exclude_dirs") or []
        work = cfg.path_for("paths.outputs") / "repos"
        heldout = {s["name"] for s in cfg.get("eval.heldout_repos") or []}
        for spec in list(cfg.require("eval.repos")) + list(cfg.get("eval.heldout_repos") or []):
            name = spec["name"]
            if "package" in spec:
                root, version = materialize_package(spec["package"], work / name)
            else:
                root, version = (REPO_ROOT / spec["path"]).resolve(), spec.get("version", "fixture")
            started = time.perf_counter()
            repo = load_repo(name, root, version, exclude)
            self.repos[name] = repo
            self._structure[name] = StructureRetriever(repo.graph, repo.sources)
            chunks = [
                c for f, lines in sorted(repo.sources.items())
                for c in chunk_file(f, lines, int(cfg.require("semantic.chunk_lines")),
                                    int(cfg.require("semantic.chunk_overlap")))
            ]
            self._lexical[name] = build_index(chunks, cfg.require("semantic.backend"))
            tasks = extract_tasks(repo, self.generator, int(cfg.require("budgets.local_tok")),
                                  int(cfg.require("eval.max_eval_n")), self.seed)
            self.tasks.extend(tasks)
            self.say("  %-10s %-22s files=%-3d nodes=%-4d edges=%-5d tasks=%-3d (%.1fs)" % (
                name, version, len(repo.sources), len(repo.graph), len(repo.graph.edges),
                len(tasks), time.perf_counter() - started))
        dev_tasks = [t for t in self.tasks if t.repo not in heldout]
        folds = group_folds(["%s:%s" % (t.repo, t.file) for t in dev_tasks], 2,
                            int(cfg.get("eval.split_seed", 7)))
        self.split = {t.id: ("dev" if f == 0 else "val") for t, f in zip(dev_tasks, folds)}
        self.split.update({t.id: "test" for t in self.tasks if t.repo in heldout})
        for task in self.tasks:
            self.prep[task.id] = self.prepare(task)

    def prepare(self, task: Task) -> Prep:
        repo = self.repos[task.repo]
        retriever = self._structure[task.repo]
        cursor = Cursor(task.file, task.line)
        locus = repo.graph.node(task.locus)
        struct_ms: Dict[int, float] = {}
        by_hop: Dict[int, List[Candidate]] = {}
        for h in self.hop_actions:
            t0 = time.perf_counter()
            by_hop[h] = retriever.retrieve(cursor, locus, h)
            struct_ms[h] = 1000 * (time.perf_counter() - t0)
        lines = task.prompt.split("\n")
        query = "\n".join(lines[-int(self.cfg.require("semantic.query_lines")):])
        t0 = time.perf_counter()
        lexical = self._lexical[task.repo].retrieve(
            query, task.file, int(self.cfg.require("semantic.top_k")))
        lexical_ms = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        local = Vocab(task.prompt)
        near = by_hop[self.policy.max_hops]
        signatures = [retriever.signature(c) for c in by_hop[max(self.hop_actions)]]
        features = graph_features(repo.graph, task.locus, task.file, task.line, near, local,
                                  task.prompt)
        features.update(chunk_features(task.prompt, lexical[0].score if lexical else 0.0))
        feature_ms = 1000 * (time.perf_counter() - t0)
        return Prep(local, repo.external[task.file], by_hop[max(self.hop_actions)], signatures,
                    struct_ms, lexical, lexical_ms, features, feature_ms,
                    count_tokens(task.prompt))

    def ids(self, split: str) -> List[int]:
        return [i for i, t in enumerate(self.tasks) if self.split[t.id] == split]

    # -- scoring ----------------------------------------------------------

    def score(self, task: Task, chosen: Sequence[Candidate]) -> Tuple[float, float]:
        key = (task.id, tuple(c.id for c in chosen))
        if key not in self._memo:
            prep = self.prep[task.id]
            vocab = Vocab(render(chosen), prep.local) if chosen else prep.local
            pred = self.generator.complete(task.target, vocab, prep.external)
            self._memo[key] = (edit_similarity(pred, task.target), exact_match(pred, task.target))
        return self._memo[key]

    def outcome(self, task: Task, system: str, pool: Optional[Sequence[Candidate]],
                hops: int, budget: int, ms: float) -> Outcome:
        chosen = pack(pool, budget) if pool is not None else []
        es, em = self.score(task, chosen)
        tokens = sum(c.tokens for c in chosen)
        return Outcome(task.id, system, pool is not None, hops, budget, tokens, es, em, ms,
                       es - self.lam * tokens / self.t_max)

    # -- systems ----------------------------------------------------------

    def none(self) -> List[Outcome]:
        return [self.outcome(t, "none", None, 0, 0, 0.0) for t in self.tasks]

    def semantic(self, tok: int) -> List[Outcome]:
        return [
            self.outcome(t, "semantic@%d" % tok, self.prep[t.id].lexical, 0, tok,
                         self.prep[t.id].lexical_ms)
            for t in self.tasks
        ]

    def _pool(self, task: Task, hops: int, optimized: bool) -> List[Candidate]:
        prep = self.prep[task.id]
        if optimized:
            return select_context(prep.signatures, hops, prep.local)
        return [c for c in prep.ranked if c.hop <= hops]

    def structure(self, hops: int, tok: int, optimized: bool = False) -> List[Outcome]:
        name = "structure%s@%d/%d" % ("+opt" if optimized else "", hops, tok)
        return [
            self.outcome(t, name, self._pool(t, hops, optimized), hops, tok,
                         self.prep[t.id].struct_ms[hops])
            for t in self.tasks
        ]

    def hybrid(self, tok: int, hops: int = 2) -> List[Outcome]:
        outs = []
        for t in self.tasks:
            p = self.prep[t.id]
            fused = rrf(self._pool(t, hops, False), p.lexical)
            outs.append(self.outcome(t, "hybrid@%d" % tok, fused, hops, tok,
                                     p.struct_ms[hops] + p.lexical_ms))
        return outs

    def decisions(self, gate: Optional[Dict[str, bool]] = None,
                  fixed: Optional[Tuple[int, int]] = None) -> Dict[str, Decision]:
        """Per-task actions: heuristic or supplied gate; policy or fixed budget."""
        out: Dict[str, Decision] = {}
        for t in self.tasks:
            f = self.prep[t.id].features
            on = self.policy.gate(f) if gate is None else gate[t.id]
            if not on:
                out[t.id] = Decision(False)
            elif fixed is not None:
                out[t.id] = Decision(True, fixed[0], fixed[1])
            else:
                out[t.id] = self.policy.budget(f)
        return out

    def run_policy(self, name: str, decisions: Dict[str, Decision],
                   optimized: bool = True) -> List[Outcome]:
        outs = []
        for t in self.tasks:
            p = self.prep[t.id]
            d = decisions[t.id]
            # The policy always pays for its own state: one graph walk plus features.
            ms = p.struct_ms[self.policy.max_hops] + p.feature_ms
            if not d.retrieve:
                outs.append(self.outcome(t, name, None, 0, 0, ms))
                continue
            if d.hops > self.policy.max_hops:
                ms += p.struct_ms[d.hops]
            outs.append(self.outcome(t, name, self._pool(t, d.hops, optimized), d.hops, d.tok, ms))
        return outs

    def oracle(self) -> List[Outcome]:
        """Per-task best action by utility, chosen with the answer in hand. Upper bound."""
        options = [self.none()] + [
            self.structure(h, k, opt) for h in self.hop_actions for k in self.tok_actions
            for opt in (False, True)
        ]
        best = []
        for i in range(len(self.tasks)):
            o = max((opt[i] for opt in options), key=lambda o: (o.utility, -o.tokens))
            best.append(replace(o, system="oracle"))
        return best

    # -- learned gates ----------------------------------------------------

    def learned_scores(self, features: Sequence[str], on: Sequence[Outcome],
                       off: Sequence[Outcome]) -> Tuple[Dict[str, float], float]:
        """Logistic P(``on`` beats ``off`` on ES) per task, plus the decision threshold.
        Fit and threshold use dev tasks only."""
        X = [[self.prep[t.id].features[f] for f in features] for t in self.tasks]
        dev = self.ids("dev")
        model, threshold = fit_gate(
            [X[i] for i in dev],
            [int(on[i].es > off[i].es) for i in dev],
            [on[i].utility for i in dev],
            [off[i].utility for i in dev],
        )
        return {t.id: model.prob(x) for t, x in zip(self.tasks, X)}, threshold

    def learned_gate(self, features: Sequence[str], on: Sequence[Outcome],
                     off: Sequence[Outcome]) -> Dict[str, bool]:
        scores, threshold = self.learned_scores(features, on, off)
        return {k: v >= threshold for k, v in scores.items()}

    def random_gate(self, rate: float, fixed: Optional[Tuple[int, int]], split: str,
                    seeds: int = 20) -> Summary:
        """Random gate at a matched retrieval rate, averaged over seeds (ablation E)."""
        idx = self.ids(split)
        rows = []
        for s in range(seeds):
            rng = random.Random(self.seed * 1000 + s)
            gate = {t.id: rng.random() < rate for t in self.tasks}
            outs = self.run_policy("random", self.decisions(gate, fixed))
            rows.append(summarize("random", [outs[i] for i in idx]))
        keys = ("em", "es", "utility", "retrieval_rate", "tokens", "tokens_when_retrieved", "hops",
                "ms_p50", "ms_p95")
        return Summary(system="random", n=len(idx),
                       **{k: mean([getattr(r, k) for r in rows]) for k in keys})
