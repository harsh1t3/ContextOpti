"""M5: run every row, ablation and sweep, and render the results.

:func:`run_experiments` produces one plain dict (JSON-serializable) holding every number
the report, the CSVs and the presentation charts use, so all three always agree.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from typing import Dict, List, Sequence

from ..policy import Decision
from .harness import CHUNK_ONLY, GRAPH_AND_CHUNK, Bench, Outcome, summarize
from .metrics import mean, paired_bootstrap

MAIN_ROWS = [
    ("1", "No retrieval", "none"),
    ("2", "Semantic RAG (always on)", "semantic"),
    ("3", "Always-on structure", "structure"),
    ("4", "Selective over chunks (Repoformer-style)", "sel_chunks"),
    ("5", "**ContextOpti** (heuristic policy)", "contextopti"),
    ("5b", "ContextOpti, learned gate (graph + chunk features)", "contextopti_learned"),
    ("6", "Always-on hybrid (ablation)", "hybrid"),
    ("-", "Oracle: best structure action per task by utility, answer in hand", "oracle"),
]
ABLATIONS = [
    ("A", "Full policy (= row 5)", "contextopti"),
    ("B", "Gate only: policy gate, fixed hops=2 / tok=512", "abl_gate_only"),
    ("C", "Budget only: always retrieve, policy hops/tok", "abl_budget_only"),
    ("D", "No graph features: learned gate on chunk features", "abl_chunk_gate"),
    ("D'", "Learned gate on graph + chunk features (= row 5b)", "contextopti_learned"),
    ("E", "Random gate at A's retrieval rate (20 seeds)", "abl_random"),
    ("F", "A without the context optimizer (full bodies, all directions)", "abl_no_optimizer"),
]
CATEGORIES = ("local", "cross_file", "in_file", "novel")


def _sub(outs: Sequence[Outcome], idx: Sequence[int]) -> List[Outcome]:
    return [outs[i] for i in idx]


def _row(name: str, outs: Sequence[Outcome], idx: Sequence[int]) -> Dict:
    return asdict(summarize(name, _sub(outs, idx)))


def run_experiments(b: Bench, split: str = "test") -> Dict:
    cfg = b.cfg
    sem_tok = int(cfg.require("semantic.tok"))
    st_hops, st_tok = int(cfg.require("structure.hops")), int(cfg.require("structure.tok"))
    idx = b.ids(split)

    out: Dict[str, List[Outcome]] = {}
    out["none"] = b.none()
    out["semantic"] = b.semantic(sem_tok)
    out["structure"] = b.structure(st_hops, st_tok)
    out["hybrid"] = b.hybrid(sem_tok)
    policy = b.decisions()
    out["contextopti"] = b.run_policy("contextopti", policy)
    out["abl_budget_only"] = b.run_policy("budget_only", b.decisions({t.id: True for t in b.tasks}))
    out["abl_gate_only"] = b.run_policy("gate_only", b.decisions(None, (st_hops, st_tok)))
    out["abl_no_optimizer"] = b.run_policy("no_optimizer", policy, optimized=False)

    # Learned gates: fit on dev, scored everywhere. Row 4 gates the lexical retriever
    # (it needs the lexical search for its own confidence feature, so it always pays that
    # latency); D and D' gate the same policy action and differ only in their features.
    chunk_gate_sem = b.learned_gate(CHUNK_ONLY, out["semantic"], out["none"])
    out["sel_chunks"] = [
        b.outcome(t, "sel_chunks", b.prep[t.id].lexical if chunk_gate_sem[t.id] else None, 0,
                  sem_tok, b.prep[t.id].lexical_ms)
        for t in b.tasks
    ]
    graph_scores, graph_thr = b.learned_scores(GRAPH_AND_CHUNK, out["abl_budget_only"], out["none"])
    chunk_scores, chunk_thr = b.learned_scores(CHUNK_ONLY, out["abl_budget_only"], out["none"])
    out["contextopti_learned"] = b.run_policy(
        "learned", b.decisions({k: v >= graph_thr for k, v in graph_scores.items()}))
    out["abl_chunk_gate"] = b.run_policy(
        "chunk_gate", b.decisions({k: v >= chunk_thr for k, v in chunk_scores.items()}))
    out["oracle"] = b.oracle()

    rows = {k: _row(k, v, idx) for k, v in out.items()}
    rate = rows["contextopti"]["retrieval_rate"]
    rows["abl_random"] = asdict(b.random_gate(rate, None, split))

    res: Dict = {"split": split, "n": len(idx), "rows": rows}

    # RQ3: the policy's per-request budget against every fixed (hops, tok) behind the
    # same gate and the same context optimizer.
    grid = []
    for h in b.hop_actions:
        for k in b.tok_actions:
            r = _row("gate+%d/%d" % (h, k), b.run_policy("g", b.decisions(None, (h, k))), idx)
            r.update(hops_fixed=h, tok_fixed=k)
            grid.append(r)
    a = rows["contextopti"]
    res["rq3_grid"] = grid
    res["rq3_dominating"] = [
        g for g in grid
        if g["em"] >= a["em"] and g["tokens"] <= a["tokens"]
        and (g["em"] > a["em"] or g["tokens"] < a["tokens"])
    ]

    # Pareto sweep over the context budget.
    sweep = []
    for k in cfg.require("eval.sweep_tok"):
        k = int(k)
        scaled = {
            tid: Decision(True, d.hops, max(1, d.tok * k // 256)) if d.retrieve else d
            for tid, d in policy.items()
        }
        for name, outs in (
            ("Semantic RAG", b.semantic(k)),
            ("Always-on structure", b.structure(st_hops, k)),
            ("Always-on hybrid", b.hybrid(k)),
            ("Always-on structure + optimizer", b.structure(st_hops, k, optimized=True)),
            ("ContextOpti", b.run_policy("co", scaled)),
        ):
            r = _row(name, outs, idx)
            r["budget"] = k
            sweep.append(r)
    res["sweep"] = sweep

    # RQ2 at matched retrieval rates: gate the same action (the policy's budget) by each
    # score, opening it for the top-q fraction of tasks. Random's expectation is exact.
    on, off = out["abl_budget_only"], out["none"]
    gain_em = {i: on[i].em - off[i].em for i in idx}
    gain_es = {i: on[i].es - off[i].es for i in idx}
    tie = random.Random(b.seed)
    order_noise = {i: tie.random() for i in idx}
    scorers = {
        "Graph rule (g_xf_edges)": {i: b.prep[b.tasks[i].id].features["g_xf_edges"] for i in idx},
        "Learned, graph + chunk": {i: graph_scores[b.tasks[i].id] for i in idx},
        "Learned, chunk only": {i: chunk_scores[b.tasks[i].id] for i in idx},
    }
    curves = []
    for q in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        n_on = round(q * len(idx))
        point = {"rate": q}
        for name, score in scorers.items():
            top = sorted(idx, key=lambda i: (-score[i], order_noise[i]))[:n_on]
            point[name] = {"em_gain": sum(gain_em[i] for i in top) / len(idx),
                           "es_gain": sum(gain_es[i] for i in top) / len(idx)}
        point["Random"] = {"em_gain": q * mean(list(gain_em.values())),
                           "es_gain": q * mean(list(gain_es.values()))}
        curves.append(point)
    res["selectivity"] = curves

    # RQ4: per category, and per repository.
    by_cat = {}
    for cat in CATEGORIES:
        ci = [i for i in idx if b.tasks[i].category == cat]
        if ci:
            by_cat[cat] = {k: _row(k, out[k], ci) for k in
                           ("none", "semantic", "structure", "sel_chunks", "contextopti")}
    res["by_category"] = by_cat
    by_repo = {}
    for repo in sorted({b.tasks[i].repo for i in idx}):
        ri = [i for i in idx if b.tasks[i].repo == repo]
        by_repo[repo] = {k: _row(k, out[k], ri) for k in
                         ("none", "semantic", "structure", "contextopti")}
        by_repo[repo]["_version"] = b.repos[repo].version
    res["by_repo"] = by_repo

    # Paired bootstrap intervals on the test tasks.
    cis = []
    for left, right in (("contextopti", "none"), ("contextopti", "semantic"),
                        ("contextopti", "structure"), ("contextopti", "sel_chunks"),
                        ("contextopti_learned", "sel_chunks"),
                        ("contextopti_learned", "abl_chunk_gate")):
        for metric in ("em", "utility"):
            d, lo, hi = paired_bootstrap([getattr(o, metric) for o in _sub(out[left], idx)],
                                         [getattr(o, metric) for o in _sub(out[right], idx)],
                                         n=1000, seed=b.seed)
            cis.append({"a": left, "b": right, "metric": metric, "diff": d, "lo": lo, "hi": hi})
    res["bootstrap"] = cis

    res["local_tokens"] = mean([b.prep[b.tasks[i].id].local_tokens for i in idx])
    res["categories"] = {c: sum(1 for i in idx if b.tasks[i].category == c) for c in CATEGORIES}
    res["splits"] = {s: len(b.ids(s)) for s in ("dev", "val", "test")}
    res["repos"] = {n: {"version": r.version, "files": len(r.sources), "nodes": len(r.graph),
                        "edges": len(r.graph.edges),
                        "tasks": sum(1 for t in b.tasks if t.repo == n),
                        "split": "test" if any(b.split[t.id] == "test" for t in b.tasks
                                               if t.repo == n) else "dev/val"}
                    for n, r in b.repos.items()}
    res["dev_val"] = {s: {k: _row(k, out[k], b.ids(s)) for k in
                          ("none", "semantic", "structure", "sel_chunks", "contextopti",
                           "contextopti_learned", "oracle")}
                      for s in ("dev", "val")}
    res["generator"] = {"name": b.generator.name, "compositional": b.generator.compositional}
    res["lambda"], res["T_max"] = b.lam, b.t_max
    res["outcomes"] = {k: [asdict(o) for o in v] for k, v in out.items()}
    return res


def money(res: Dict, prices: Dict[str, float], scenario: Dict) -> Dict:
    """Turn context-token savings into USD, per million requests and for a scenario."""
    rows = res["rows"]
    ours = rows["contextopti"]["tokens"]
    per_m = []
    for base in ("semantic", "structure", "hybrid"):
        saved = rows[base]["tokens"] - ours
        for model, usd in prices.items():
            per_m.append({
                "baseline": base, "model": model, "usd_per_mtok": usd,
                "baseline_tokens": rows[base]["tokens"], "contextopti_tokens": ours,
                "saved_tokens_per_request": saved,
                "saved_pct_context": 100 * saved / rows[base]["tokens"] if rows[base]["tokens"] else 0,
                "saved_pct_prompt": 100 * saved / (rows[base]["tokens"] + res["local_tokens"]),
                "baseline_usd_per_1m_requests": rows[base]["tokens"] * usd,
                "contextopti_usd_per_1m_requests": ours * usd,
                "saved_usd_per_1m_requests": saved * usd,
            })
    requests = (scenario["developers"] * scenario["completions_per_dev_per_day"]
                * scenario["workdays_per_month"])
    monthly = [
        {"baseline": r["baseline"], "model": r["model"], "requests_per_month": requests,
         "saved_tokens_per_month": r["saved_tokens_per_request"] * requests,
         "saved_usd_per_month": r["saved_tokens_per_request"] * requests * r["usd_per_mtok"] / 1e6}
        for r in per_m
    ]
    return {"per_million_requests": per_m, "scenario": dict(scenario), "monthly": monthly}


# -- rendering ---------------------------------------------------------------


def _f(x: float, d: int = 3) -> str:
    return ("%." + str(d) + "f") % x


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _metrics_row(label: str, r: Dict, ref_tokens: float) -> List[str]:
    saved = "%+.0f%%" % (100 * (r["tokens"] - ref_tokens) / ref_tokens) if ref_tokens else "-"
    return [label, _f(r["em"]), _f(r["es"]), _f(r["utility"], 4), "%.0f%%" % (100 * r["retrieval_rate"]),
            "%.0f" % r["tokens"], saved, "%.2f / %.2f" % (r["ms_p50"], r["ms_p95"])]


METRIC_HEADER = ["System", "EM", "ES", "Utility", "Retrieves", "Context tok/req",
                 "vs. semantic RAG", "ms p50 / p95"]


def render_markdown(res: Dict, cash: Dict, strict: Dict = None) -> str:
    rows = res["rows"]
    ref = rows["semantic"]["tokens"]
    out = ["# ContextOpti - M5 results", ""]
    where = {
        "test": "every task from the held-out repositories, never used while designing the policy",
        "val": "development repositories; looked at during development",
        "dev": "development repositories; the policy was designed and the gates fit here",
    }[res["split"]]
    out.append(
        "Generated by `services/ai/scripts/m5_pareto_and_table.py`. Split: **%s** (%d tasks: "
        "%s). Generator: `%s` (compositional=%s), frozen for every row. Utility = ES - %.2f x "
        "context tokens / %d. Local (in-file) prompt: %.0f tokens per request on average, "
        "identical for every system and not counted below." % (
            res["split"], res["n"], where, res["generator"]["name"],
            res["generator"]["compositional"], res["lambda"], res["T_max"], res["local_tokens"]))
    out += ["", "## Repositories", ""]
    out.append(_table(["Repo", "Version", "Files", "Nodes", "Edges", "Tasks", "Role"], [
        [n, r["version"], str(r["files"]), str(r["nodes"]), str(r["edges"]), str(r["tasks"]),
         "held-out test" if r["split"] == "test" else "dev / val"]
        for n, r in res["repos"].items()]))
    out.append("")
    out.append("Task categories on %s: %s." % (res["split"], ", ".join(
        "%s %d" % (k, v) for k, v in res["categories"].items())))

    out += ["", "## Verdicts", ""]
    for v in verdicts(res):
        out += [v, ""]
    out += ["Method, design history and limitations: [`docs/method.md`](method.md).", ""]

    out += ["", "## Main table (%s)" % res["split"], ""]
    out.append(_table(METRIC_HEADER, [_metrics_row("%s. %s" % (n, label), rows[key], ref)
                                      for n, label, key in MAIN_ROWS]))

    out += ["", "## Policy ablations (%s)" % res["split"], ""]
    out.append(_table(METRIC_HEADER, [_metrics_row("%s. %s" % (n, label), rows[key], ref)
                                      for n, label, key in ABLATIONS]))

    out += ["", "## RQ2 - gain at matched retrieval rates (%s)" % res["split"], "",
            "Every gate opens the same action (the policy's budget) for its top-q tasks. "
            "Cells are EM gain over no retrieval, averaged over all tasks.", ""]
    names = [k for k in res["selectivity"][0] if k != "rate"]
    out.append(_table(["Retrieval rate"] + names, [
        ["%.0f%%" % (100 * p["rate"])] + ["%+.4f" % p[n]["em_gain"] for n in names]
        for p in res["selectivity"]]))

    out += ["", "## RQ3 - per-request budget vs. every fixed (hops, tok) behind the same gate", ""]
    a = rows["contextopti"]
    out.append(_table(["hops", "tok", "EM", "ES", "Utility", "Context tok/req"], [
        [str(g["hops_fixed"]), str(g["tok_fixed"]), _f(g["em"]), _f(g["es"]), _f(g["utility"], 4),
         "%.0f" % g["tokens"]] for g in res["rq3_grid"]] + [
        ["policy", "policy", _f(a["em"]), _f(a["es"]), _f(a["utility"], 4), "%.0f" % a["tokens"]]]))
    dom = res["rq3_dominating"]
    out.append("")
    out.append("Fixed settings that Pareto-dominate the policy on (EM, tokens): %s." % (
        ", ".join("%d/%d" % (g["hops_fixed"], g["tok_fixed"]) for g in dom) if dom else "none"))

    out += ["", "## Budget sweep - quality vs. context tokens (%s)" % res["split"], ""]
    out.append(_table(["System", "Budget", "EM", "ES", "Context tok/req"], [
        [s["system"], str(s["budget"]), _f(s["em"]), _f(s["es"]), "%.0f" % s["tokens"]]
        for s in res["sweep"]]))

    out += ["", "## RQ4 - by task category (%s, EM)" % res["split"], ""]
    keys = ("none", "semantic", "structure", "sel_chunks", "contextopti")
    out.append(_table(["Category", "n"] + list(keys) + ["ContextOpti retrieves"], [
        [cat, str(v["none"]["n"])] + [_f(v[k]["em"]) for k in keys]
        + ["%.0f%%" % (100 * v["contextopti"]["retrieval_rate"])]
        for cat, v in res["by_category"].items()]))

    out += ["", "## By repository (%s)" % res["split"], ""]
    out.append(_table(["Repo", "EM none", "EM semantic", "EM structure", "EM ContextOpti",
                       "tok semantic", "tok ContextOpti"], [
        [repo, _f(v["none"]["em"]), _f(v["semantic"]["em"]), _f(v["structure"]["em"]),
         _f(v["contextopti"]["em"]), "%.0f" % v["semantic"]["tokens"],
         "%.0f" % v["contextopti"]["tokens"]]
        for repo, v in res["by_repo"].items()]))

    out += ["", "## Paired bootstrap, 95%% intervals (%s, 1000 resamples)" % res["split"], ""]
    out.append(_table(["A", "B", "Metric", "A - B", "95% CI"], [
        [c["a"], c["b"], c["metric"], "%+.4f" % c["diff"], "[%+.4f, %+.4f]" % (c["lo"], c["hi"])]
        for c in res["bootstrap"]]))

    out += ["", "## Tokens and money", ""]
    out.append(_table(["Baseline", "Model", "$ / MTok in", "Baseline tok/req", "ContextOpti tok/req",
                       "Context saved", "Whole prompt saved", "Saved $ / 1M requests"], [
        [r["baseline"], r["model"], "%.2f" % r["usd_per_mtok"], "%.0f" % r["baseline_tokens"],
         "%.0f" % r["contextopti_tokens"], "%.0f%%" % r["saved_pct_context"],
         "%.0f%%" % r["saved_pct_prompt"], "$%.2f" % r["saved_usd_per_1m_requests"]]
        for r in cash["per_million_requests"]]))
    sc = cash["scenario"]
    out.append("")
    out.append("Scenario (an assumption, edit `presentation.scenario` in the config): %d developers x "
               "%d completions/day x %d workdays = %s requests/month." % (
                   sc["developers"], sc["completions_per_dev_per_day"], sc["workdays_per_month"],
                   "{:,}".format(cash["monthly"][0]["requests_per_month"])))

    if strict:
        out += ["", "## Sensitivity - strict generator (no compositional guessing)", ""]
        sr = strict["rows"]
        out.append(_table(METRIC_HEADER, [_metrics_row("%s. %s" % (n, label), sr[key],
                                                       sr["semantic"]["tokens"])
                                          for n, label, key in MAIN_ROWS]))

    out += ["", "## Development splits (for transparency; not headline numbers)", ""]
    for s, rr in res["dev_val"].items():
        out.append("**%s** (%d tasks)" % (s, rr["none"]["n"]))
        out.append("")
        out.append(_table(METRIC_HEADER, [_metrics_row(k, v, rr["semantic"]["tokens"])
                                          for k, v in rr.items()]))
        out.append("")
    return "\n".join(out) + "\n"


def verdicts(res: Dict) -> List[str]:
    """RQ1-RQ3 read mechanically off the numbers, against the falsification conditions
    pre-registered in ``docs/paper2_claim.md`` section 6."""
    rows = res["rows"]
    ci = {(c["a"], c["b"], c["metric"]): c for c in res["bootstrap"]}
    a, st = rows["contextopti"], rows["structure"]

    def interval(key):
        c = ci[key]
        return "%+.4f [%+.4f, %+.4f]" % (c["diff"], c["lo"], c["hi"])

    def sign(key):
        c = ci[key]
        return "higher" if c["lo"] > 0 else "lower" if c["hi"] < 0 else "indistinguishable"

    em_st = ci[("contextopti", "structure", "em")]
    rq1 = (
        "**RQ1 (selectivity on a code graph).** ContextOpti sends %.0f context tokens per request "
        "against %.0f for always-on structure (%.0f%% fewer) and retrieves on %.0f%% of requests. "
        "Its EM is %s than always-on structure: %s. " % (
            a["tokens"], st["tokens"], 100 * (1 - a["tokens"] / st["tokens"]) if st["tokens"] else 0,
            100 * a["retrieval_rate"], sign(("contextopti", "structure", "em")),
            interval(("contextopti", "structure", "em"))))
    rq1 += ("Quality is matched at lower cost: supported." if em_st["hi"] >= 0 else
            "Always-on structure buys real quality with those tokens, so 'match quality at lower "
            "cost' is **not** supported; the policy is a cheaper point on the trade-off, and its "
            "utility (ES - lambda x cost) is %s: %s." % (
                sign(("contextopti", "structure", "utility")),
                interval(("contextopti", "structure", "utility"))))

    sel = res["selectivity"]
    auc = {g: sum(p[g]["em_gain"] for p in sel[:-1]) / (len(sel) - 1)
           for g in ("Graph rule (g_xf_edges)", "Learned, graph + chunk", "Learned, chunk only", "Random")}
    rq2 = (
        "**RQ2 (does graph state carry the decision signal?).** Mean EM gain over the matched "
        "retrieval rates below 100%%: graph rule %+.4f, learned graph + chunk %+.4f, learned "
        "chunk-only %+.4f, random %+.4f. Same action, gate features only differ: learned "
        "graph + chunk minus chunk-only, utility %s. " % (
            auc["Graph rule (g_xf_edges)"], auc["Learned, graph + chunk"],
            auc["Learned, chunk only"], auc["Random"],
            interval(("contextopti_learned", "abl_chunk_gate", "utility"))))
    c = ci[("contextopti_learned", "abl_chunk_gate", "utility")]
    gap = (max(auc["Graph rule (g_xf_edges)"], auc["Learned, graph + chunk"])
           - auc["Learned, chunk only"]) * res["n"]
    if c["lo"] > 0:
        rq2 += "Graph features select better than chunk features: supported."
    elif c["hi"] < 0:
        rq2 += "Chunk features select better: falsified, per section 6."
    else:
        rq2 += ("Inconclusive: the best graph gate's edge over chunk-only is about %.1f exact "
                "matches out of %d tasks, inside the noise. Neither supported nor falsified." % (
                    gap, res["n"]))

    dom = res["rq3_dominating"]
    rq3 = ("**RQ3 (is per-request budget worth it?).** %s" % (
        "No fixed (hops, tok) behind the same gate dominates the policy on (EM, tokens): supported."
        if not dom else
        "Fixed settings %s match or beat the policy on both EM and tokens, so a single tuned "
        "constant suffices here: a negative result, reported as such." % ", ".join(
            "%d/%d" % (g["hops_fixed"], g["tok_fixed"]) for g in dom)))

    cats = res["by_category"]
    parts = []
    if "local" in cats:
        parts.append("on local tasks (n=%d) retrieval cannot help by construction, yet ContextOpti "
                     "retrieves on %.0f%% of them (always-on systems: 100%%)" % (
                         cats["local"]["none"]["n"],
                         100 * cats["local"]["contextopti"]["retrieval_rate"]))
    if "cross_file" in cats:
        v = cats["cross_file"]
        parts.append("on cross-file tasks (n=%d) it retrieves on %.0f%% and reaches EM %.3f, against "
                     "%.3f for semantic RAG and %.3f for always-on structure" % (
                         v["none"]["n"], 100 * v["contextopti"]["retrieval_rate"],
                         v["contextopti"]["em"], v["semantic"]["em"], v["structure"]["em"]))
    text = "; ".join(parts)
    rq4 = "**RQ4 (where does it help?).** " + text[:1].upper() + text[1:] + "."
    return [rq1, rq2, rq3, rq4]


def write_json(res: Dict, path) -> None:
    slim = {k: v for k, v in res.items() if k != "outcomes"}
    path.write_text(json.dumps(slim, indent=2, sort_keys=True), encoding="utf-8")
