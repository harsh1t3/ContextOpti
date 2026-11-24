"""Writes ``presentation/``: charts, CSVs and a talking-points README for slides.

Everything comes from the same result dict as ``docs/results.md``, so the slides and the
report can never disagree.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

from . import charts
from .report import MAIN_ROWS

GATES = ["Graph rule (g_xf_edges)", "Learned, graph + chunk", "Learned, chunk only"]


def _csv(path: Path, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_presentation(res: Dict, cash: Dict, folder: Path, strict: Dict = None) -> List[str]:
    """Write the kit and return the files written, relative to ``folder``."""
    (folder / "charts").mkdir(parents=True, exist_ok=True)
    (folder / "data").mkdir(parents=True, exist_ok=True)
    rows, sweep, sel = res["rows"], res["sweep"], res["selectivity"]
    repos = ", ".join(n for n, r in res["repos"].items() if r["split"] == "test")

    order = [("No retrieval", "none"), ("Semantic RAG (always on)", "semantic"),
             ("Always-on structure", "structure"), ("Always-on hybrid", "hybrid"),
             ("Selective over chunks", "sel_chunks"), ("ContextOpti", "contextopti")]
    charts.bar_chart(
        folder / "charts" / "tokens_per_request.svg",
        "Context tokens sent per completion request",
        "Mean over %d held-out completion tasks (%s). Lower is cheaper." % (res["n"], repos),
        [label for label, _ in order], {"tokens": [rows[k]["tokens"] for _, k in order]},
        highlight=len(order) - 1, unit=" tok",
    )

    def pick(name: str):
        return [(s["tokens"], s["em"]) for s in sweep if s["system"] == name]

    charts.line_chart(
        folder / "charts" / "quality_vs_tokens.svg",
        "Exact match vs. context tokens (budget sweep 128-2048)",
        "Up and to the left is better. Each marker is one context budget.",
        "Context tokens per request", "Exact match",
        {"Semantic RAG": pick("Semantic RAG"), "Always-on structure": pick("Always-on structure"),
         "ContextOpti": pick("ContextOpti")},
        y_fmt="{:.2f}", reference={"No retrieval": [(0.0, rows["none"]["em"])]},
    )
    per_m = [r for r in cash["per_million_requests"] if r["baseline"] == "semantic"]
    charts.bar_chart(
        folder / "charts" / "cost_per_million_requests.svg",
        "Context cost per 1M completion requests (USD)",
        "Retrieved-context input tokens only, at list prices. Semantic RAG vs. ContextOpti.",
        [r["model"] for r in per_m],
        {"Semantic RAG (always on)": [r["baseline_usd_per_1m_requests"] for r in per_m],
         "ContextOpti": [r["contextopti_usd_per_1m_requests"] for r in per_m]},
        fmt="${:,.2f}", tick_fmt="${:,.0f}",
    )
    charts.line_chart(
        folder / "charts" / "selectivity.svg",
        "Which gate spends retrieval where it helps?",
        "EM gain over no retrieval when each gate opens for its top-q requests (same action).",
        "Retrieval rate (%)", "EM gain",
        {g: [(100 * p["rate"], p[g]["em_gain"]) for p in sel] for g in GATES},
        x_fmt="{:.0f}", y_fmt="{:+.4f}",
        reference={"Random": [(100 * p["rate"], p["Random"]["em_gain"]) for p in sel]},
    )

    _csv(folder / "data" / "main_table.csv",
         ["row", "system", "em", "es", "utility", "retrieval_rate", "context_tokens_per_request",
          "ms_p50", "ms_p95"],
         [[num, label.replace("*", ""), "%.4f" % rows[k]["em"], "%.4f" % rows[k]["es"],
           "%.4f" % rows[k]["utility"], "%.3f" % rows[k]["retrieval_rate"],
           "%.1f" % rows[k]["tokens"], "%.3f" % rows[k]["ms_p50"], "%.3f" % rows[k]["ms_p95"]]
          for num, label, k in MAIN_ROWS])
    _csv(folder / "data" / "budget_sweep.csv", ["system", "budget", "em", "es", "context_tokens"],
         [[s["system"], s["budget"], "%.4f" % s["em"], "%.4f" % s["es"], "%.1f" % s["tokens"]]
          for s in sweep])
    _csv(folder / "data" / "cost_savings.csv",
         ["baseline", "model", "usd_per_mtok", "baseline_tokens", "contextopti_tokens",
          "saved_tokens_per_request", "saved_pct_context", "saved_pct_prompt",
          "saved_usd_per_1m_requests"],
         [[r["baseline"], r["model"], r["usd_per_mtok"], "%.1f" % r["baseline_tokens"],
           "%.1f" % r["contextopti_tokens"], "%.1f" % r["saved_tokens_per_request"],
           "%.1f" % r["saved_pct_context"], "%.1f" % r["saved_pct_prompt"],
           "%.2f" % r["saved_usd_per_1m_requests"]] for r in cash["per_million_requests"]])
    _csv(folder / "data" / "selectivity.csv", ["retrieval_rate"] + GATES + ["Random"],
         [["%.2f" % p["rate"]] + ["%.5f" % p[g]["em_gain"] for g in GATES + ["Random"]]
          for p in sel])

    (folder / "README.md").write_text(readme(res, cash, strict), encoding="utf-8")
    return ["README.md", "charts/tokens_per_request.svg", "charts/quality_vs_tokens.svg",
            "charts/cost_per_million_requests.svg", "charts/selectivity.svg",
            "data/main_table.csv", "data/budget_sweep.csv", "data/cost_savings.csv",
            "data/selectivity.csv"]


def readme(res: Dict, cash: Dict, strict: Dict = None) -> str:
    rows = res["rows"]
    co, sem, none = rows["contextopti"], rows["semantic"], rows["none"]
    saved = sem["tokens"] - co["tokens"]
    by = {(r["baseline"], r["model"]): r for r in cash["per_million_requests"]}
    monthly = {(m["baseline"], m["model"]): m for m in cash["monthly"]}
    models = list(dict.fromkeys(r["model"] for r in cash["per_million_requests"]))
    sc = cash["scenario"]
    ci = {(c["a"], c["b"], c["metric"]): c for c in res["bootstrap"]}
    vs_none, vs_sem = ci[("contextopti", "none", "em")], ci[("contextopti", "semantic", "em")]
    repos = ", ".join(n for n, r in res["repos"].items() if r["split"] == "test")

    out = [
        "# ContextOpti - presentation kit",
        "",
        "Everything in this folder is generated by `services/ai/scripts/m5_pareto_and_table.py`",
        "in the same run as [`docs/results.md`](../docs/results.md). Re-run the script and every",
        "number, chart and CSV here updates together.",
        "",
        "## The one-slide summary",
        "",
        "Measured on %d line-completion tasks from real repositories held out while the policy" % res["n"],
        "was designed (%s)." % repos,
        "",
        "| | Without ContextOpti (semantic RAG, always on) | With ContextOpti |",
        "|---|---|---|",
        "| Requests that run retrieval | 100%% | %.0f%% |" % (100 * co["retrieval_rate"]),
        "| Context tokens per request | %.0f | %.0f (%.0f%% fewer) |" % (
            sem["tokens"], co["tokens"], 100 * saved / sem["tokens"]),
        "| Exact match | %.1f%% | %.1f%% |" % (100 * sem["em"], 100 * co["em"]),
        "| Edit similarity | %.3f | %.3f |" % (sem["es"], co["es"]),
    ]
    for m in models:
        r = by[("semantic", m)]
        out.append("| Context cost per 1M requests, %s | $%.2f | $%.2f |" % (
            m, r["baseline_usd_per_1m_requests"], r["contextopti_usd_per_1m_requests"]))
    out += [
        "",
        "With no retrieval at all, exact match is %.1f%%. Against no retrieval, ContextOpti changes"
        " exact match by %+.1f points (95%% CI %+.1f to %+.1f); against always-on semantic RAG by"
        " %+.1f points (95%% CI %+.1f to %+.1f)." % (
            100 * none["em"], 100 * vs_none["diff"], 100 * vs_none["lo"], 100 * vs_none["hi"],
            100 * vs_sem["diff"], 100 * vs_sem["lo"], 100 * vs_sem["hi"]),
        "",
        "## Tokens and money saved",
        "",
        "Savings count retrieved-context tokens only. The in-file prompt (about %.0f tokens per"
        % res["local_tokens"],
        "request) is the same with or without ContextOpti; the \"whole prompt\" column includes it.",
        "",
        "| Compared with | Model | Tokens saved per request | Context saved | Whole prompt saved"
        " | Saved per 1M requests |",
        "|---|---|---|---|---|---|",
    ]
    for r in cash["per_million_requests"]:
        out.append("| %s | %s | %.0f | %.0f%% | %.0f%% | $%.2f |" % (
            r["baseline"], r["model"], r["saved_tokens_per_request"], r["saved_pct_context"],
            r["saved_pct_prompt"], r["saved_usd_per_1m_requests"]))
    first = monthly[("semantic", models[0])]
    out += [
        "",
        "Example team (an assumption, set under `presentation.scenario` in",
        "`services/ai/configs/default.yaml`): %d developers x %d completions a day x %d workdays"
        % (sc["developers"], sc["completions_per_dev_per_day"], sc["workdays_per_month"]),
        "= %s requests a month. Against always-on semantic RAG, ContextOpti saves %s context"
        % ("{:,}".format(first["requests_per_month"]), "{:,.0f}".format(first["saved_tokens_per_month"])),
        "tokens a month: %s." % ", ".join(
            "$%.2f on %s" % (monthly[("semantic", m)]["saved_usd_per_month"], m) for m in models),
        "",
        "Prices are Anthropic list input prices per million tokens as of 2026-11-03 (%s)."
        % ", ".join("%s $%.2f" % (m, by[("semantic", m)]["usd_per_mtok"]) for m in models),
        "Check current prices before presenting. For rupees, multiply the dollar figures by the",
        "day's USD to INR rate.",
        "",
        "## Charts",
        "",
        "| File | Use it for |",
        "|---|---|",
        "| `charts/tokens_per_request.svg` | the headline: how much context each approach sends |",
        "| `charts/cost_per_million_requests.svg` | the same saving in dollars, per model |",
        "| `charts/quality_vs_tokens.svg` | the trade-off: quality against tokens across budgets |",
        "| `charts/selectivity.svg` | the research question: does the graph say *when* to retrieve? |",
        "",
        "The SVGs open in any browser (hover a mark for its value) and drop into PowerPoint,",
        "Google Slides or Keynote. The numbers behind each chart are in `data/*.csv`.",
        "",
        "## Suggested slide order",
        "",
        "1. **Problem.** Code assistants retrieve repository context on every request, at a fixed",
        "   budget. Most completions do not need it: %d of these %d tasks are fully local."
        % (res["categories"]["local"], res["n"]),
        "2. **Idea.** Decide per request whether to retrieve, where on the code graph, and how",
        "   much, from the repository graph around the cursor.",
        "3. **How.** Code graph (M1) -> ego-graph state at the cursor -> policy -> API signatures",
        "   of dependencies only -> token budget.",
        "4. **Headline.** `tokens_per_request.svg` and the summary table above.",
        "5. **Money.** `cost_per_million_requests.svg` and the team example.",
        "6. **Trade-off.** `quality_vs_tokens.svg`: what the saving costs in quality.",
        "7. **Research result.** `selectivity.svg` and the RQ verdicts in `docs/results.md`.",
        "8. **Limits.** The points below.",
        "",
        "## Say these out loud",
        "",
        "- Quality comes from a frozen, deterministic *mock* generator (a grounded oracle). It",
        "  measures whether the context supplies the names a completion needs, not a real model's",
        "  accuracy. Re-running with a real model is the next step.",
        "- Tasks are synthetic line completions cut from real code, not CrossCodeEval.",
        "- Token counts use a 4-characters-per-token estimate.",
        "- Dollar figures cover input tokens for retrieved context only.",
        "- The saving costs quality: exact match drops from %.1f%% (semantic RAG) to %.1f%%."
        % (100 * sem["em"], 100 * co["em"]),
    ]
    small = next((s for s in res["sweep"] if s["system"] == "Semantic RAG"
                  and s["budget"] == min(x["budget"] for x in res["sweep"])), None)
    if small:
        out.append(
            "- A plain RAG with a smaller fixed budget saves about as much: semantic RAG capped at"
            " %d tokens sends %.0f tokens per request at %.1f%% exact match (`data/budget_sweep.csv`)."
            " The per-request decision has not beaten a well-chosen constant here (RQ3 in"
            " `docs/results.md`)." % (small["budget"], small["tokens"], 100 * small["em"]))
    if strict:
        s = strict["rows"]
        out.append(
            "- With a stricter generator that cannot guess names from sub-tokens, ContextOpti"
            " reaches %.1f%% exact match on %.0f context tokens per request, against %.1f%% on %.0f"
            " for semantic RAG and %.1f%% with no retrieval." % (
                100 * s["contextopti"]["em"], s["contextopti"]["tokens"],
                100 * s["semantic"]["em"], s["semantic"]["tokens"], 100 * s["none"]["em"]))
    return "\n".join(out) + "\n"
