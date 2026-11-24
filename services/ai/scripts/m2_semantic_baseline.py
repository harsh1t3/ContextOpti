"""M2 -- semantic RAG baseline (README Phase 1) against no retrieval.

Usage (from the repository root):

    python services/ai/scripts/m2_semantic_baseline.py

Writes one row per task and system to ``outputs/m2_semantic.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from contextopti.config import load_config  # noqa: E402
from contextopti.eval.harness import Bench, summarize  # noqa: E402


def write_outcomes(path: Path, bench: Bench, runs) -> None:
    by_id = {t.id: t for t in bench.tasks}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "repo", "split", "category", "system", "retrieved", "hops", "budget",
                    "context_tokens", "es", "em", "utility", "ms"])
        for outs in runs:
            for o in outs:
                t = by_id[o.task]
                w.writerow([o.task, t.repo, bench.split[o.task], t.category, o.system, int(o.retrieved),
                            o.hops, o.budget, o.tokens, "%.4f" % o.es, int(o.em), "%.4f" % o.utility,
                            "%.3f" % o.ms])


def print_summary(bench: Bench, runs) -> None:
    for split in ("dev", "val", "test"):
        idx = bench.ids(split)
        print("\n[%s] %d tasks" % (split, len(idx)))
        for outs in runs:
            r = summarize(outs[0].system, [outs[i] for i in idx])
            print("  %-26s EM %.3f  ES %.3f  retrieves %3.0f%%  context tok/req %6.1f  p50 %.2fms" % (
                r.system, r.em, r.es, 100 * r.retrieval_rate, r.tokens, r.ms_p50))


def main() -> int:
    config = load_config()
    print("=== M2: semantic RAG baseline ===")
    bench = Bench(config)
    runs = [bench.none(), bench.semantic(int(config.require("semantic.tok")))]
    print_summary(bench, runs)
    out = config.path_for("paths.outputs") / "m2_semantic.csv"
    write_outcomes(out, bench, runs)
    print("\nwrote %s\nnext: M3 -- python services/ai/scripts/m3_always_on_structure.py" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
