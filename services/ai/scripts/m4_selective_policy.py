"""M4 -- the selective, budgeted policy: one decision record per task.

Usage (from the repository root):

    python services/ai/scripts/m4_selective_policy.py

Writes ``outputs/m4_decisions.jsonl``: the state features the policy saw, its
``(retrieve, hops, tok)`` decision, and what that decision bought.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from contextopti.config import load_config  # noqa: E402
from contextopti.eval.harness import Bench  # noqa: E402
from m2_semantic_baseline import print_summary  # noqa: E402


def main() -> int:
    config = load_config()
    print("=== M4: selective / budgeted policy ===")
    bench = Bench(config)
    decisions = bench.decisions()
    runs = [bench.none(), bench.run_policy("contextopti", decisions)]
    print_summary(bench, runs)
    out = config.path_for("paths.outputs") / "m4_decisions.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for task, outcome in zip(bench.tasks, runs[1]):
            d = decisions[task.id]
            fh.write(json.dumps({
                "task": task.id, "split": bench.split[task.id], "category": task.category,
                "target": task.target, "decision": {"retrieve": d.retrieve, "hops": d.hops, "tok": d.tok},
                "features": bench.prep[task.id].features,
                "context_tokens": outcome.tokens, "es": outcome.es, "em": outcome.em,
            }, sort_keys=True) + "\n")
    print("\nwrote %s\nnext: M5 -- python services/ai/scripts/m5_pareto_and_table.py" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
