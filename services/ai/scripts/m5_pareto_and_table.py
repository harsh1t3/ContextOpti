"""M5 -- the main comparison table, ablations, Pareto sweep, and the presentation kit.

Usage (from the repository root):

    python services/ai/scripts/m5_pareto_and_table.py
    python services/ai/scripts/m5_pareto_and_table.py --no-sensitivity   # skip the strict re-run

Writes:

* ``outputs/m5_main_table.md`` and ``outputs/m5_results.json`` (gitignored artifacts)
* ``docs/results.md`` -- the same report, committed so results are readable on GitHub
* ``presentation/`` -- charts, CSVs and talking points built from the same numbers
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from contextopti.config import REPO_ROOT, load_config  # noqa: E402
from contextopti.eval.harness import Bench  # noqa: E402
from contextopti.eval.presentation import write_presentation  # noqa: E402
from contextopti.eval.report import money, render_markdown, run_experiments, write_json  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M5: main table, sweeps, presentation kit")
    parser.add_argument("--no-sensitivity", action="store_true",
                        help="skip the strict-generator sensitivity re-run")
    parser.add_argument("--split", default="test", choices=("dev", "val", "test"))
    args = parser.parse_args(argv)

    started = time.perf_counter()
    config = load_config()
    print("=== M5: main table ===")
    bench = Bench(config)
    res = run_experiments(bench, args.split)
    cash = money(res, config.require("presentation.pricing_usd_per_mtok"),
                 config.require("presentation.scenario"))

    strict = None
    if not args.no_sensitivity:
        print("\nsensitivity: strict generator (no compositional name guessing)")
        config._data["generate"]["compositional"] = False
        strict = run_experiments(Bench(config, quiet=True), args.split)

    md = render_markdown(res, cash, strict)
    outputs = config.path_for("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "m5_main_table.md").write_text(md, encoding="utf-8")
    write_json(res, outputs / "m5_results.json")
    written = ["outputs/m5_main_table.md", "outputs/m5_results.json"]
    if args.split == "test":
        (REPO_ROOT / "docs" / "results.md").write_text(md, encoding="utf-8")
        kit = write_presentation(res, cash, REPO_ROOT / "presentation", strict)
        written += ["docs/results.md"] + ["presentation/" + f for f in kit]

    rows = res["rows"]
    print("\n%-44s %6s %6s %9s %10s" % ("system (%s, n=%d)" % (args.split, res["n"]), "EM", "ES",
                                         "retrieves", "tok/req"))
    for key in ("none", "semantic", "structure", "sel_chunks", "contextopti",
                "contextopti_learned", "hybrid", "oracle"):
        r = rows[key]
        print("%-44s %6.3f %6.3f %8.0f%% %10.1f" % (key, r["em"], r["es"], 100 * r["retrieval_rate"],
                                                    r["tokens"]))
    print("\nwrote:\n  " + "\n  ".join(written))
    print("done in %.0fs" % (time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
