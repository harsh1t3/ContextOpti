"""M3 -- always-on structure retrieval at a fixed (hops, tok).

Usage (from the repository root):

    python services/ai/scripts/m3_always_on_structure.py

Writes one row per task and system to ``outputs/m3_structure.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[1]
if str(AI_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_ROOT))

from contextopti.config import load_config  # noqa: E402
from contextopti.eval.harness import Bench  # noqa: E402
from m2_semantic_baseline import print_summary, write_outcomes  # noqa: E402


def main() -> int:
    config = load_config()
    print("=== M3: always-on structure retrieval ===")
    bench = Bench(config)
    hops, tok = int(config.require("structure.hops")), int(config.require("structure.tok"))
    runs = [bench.none(), bench.structure(hops, tok), bench.structure(hops, tok, optimized=True)]
    print_summary(bench, runs)
    out = config.path_for("paths.outputs") / "m3_structure.csv"
    write_outcomes(out, bench, runs)
    print("\nwrote %s\nnext: M4 -- python services/ai/scripts/m4_selective_policy.py" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
