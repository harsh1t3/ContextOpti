# ContextOpti research core

Python implementation of the research claim in
[`docs/paper2_claim.md`](../../docs/paper2_claim.md): **structure-conditioned selective
and budgeted context selection**.

## Setup

```bash
# from the repository root
python -m venv .venv
.venv/Scripts/python -m pip install -e services/ai[dev]     # Windows
# source .venv/bin/activate && pip install -e services/ai[dev]   # Linux / macOS
```

`networkx` and `pyyaml` are the only hard dependencies; M2-M5 use the standard library
only. No Postgres, pgvector, Redis, or Neo4j is required for M1-M5. The evaluation also
indexes installed packages (PyYAML, pluggy, packaging, pip, pytest, networkx); the
`[dev]` extra plus `networkx` provide all of them.

## Milestones

| Milestone | Command | Output |
|-----------|---------|--------|
| M1 graph index | `python services/ai/scripts/m1_build_graph.py` | `outputs/m1_graph.json` |
| M2 semantic baseline | `python services/ai/scripts/m2_semantic_baseline.py` | `outputs/m2_semantic.csv` |
| M3 always-on structure | `python services/ai/scripts/m3_always_on_structure.py` | `outputs/m3_structure.csv` |
| M4 selective policy | `python services/ai/scripts/m4_selective_policy.py` | `outputs/m4_decisions.jsonl` |
| M5 main table | `python services/ai/scripts/m5_pareto_and_table.py` | `outputs/m5_main_table.md`, `docs/results.md`, `presentation/` |

All five are implemented. M5 takes about five minutes; results are in
[`docs/results.md`](../../docs/results.md) and the method in
[`docs/method.md`](../../docs/method.md).

## Tests

```bash
.venv/Scripts/python -m pytest services/ai/tests -q
```

Tests never touch the network; the generator is a deterministic mock.

## Layout

```text
contextopti/
  index/      AST parsing + code graph                    (M1)
  retrieve/   graph walk + lexical (Jaccard/BM25) chunks  (M2, M3)
  optimize/   token counting + budget packing             (M3)
  state/      ego-graph and chunk features at the cursor  (M4)
  policy/     retrieve? hops? tok? + context selection    (M4, the contribution)
  train/      learned gate (logistic, dev split)          (M4)
  rank/       reciprocal rank fusion                      (M5, ablation only)
  generate/   frozen grounded-oracle mock generator       (M2-M5)
  eval/       tasks, harness, metrics, reports, charts    (M2-M5)
```

Configuration lives in [`configs/default.yaml`](configs/default.yaml); override the path
with the `CONTEXTOPTI_CONFIG` environment variable.
