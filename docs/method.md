# ContextOpti - method, design history and limitations

This document explains how the numbers in [`results.md`](results.md) were produced and how
the policy was designed. `results.md` is generated; this file is written by hand.

## 1. What runs

```text
repository --M1--> code graph (modules, classes, functions; contains/imports/calls/inherits)
cursor ----------> locus = innermost enclosing function
                   ego-graph walk from the locus (code after the cursor is invisible)
                   state features (graph g_*, chunk c_*)
policy ----------> (retrieve?, hops, tok)
optimizer -------> dependency-side API signatures that add names the prompt lacks
                   greedy packing under tok
generator -------> frozen mock (grounded oracle) -> EM / ES
```

| Milestone | Code | Output |
|---|---|---|
| M2 semantic baseline | `retrieve/semantic.py` (windows, Jaccard, BM25) | `outputs/m2_semantic.csv` |
| M3 always-on structure | `retrieve/structure.py`, `optimize/` | `outputs/m3_structure.csv` |
| M4 selective policy | `state/`, `policy/`, `train/` | `outputs/m4_decisions.jsonl` |
| M5 main table | `eval/harness.py`, `eval/report.py` | `docs/results.md`, `presentation/` |

Run them from the repository root:

```bash
.venv/Scripts/python services/ai/scripts/m2_semantic_baseline.py
.venv/Scripts/python services/ai/scripts/m3_always_on_structure.py
.venv/Scripts/python services/ai/scripts/m4_selective_policy.py
.venv/Scripts/python services/ai/scripts/m5_pareto_and_table.py   # about 5 minutes
```

## 2. What was taken from the literature

Method details were checked against the papers themselves (arXiv HTML), not recalled.

| Paper | What ContextOpti uses |
|---|---|
| RepoCoder (2303.12570) | 20-line windows, stride 10, query = last 20 lines, Jaccard similarity; ES = 1 - Lev / max length |
| CrossCodeEval (2310.11248) | BM25 option; cross-file context comes from other files only; 512-token context budget |
| Repoformer (2403.10059) | the "retrieval helps" label (ES gain > 0); 1024-token left context; selective retrieval over chunks is baseline row 4 |
| RepoFuse (2402.14323) | "rationale context": signatures, not bodies; only relations up to the cursor line |
| DraCo (2405.19782) | dependency-side relations (imports, bases, members) ahead of others |
| GraphCoder (2406.07003) | coarse-to-fine: graph candidates re-ranked by similarity with hop decay (tried after the test run; section 5) |
| RLCoder (2407.19487) | its "stop signal" is the same idea as the gate: an option to use no context |
| Adaptive-RAG (2403.14403) | a learned router choosing no / some retrieval from cheap features; the learned gate here |

Two facts from the papers set expectations. Repoformer reports that retrieval improves
20% or fewer of RepoEval instances and leaves over 60% unchanged; here retrieval helps
about 7% of development tasks. RepoCoder and CrossCodeEval do not state how ground-truth
leakage is prevented; here the current file is never retrieved from, and the graph walk
drops every edge that leaves current-file code at or after the cursor line.

## 3. Protocol

**Tasks.** CrossCodeEval cannot be downloaded in this environment, so tasks are cut from
real code, as `paper2_claim.md` section 7 pre-registers. A task is one statement line inside
a function: the prompt is the file before that line (last 1024 tokens), the reference is the
line. Lines with no identifier other than keywords are skipped. Up to 200 tasks per
repository, sampled with the config seed.

**Repositories.** Development: the toy fixture, PyYAML, pluggy and packaging, split by file
into *dev* (design and gate fitting) and *val*. Held-out test: pip (without `_vendor`),
pytest and networkx, never looked at while the policy was designed. Versions are recorded
in every report.

**Generator.** A frozen, deterministic grounded oracle (`contextopti/generate`). It is given
the reference line and re-emits it, keeping each identifier only if the prompt (local plus
retrieved context) shows it, Python supplies it, or it is an attribute of a non-repository
import. Unknown names become the closest name in the prompt. In the default
*compositional* mode a name also counts as known when all its sub-tokens appear in the
prompt, which makes retrieval harder to justify. A *strict* mode is reported as a
sensitivity check.

**Metrics.** EM, ES (character Levenshtein), context tokens per request (4 characters per
token), retrieval rate, wall-clock latency of the stages a system runs, and utility =
ES - 0.15 x tokens / 2048. Paired bootstrap (1000 resamples) gives 95% intervals.

## 4. Design history (dev split only)

Everything below was measured on the dev split before the test split was scored.

**Retrieval rarely helps.** Always-on structure retrieval (hops 2, 512 tokens) raised ES on
35 of 485 dev tasks and never lowered it.

**Gate signal.** Candidate gates, P(help) is the share of gated tasks where retrieval helps:

| Gate | Retrieval rate | P(help) | Helped tasks caught |
|---|---|---|---|
| cross-file callee before the cursor | 13% | 0.23 | 14 / 35 |
| imported repository symbol used in the body | 26% | 0.19 | 24 / 35 |
| either (adopted: `g_xf_edges >= 1`) | 28% | 0.18 | 24 / 35 |
| any non-stdlib import in the file | 24% | 0.13 | 15 / 35 |
| `self.` used in the body | 44% | 0.10 | 22 / 35 |

The base rate is 0.07.

**Context pool.** For the 51 dev cross-file tasks, the share whose missing names appear in
the pool, against the pool's size:

| Pool | Recall hop 1 | Recall hop 2 | Median tokens hop 2 |
|---|---|---|---|
| full units, all directions | 22 / 51 | 43 / 51 | 6552 |
| signatures, all directions | 19 / 51 | 32 / 51 | 4218 |
| signatures, dependency side, new names only (adopted) | 19 / 51 | 32 / 51 | 3879 |

Pools are far larger than any budget, so ranking decides what is sent. Re-ranking the pool
by query similarity with hop decay (gamma 1, 0.5, 0.1) changed dev ES by less than 0.003
and was not adopted.

**Budget.** Behind the adopted gate: fixed hops 2 / 256 tokens gave utility 0.9530; 512 tokens
0.9499; "fit the hop-1 pool" 0.9462; 256 tokens when the body already calls another file and
128 otherwise 0.9533 (adopted). The differences are within noise, which already suggested
RQ3 would come out negative.

## 5. After the test run

The test run showed that on the held-out repositories semantic RAG beats always-on
structure (cross-file EM 0.252 against 0.092), the reverse of the development repositories.
Diagnosis on the test split: the full graph neighbourhood (hop 3) contains every missing
name for 112 of 119 cross-file tasks, the lexical top 10 for 44, so the graph's recall is not
the problem; its ranking within a large ring is.

GraphCoder-style re-ranking of graph candidates by query similarity was then tried on the
test split, which from that point is development data:

| Context at 512 tokens | EM on test (n=600) |
|---|---|
| semantic RAG | 0.782 |
| graph, hop order (M3) | 0.758 |
| graph, re-ranked, gamma 1 | 0.777 |
| graph, re-ranked, gamma 0.5 | 0.773 |
| fusion of re-ranked graph and semantic | 0.773 |

No variant beats semantic RAG at equal tokens on the large repositories, while hop order
wins on the small ones. None was adopted, so `results.md` reports the policy exactly as
frozen before the test run. Any later policy needs a fresh held-out set (for example
pip's vendored packages, which every run here excludes).

## 6. Limitations

- **Mock generator.** Quality measures whether the prompt supplies the needed names. It
  cannot be distracted by irrelevant context, so it cannot show the "retrieval hurts" cases
  Repoformer reports, and it may over- or under-state what a real model gains.
- **Generic names.** Some "cross-file" tasks need only a common variable name (`i`, `paths`)
  that happens to occur in another file; lexical retrieval of similar code supplies those
  easily, which favours semantic RAG.
- **Static resolution.** The graph links a call only when its target can be named
  statically. Untyped parameters and dynamic dispatch, common in large codebases, are
  invisible to it.
- **Instance attributes.** Class skeletons keep class-level fields and method signatures
  but not `self.x = ...` assignments inside `__init__`, so attribute names reach the
  prompt only through full bodies.
- **Tokens and money.** Tokens are estimated at 4 characters each; dollar figures cover
  retrieved-context input tokens at list prices and an assumed team size.
- **Latency.** Measured in-process in Python on one machine; the lexical scan is not
  indexed for Jaccard, which inflates semantic RAG's latency.

## 7. Next steps

1. Run the frozen pipeline with a real model behind the provider slot and compare its
   numbers with the mock's.
2. Add instance attributes to class skeletons and re-rank large rings, then evaluate once on
   a fresh held-out set.
3. Obtain CrossCodeEval and replace the synthetic tasks.
4. M6: tree-sitter JavaScript/TypeScript analyzer behind the same schema.
