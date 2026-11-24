"""ContextOpti research core.

Structure-conditioned selective and budgeted context selection for LLM code
completion. See ``docs/paper2_claim.md`` for the locked research claim.

Subpackage map, in the order the inference loop runs them:

* :mod:`contextopti.index`     -- AST parsing and repository graph construction (M1)
* :mod:`contextopti.state`     -- cursor + ego-graph state encoding (M4)
* :mod:`contextopti.policy`    -- (retrieve?, hops, tok) decision -- the contribution (M4)
* :mod:`contextopti.retrieve`  -- structural and lexical (semantic baseline) retrieval (M2, M3)
* :mod:`contextopti.rank`      -- hybrid weighting, ablation only (M5 row 6)
* :mod:`contextopti.optimize`  -- token-budget context assembly (M3+)
* :mod:`contextopti.generate`  -- the frozen generator (grounded-oracle mock)
* :mod:`contextopti.train`     -- learned gate: logistic fit on the dev split (M4)
* :mod:`contextopti.eval`      -- metrics harness and the main table (M5)
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
