"""Tasks, metrics, the experiment harness and the reports (M2-M5).

* ``tasks.py``        -- evaluation repositories and line-completion tasks
* ``metrics.py``      -- EM, edit similarity, paired bootstrap
* ``harness.py``      -- every system scored on one task set with one frozen generator
* ``report.py``       -- main table, ablations, sweeps, verdicts, money
* ``charts.py`` / ``presentation.py`` -- the ``presentation/`` kit

Reporting is a Pareto frontier over a budget sweep rather than single operating points --
see ``docs/paper2_claim.md`` section 7.
"""
