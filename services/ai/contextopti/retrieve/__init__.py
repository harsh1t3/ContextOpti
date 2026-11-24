"""Retrieval backends (M2, M3).

* ``structure.py`` -- ego-graph walk from the cursor's locus over the code graph (M3)
* ``semantic.py``  -- sliding-window chunks ranked by Jaccard or BM25 (M2 baseline)

Both return :class:`contextopti.optimize.Candidate` lists, so
:mod:`contextopti.optimize` can pack either, or a fusion of both, without caring which
produced them.
"""
