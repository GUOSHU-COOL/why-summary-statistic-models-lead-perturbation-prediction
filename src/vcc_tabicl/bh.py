"""Per-row Benjamini-Hochberg FDR, vectorised over rows."""

from __future__ import annotations

import numpy as np


def bh_fdr_rows(pvals: np.ndarray) -> np.ndarray:
    """BH-adjusted q-values for every row of an (n_rows, n_genes) p-value matrix."""
    n_genes = pvals.shape[1]
    order = np.argsort(pvals, axis=1)
    ranked = np.take_along_axis(pvals, order, axis=1)
    q = ranked * n_genes / np.arange(1, n_genes + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[:, ::-1], axis=1)[:, ::-1]  # enforce monotonicity from the right
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    np.put_along_axis(out, order, q, axis=1)
    return out
