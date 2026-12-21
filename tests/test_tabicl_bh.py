import numpy as np

from vcc_tabicl.bh import bh_fdr_rows


def test_bh_matches_textbook_example():
    p = np.array([[0.01, 0.04, 0.03, 0.005]])
    # sorted 0.005,0.01,0.03,0.04 -> 0.02,0.02,0.04,0.04
    np.testing.assert_allclose(bh_fdr_rows(p), [[0.02, 0.04, 0.04, 0.02]])


def test_bh_is_row_independent_and_bounded():
    rng = np.random.default_rng(0)
    p = rng.random((5, 50))
    q = bh_fdr_rows(p)
    assert q.min() >= 0 and q.max() <= 1
    np.testing.assert_allclose(q[2], bh_fdr_rows(p[2:3])[0])
