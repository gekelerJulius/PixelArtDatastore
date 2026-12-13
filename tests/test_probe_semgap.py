import numpy as np

from probes import semgap


def test_kid_separates_a_shift_and_pairs_its_sign():
    r = np.random.default_rng(0)
    ref = semgap.unit(r.normal(size=(512, 32)))
    same = semgap.unit(r.normal(size=(128, 32)))
    shifted = semgap.unit(r.normal(size=(128, 32)) + 0.5)
    assert abs(semgap.kid(same, ref)) < semgap.kid(shifted, ref) / 10
    d, lo, hi = semgap.paired(same, shifted, ref, n=50)
    assert d > 0 and lo > 0
