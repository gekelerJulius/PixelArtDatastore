import numpy as np

from probes.bench import paired_delta


def test_paired_delta_cancels_what_two_arms_share():
    rng = np.random.default_rng(0)
    lab = np.r_[np.ones(100), np.zeros(200)]
    a = rng.normal(size=300) + lab  # a fake-ish arm
    v, lo, hi = paired_delta(a, lab, a.copy(), lab)
    assert v == lo == hi == 0  # the same scores pair to exactly zero
    b = a + 0.3 * lab  # the same draws, every fake a little easier to spot
    v, lo, hi = paired_delta(a, lab, b, lab)
    assert 0 < lo < v < hi
