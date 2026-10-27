import numpy as np

from probes import dg_gate


def test_auc_cv_reads_signal_and_not_noise():
    rng = np.random.default_rng(0)
    n = 64
    lab, grp = np.r_[np.ones(n), np.zeros(n)], np.r_[np.arange(n), np.arange(n)]
    noise = rng.standard_normal((2 * n, 32))
    assert abs(dg_gate.auc_cv(noise, lab, grp) - 0.5) < 0.15
    sig = noise.copy()
    sig[:n, 0] += 3
    assert dg_gate.auc_cv(sig, lab, grp) > 0.9
