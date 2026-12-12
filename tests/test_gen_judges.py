import numpy as np

from pad.gen.judges import probe_auc


def test_probe_auc_paired_folds_keep_a_draw_with_its_real():
    # draws that copy their own real: split folds read far under chance, paired folds near it
    g = np.random.default_rng(0)
    R = g.normal(size=(200, 16))
    X = R + 0.01 * g.normal(size=R.shape)
    assert probe_auc(R, X, 0.01, 2000) < 0.4
    assert abs(probe_auc(R, X, 0.01, 2000, paired=True) - 0.5) < 0.1
    # a real shift still reads high either way
    assert probe_auc(R, X + 1.0, 0.01, 2000, paired=True) > 0.9
