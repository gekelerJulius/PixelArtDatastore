import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_auc_is_per_column_and_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    import relation_words
    rng = np.random.default_rng(0)
    Y = (rng.random((500, 3)) < 0.2).astype(np.float32)
    S = rng.normal(size=(500, 3)).astype(np.float32) + Y * [0, 1, 5]
    S[:50, 0] = 0   # ties, which a sparse noun bag is full of
    got = relation_words.auc(S, Y)
    assert np.allclose(got, [roc_auc_score(Y[:, k], S[:, k]) for k in range(3)])
    assert got[0] < 0.6 < got[1] < got[2]
