import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_the_fit_comes_back_in_the_inputs_units_and_a_deck_vector_is_dropped(monkeypatch):
    import noun_refit as nr
    monkeypatch.setattr(nr, "BATCH", 32)                         # 600 rows are one step an epoch at 4,096
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(600, 8)) * 5 + 3).astype(np.float32)   # off-centre: the un-standardising has to be right
    T = np.stack([X[:, 0] > 3, X[:, 1] < 3], 1).astype(np.float32)
    W, b, prior = nr.fit(X, T, "toy")
    assert (((X @ W + b) > 0) == (T > 0)).mean() > 0.97
    assert np.abs(prior).max() < 0.5                             # both labels are near half
    keep = nr.unseen(X, X[[5, 9]] * 2.0)                         # the same image at another norm
    assert list(np.flatnonzero(~keep)) == [5, 9]
