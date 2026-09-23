"""A round's rule reads its frozen numbers exactly as the fitted pipeline did,
and a group certifies like any other rule."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import suspects


def test_frozen_model_scores_like_sklearn():
    rng = np.random.default_rng(0)
    names = ["b", "a", "cos"]               # not sorted: order comes from `names`
    X = rng.normal(size=(200, 3)) * [1, 5, 0.1] + [0, 3, 0.9]
    y = (X @ [1, -0.3, 20] + rng.normal(size=200) > 18).astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    m = suspects._freeze(pipe, names)
    want = pipe.predict_proba(X)[:, 1]
    z = {"a": X[:, 1], "b": X[:, 0], "unused": np.zeros(200)}
    assert np.allclose(suspects.score(m, z, X[:, 2]), want)
    card = {"a": float(X[7, 1]), "b": float(X[7, 0])}          # one snapshot
    assert np.allclose(suspects.score(m, card, float(X[7, 2])), want[7])
    m["t"] = 0.5
    assert suspects._fires(lambda z, raw, cos: suspects.score(m, z, cos) >= m["t"],
                           {"z": card, "raw": {}, "cos": float(X[7, 2])}) == (want[7] >= 0.5)
