"""The seam between the 22 scalars and the 1,152 vector components.

`score` slices `mean`/`scale`/`coef` at `len(names)` to find where the scalar
block ends and the embedding begins, and `_linear` folds the scaler into the
weights so a corpus chunk is one matvec. Both are index arithmetic over a
model read back from JSON, which is the kind of thing that stays plausible
while being off by one - and the model it scores decides what gets retired.

Offline by construction: no store, no fixtures, no vectors from the database.
"""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import suspects


def _model(nsc, nv, seed=0):
    """A frozen model over `nsc` scalars and `nv` vector components."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, nsc + nv))
    y = (X[:, 0] + X[:, -1] > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    names = [f"f{k}" for k in range(nsc - 1)] + ["cos"]
    m = suspects._freeze(pipe, names)
    if nv:
        m["vdim"] = nv
    return m, X, pipe


def test_a_vector_model_scores_like_sklearn():
    """The whole point: 1,174 columns read back out of JSON reproduce the fit."""
    m, X, pipe = _model(3, 8)
    z = {"f0": X[:, 0], "f1": X[:, 1]}
    got = suspects.score(m, z, X[:, 2], X[:, 3:])
    assert np.abs(got - pipe.predict_proba(X)[:, 1]).max() < 1e-10


def test_a_scalar_model_is_unchanged_by_the_slicing():
    """v1..v17 must replay bit-for-bit, not merely close.

    A reassociated sum can move a score across the frozen threshold in the last
    bit, and those models are what `retire_fires` acts on - so this asserts
    equality, not `allclose`.
    """
    m, X, _ = _model(3, 0)
    z = {"f0": X[:, 0], "f1": X[:, 1]}
    x = np.column_stack([z["f0"], z["f1"], X[:, 2]])
    old = 1 / (1 + np.exp(-(((x - m["mean"]) / m["scale"]) @ np.asarray(m["coef"]) + m["b"])))
    assert np.array_equal(suspects.score(m, z, X[:, 2]), old)


def test_a_vector_model_refuses_to_score_without_a_vector():
    """Fails closed. A short row would otherwise score on 3 of 11 columns."""
    m, X, _ = _model(3, 8)
    with pytest.raises(ValueError, match="vdim"):
        suspects.score(m, {"f0": X[:, 0], "f1": X[:, 1]}, X[:, 2])


def test_a_three_argument_rule_still_fires():
    """`RULES` entries and every hand-written predicate take (z, raw, cos).

    `_fires` grew a fourth argument for vector rules; passing it unconditionally
    broke four existing callers, so it is passed only when there is a vector.
    """
    m, X, _ = _model(3, 0)
    m["t"] = 0.5
    card = {"z": {"f0": float(X[7, 0]), "f1": float(X[7, 1])},
            "raw": {}, "cos": float(X[7, 2])}
    pred = lambda z, raw, cos: suspects.score(m, z, cos) >= m["t"]   # noqa: E731
    want = suspects.score(m, card["z"], card["cos"]) >= m["t"]
    assert suspects._fires(pred, card) == bool(np.all(want))


def test_the_folded_weights_match_the_standardised_form():
    """`_linear` is what keeps 1.4M x 1152 off the heap; it must be the same sum."""
    m, X, _ = _model(3, 8)
    ns = len(m["names"])
    w, c = suspects._linear(m)
    v = X[:, ns:]
    folded = v @ w[ns:] + c
    mean, scale = np.asarray(m["mean"])[ns:], np.asarray(m["scale"])[ns:]
    direct = ((v - mean) / scale) @ np.asarray(m["coef"])[ns:]
    assert np.abs(folded - direct).max() < 1e-10
