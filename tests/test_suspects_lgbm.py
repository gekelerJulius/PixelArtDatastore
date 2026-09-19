"""A LightGBM round (v24 on) scores what it was fitted as, card by card and corpus-wide.

The booster goes through LightGBM's text format into the round's JSON, and the
corpus pass reassembles each row from a scalar matrix and a vector fetched in id
chunks. Both are places a row can be scored against the wrong columns while
every number stays plausible - and the score decides what a round deals and
what a certified rule retires.

Offline: the vectors live in an in-memory table shaped like `emb_image`.
"""

from pgvector import HalfVector
from _store import add, scratch, vec_table
import sqlite3

import lightgbm as lgb
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import suspects

NS, NV = 3, 8           # two named scalars + cos, then the vector


def _data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, NS + NV))
    return X, (X[:, 0] + X[:, -1] > 0).astype(int)


def _lgbm(X, y):
    clf = lgb.LGBMClassifier(n_estimators=40, num_leaves=7, verbose=-1).fit(X, y)
    return {**suspects._freeze_lgbm(clf, ["f0", "f1", "cos"]), "vdim": NV}, clf


def _linear(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    return {**suspects._freeze(pipe, ["f0", "f1", "cos"]), "vdim": NV}, pipe


def test_the_frozen_text_replays_the_fit():
    X, y = _data()
    m, clf = _lgbm(X, y)
    got = suspects.score(m, {"f0": X[:, 0], "f1": X[:, 1]}, X[:, 2], X[:, NS:])
    assert np.abs(got - clf.predict_proba(X)[:, 1]).max() < 1e-12


def test_cross_entropy_is_the_binary_head_on_hard_labels():
    """`fit` trains on soft labels with the params the search tuned for the
    binary objective, which is only sound while the two agree on 0/1."""
    X, y = _data(n=600)
    params = {**suspects.LGBM, "n_estimators": 40}
    binary = lgb.LGBMClassifier(**params).fit(X, y).predict_proba(X)[:, 1]
    soft = lgb.LGBMRegressor(**params, objective="cross_entropy").fit(X, y.astype(float))
    m = {**suspects._freeze_lgbm(soft, ["f0", "f1", "cos"]), "vdim": NV}
    assert np.abs(suspects.score(m, {"f0": X[:, 0], "f1": X[:, 1]}, X[:, 2], X[:, NS:])
                  - binary).max() < 1e-12


def test_one_card_scores_as_its_row():
    """`certify` scores retired snapshots one at a time, with scalars not arrays."""
    X, y = _data()
    m, clf = _lgbm(X, y)
    got = suspects.score(m, {"f0": float(X[5, 0]), "f1": float(X[5, 1])}, float(X[5, 2]), X[5, NS:])
    assert np.abs(got - clf.predict_proba(X[5:6])[:, 1]).max() < 1e-12


def test_a_booster_refuses_to_score_without_a_vector():
    X, y = _data()
    m, _ = _lgbm(X, y)
    with pytest.raises(ValueError, match="vdim"):
        suspects.score(m, {"f0": X[:, 0], "f1": X[:, 1]}, X[:, 2])


@pytest.mark.parametrize("build", [_lgbm, _linear])
def test_score_all_matches_score_across_chunks(build):
    """Ids out of order, a masked row and a row with no vector, over chunks of 7."""
    X, y = _data()
    m, _ = build(X, y)
    ids = np.random.default_rng(1).permutation(np.arange(100, 100 + len(X)))
    db = scratch()
    for i in ids:
        add(db, f"/{i}.png", id=int(i))
    vec_table(db, "emb_image", X.shape[1] - NS)
    missing = int(ids[3])
    db.executemany("INSERT INTO emb_image (image_id, v) VALUES (?,?)",
                   [(int(i), HalfVector(X[k, NS:]))
                    for k, i in enumerate(ids) if i != missing])
    db.commit()
    mask = np.ones(len(X), bool)
    mask[10] = False
    s = suspects.score_all(db, m, ids, X[:, :2], ["f0", "f1"], X[:, 2], mask, chunk=7)
    # against what the store holds, not against X: a halfvec column is fp16,
    # so the round trip is lossy by construction (redesign § 6) and asserting
    # otherwise would be measuring the cast. What this test is about is that
    # chunking and a shuffled id order do not move a score.
    want = suspects.score(m, {"f0": X[:, 0], "f1": X[:, 1]}, X[:, 2],
                          X[:, NS:].astype(np.float16).astype(np.float32))
    assert s[10] == -1 and s[3] == -1
    keep = np.ones(len(X), bool)
    keep[[3, 10]] = False
    assert np.abs(s[keep] - want[keep]).max() < 1e-9
