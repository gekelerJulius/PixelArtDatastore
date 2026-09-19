"""opaque_area means the same thing on both sides of the freeze.

`fit` builds it from a card's snapshotted raw; `_features` appends it to the
corpus z matrix that `score` reads back. They were briefly two different
quantities - one z-scored, one raw log - which a frozen scaler would have
applied to the wrong scale and no test would have caught.
"""

from _store import scratch
import numpy as np

from pad import suspects


def test_opaque_area_clamps_a_fully_transparent_file():
    # alpha_ratio reaches exactly 1.0, so the log would otherwise be -inf
    assert suspects._opaque(64 * 64, 1.0) == 0.0
    assert np.isfinite(suspects._opaque(np.array([4096.0, 4096.0]), np.array([1.0, 0.5]))).all()


def test_opaque_area_is_the_drawing_not_the_canvas():
    # ten times less sprite on the same canvas is one decade of the feature,
    # which is the whole reason it is not expressible as {log area, alpha_ratio}
    big, small = suspects._opaque(10_000, 0.0), suspects._opaque(10_000, 0.9)
    assert np.isclose(big - small, 1.0)


def test_fit_and_corpus_agree_on_one_image():
    """The card path and the matrix path are the same formula."""
    area, alpha = 96.0 * 64.0, 0.75
    card = float(suspects._opaque(area, alpha))                  # as `fit` reads it
    raw = np.array([[area, alpha]])                              # as `_features` builds it
    matrix = float(suspects._opaque(raw[:, 0], raw[:, 1])[0])
    assert card == matrix


def test_a_derived_model_fires_on_a_card_drawn_before_the_feature(monkeypatch):
    """`certify` re-reads pre-feature snapshots to recover its retired rejects.

    Those cards have area and alpha_ratio in `raw` but no opaque_area in `z`,
    so a model whose names include it used to raise KeyError here - in a
    gpu-job subprocess with no visible output.
    """
    m = {"names": ["area", suspects.DERIVED, "cos"], "mean": [0.0, 0.0, 0.0],
         "scale": [1.0, 1.0, 1.0], "coef": [0.0, 1.0, 0.0], "b": 0.0, "t": 0.5}
    pred = lambda z, raw, cos: suspects.score(m, z, cos) >= m["t"]   # noqa: E731
    old = {"z": {"area": 1.0}, "raw": {"area": 10_000.0, "alpha_ratio": 0.0}, "cos": 0.9}
    assert suspects._fires(pred, old) is True                 # log10(10000) = 4 > 0
    # b = 0 and coef 1.0, so opaque_area = 0 lands the logit exactly on the cut
    # and `>=` fires: pick a point off the boundary for the negative case.
    m["b"] = -1.0
    tiny = {"z": {"area": 1.0}, "raw": {"area": 4.0, "alpha_ratio": 0.75}, "cos": 0.9}
    assert suspects._fires(pred, tiny) is False               # one opaque pixel: log10 = 0


def _stub(monkeypatch, names, raw):
    """outliers.scores over two images with the given axes."""
    from pad import outliers
    ids, raw = np.array([1, 2]), np.asarray(raw, float)
    monkeypatch.setattr(outliers, "scores",
                        lambda db: (ids, np.zeros(2), raw.copy(), list(names), raw))
    monkeypatch.setattr(suspects, "nearest", lambda db, refs, ids: {
        1: (0.9, "/rej/r.png"), 2: (0.1, "/rej/r.png")})
    monkeypatch.setattr(suspects, "freeze", lambda db: (["/rej/r.png"], set(), None))
    monkeypatch.setattr(suspects, "WEIGHT", {})


def test_features_appends_the_column_when_both_axes_are_there(monkeypatch):
    import sqlite3

    from pad import db as dbmod
    db = sqlite3.scratch()
    db.row_factory = sqlite3.Row
    db.executescript(dbmod.SCHEMA)
    _stub(monkeypatch, ["area", "alpha_ratio"], [[10_000, 0.0], [10_000, 0.9]])
    ids, z, names, raw, near, ok = suspects._features(db, (["/rej/r.png"], set(), None))
    assert names[-1] == suspects.DERIVED
    # the whole point: same canvas, a tenth of the drawing, one decade apart
    assert np.isclose(z[0, -1] - z[1, -1], 1.0)
    assert np.allclose(z[:, -1], raw[:, -1]), "raw log both sides, never a z-score"


def test_features_skips_the_column_when_an_axis_is_missing(monkeypatch):
    """A store whose axis set is narrower than AXES must not crash."""
    import sqlite3

    from pad import db as dbmod
    db = sqlite3.scratch()
    db.row_factory = sqlite3.Row
    db.executescript(dbmod.SCHEMA)
    _stub(monkeypatch, ["dom_share"], [[1.0], [0.2]])
    ids, z, names, raw, near, ok = suspects._features(db, (["/rej/r.png"], set(), None))
    assert suspects.DERIVED not in names and z.shape[1] == 1
