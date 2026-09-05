"""The negative control's arithmetic, on scores whose answer is known.

`pad verify` is what runs the real thing. What is worth guarding is the
reading: a scorer that is silent on most rows and a scorer that is wrong on
them both land at AUC 0.5, and telling them apart is the only reason `decided`
exists.
"""
import numpy as np

from pad import verify


def test_auc_is_ranked_not_thresholded():
    t, f = np.array([3., 4., 5.]), np.array([0., 1., 2.])
    assert verify.auc(t, f) == (1.0, 3)
    assert verify.auc(f, t) == (0.0, 3)
    # a scale change must not move it: half the candidates are on their own
    assert verify.auc(t * 100, f)[0] == 1.0


def test_ties_are_half_a_win():
    o = np.ones(4)
    assert verify.auc(o, o)[0] == 0.5


def test_nan_pairs_drop_out_rather_than_scoring():
    t = np.array([1., np.nan, 3.])
    f = np.array([0., 0., np.nan])
    assert verify.auc(t, f) == (1.0, 1)


def test_silence_and_error_are_told_apart():
    """Both score AUC 0.5; only `decided` says which one happened."""
    mute = (np.zeros(10), np.zeros(10))
    wrong = (np.array([1., 0.] * 5), np.array([0., 1.] * 5))
    assert verify.auc(*mute)[0] == verify.auc(*wrong)[0] == 0.5
    dec, acc = verify.decided(*mute)
    assert dec == 0.0 and np.isnan(acc)
    assert verify.decided(*wrong) == (1.0, 0.5)


def test_a_tag_reduces_to_its_head_noun():
    assert verify._tag_words("english text, no humans, a red sword") == [
        "text", "humans", "sword"]
    # 'simple background' survives as 'background'; 'the blue' does not survive
    assert verify._tag_words("the blue, blue hair") == ["hair"]


def test_silence_reaches_the_design_matrix_as_its_own_column():
    """A NaN becomes (0, 0) and a real zero becomes (0, 1) - the whole reason
    `design` doubles every feature."""
    class FakeDb:
        pass
    verify.SCORERS["_mute"] = lambda db, rows: (
        np.array([np.nan, 0.0]), np.array([0.0, 0.0]))
    rows = [(1, "a", "x", "y"), (2, "b", "x", "y")]
    X, y, g, cols = verify.design(FakeDb(), rows, ["_mute"])
    del verify.SCORERS["_mute"]
    assert cols == ["_mute", "_mute?"]
    assert list(X[:, 1]) == [0.0, 1.0, 1.0, 1.0]
    assert list(y) == [1.0, 1.0, 0.0, 0.0]
    assert list(g) == [1, 2, 1, 2]
