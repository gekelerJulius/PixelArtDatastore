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


def test_the_neighbour_scorer_reads_the_neighbours_tags_not_its_own():
    """Entry 26. Image 1's tag row must never reach its own score, or the true
    word wins by construction the way `family` would."""
    import numpy as np
    from pad.db import connect, vec_table

    db = connect(":memory:")
    vec_table(db, "emb_image", 4)
    # 2 and 3 sit on top of 1; 4 is orthogonal and stays below neighbors.FLOOR
    for i, v, tag in ((1, [1, 0, 0, 0], "a red sword"), (2, [1, 0, 0, 0], "a tree"),
                      (3, [.9, .44, 0, 0], "a tree"), (4, [0, 0, 0, 1], "a tree")):
        db.execute(
            "INSERT INTO images (id, path, sha256, added_at, width, height,"
            " pixel_scale, n_colors, palette, has_alpha, alpha_ratio, format,"
            " bytes, phash, dhash) VALUES (?,?,'x',0,8,8,1,2,'[]',0,0,'png',1,0,0)",
            (i, f"/{i}.png"))
        u = np.array(v, np.float32)
        db.execute("INSERT INTO emb_image VALUES (?,?)",
                   (i, (u / np.linalg.norm(u)).tobytes()))
        db.execute("INSERT INTO captions VALUES (?,'wd-tagger',?,0)", (i, tag))
    db.commit()

    t, f = verify.neighbour(db, [(1, "/1.png", "tree", "sword")], device="cpu")
    # both neighbours say tree, neither says sword - and 1's own 'sword' row is
    # not a vote for itself
    assert (t[0], f[0]) == (1.0, 0.0)
