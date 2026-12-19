import numpy as np

from pad import bg

G, R, GREY = (0, 255, 0, 255), (200, 30, 30, 255), (204, 204, 204, 255)


def canvas(h, w, c):
    a = np.zeros((h, w, 4), np.uint8)
    a[...] = c
    return a


def test_flat_takes_border_region_and_big_holes_not_small():
    a = canvas(40, 40, G)
    a[5:35, 5:35] = R
    a[10:12, 10:12] = G                 # an eye: 4px, stays sprite
    a[20:30, 20:30] = G                 # a gap between legs: 100px, background
    kind, colour, m = bg.detect(a)
    assert (kind, colour) == ("flat", "#00ff00")
    assert m.sum() == 1600 - 900 + 100 and not m[10, 10]


def test_checker_keeps_a_sprite_pixel_of_a_checker_colour():
    yy, xx = np.mgrid[:48, :48]
    a = np.where(((yy // 4 + xx // 4) % 2 == 0)[..., None], [255, 255, 255, 255], GREY).astype(np.uint8)
    a[10:38, 10:38] = R
    a[20:22, 20:22] = GREY
    kind, _, m = bg.detect(a)
    assert kind == "checker" and m.sum() == 48 * 48 - 28 * 28


def test_alpha_and_abstain():
    t = np.zeros((30, 30, 4), np.uint8)
    t[5:25, 5:25] = R
    assert bg.detect(t)[0] == "alpha"
    n = np.random.default_rng(0).integers(0, 255, (50, 50, 4)).astype(np.uint8)
    n[..., 3] = 255
    kind, _, m = bg.detect(n)
    assert kind == "none" and not m.any()


def test_frame_is_peeled_to_the_canvas_inside():
    a = canvas(40, 40, (0, 0, 0, 255))
    a[2:38, 2:38] = G
    a[12:28, 12:28] = R
    kind, colour, m = bg.detect(a)
    assert (kind, colour) == ("flat", "#00ff00")
    assert m.sum() == 1600 - 256 and not m[20, 20]


def test_box_is_exclusive_and_empty_is_none():
    m = np.zeros((10, 20), bool)
    m[2:5, 3:9] = True
    assert bg._box(m) == ([3, 2, 9, 5], 0.09)
    assert bg._box(np.zeros((4, 4), bool)) == (None, 0.0)


def test_the_frozen_scene_head_scores_as_the_fit_it_was_saved_from(tmp_path, monkeypatch):
    """The stage reads two arrays off disk; the manual pass used sklearn's
    object. One head, so a row's score does not depend on which wrote it."""
    import numpy as np
    from scipy.special import expit

    from pad import db as dbmod
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 8)), np.arange(200) % 2
    X[y == 1] += 1
    fit = bg.scene_fit(X, y)
    monkeypatch.setattr(dbmod, "STORE", tmp_path)
    np.savez(tmp_path / bg.SCENE_HEAD, w=fit.coef_[0], b=fit.intercept_[0])
    w, b = bg.scene_head()
    assert np.allclose(expit(X @ w + b), fit.predict_proba(X)[:, 1])
