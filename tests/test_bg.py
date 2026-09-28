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
