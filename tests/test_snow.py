"""`snow`: a canvas of random pixels is static, a drawing - dithered or not -
is not, and a small canvas has to be static all over."""
import numpy as np
from PIL import Image

from pad import snow

RNG = np.random.default_rng(1)


def _noise(h, w):
    return RNG.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _of(a):
    return snow.of(Image.fromarray(a))


def test_noise_is_static():
    assert _of(_noise(128, 128)) == 1.0


def test_banner_over_noise_is_static():
    # the add-a-pixel chain: a text strip on top, random colour below
    a = _noise(160, 160)
    a[:32] = 255
    a[8:24:2, 8:150] = 0
    assert _of(a) >= snow.CUT


def test_drawings_are_not():
    flat = np.zeros((128, 128, 3), np.uint8)
    flat[20:90, 30:100] = (200, 40, 40)
    flat[40:60, 50:80] = (20, 20, 200)
    assert _of(flat) == 0
    # a two-colour checkerboard: every neighbour differs, but it is a pattern
    y, x = np.mgrid[:128, :128]
    checker = np.where(((x + y) % 2)[..., None], (255, 200, 0), (40, 0, 90)).astype(np.uint8)
    assert _of(checker) == 0
    # noise enlarged 2x without `clean` is equal neighbours, i.e. art: the
    # detector reads the native grid and says so
    assert _of(_noise(64, 64).repeat(2, 0).repeat(2, 1)) == 0


def test_small_canvas_all_or_nothing():
    a = _noise(32, 32)
    assert _of(a) == 1.0
    a[:16, :16] = 0           # one of four tiles is a drawing
    assert _of(a) < snow.CUT


def test_transparent_tiles_do_not_count():
    a = np.zeros((64, 64, 4), np.uint8)
    a[..., :3] = _noise(64, 64)       # junk RGB under alpha 0 is not a colour
    assert snow.of(Image.fromarray(a)) is None
    a[:, :32, 3] = 255
    assert snow.of(Image.fromarray(a)) == 1.0


def test_filters_and_grain_are_not():
    # a CRT/scanline mask over a flat drawing: ~1 at lag 1, but periodic
    y, x = np.mgrid[:128, :128]
    mask = np.array([(255, 60, 60), (60, 255, 60), (60, 60, 255)], np.uint8)
    crt = mask[x % 3] // np.where(y % 2, 2, 1)[..., None].astype(np.uint8)
    assert _of(crt.astype(np.uint8)) == 0
    # a wall of low-amplitude grain: random, but +-30 is texture, not static
    grain = (128 + RNG.integers(-30, 31, (128, 128, 3))).astype(np.uint8)
    assert _of(grain) == 0


def test_a_figure_on_static_and_a_picture_under_grain_are_spared():
    # a figure: one opaque region, under a third of the frame, spanning 3/4 of it
    a = _noise(256, 256)
    a[32:224, 96:160] = a[96:160, 32:224] = (230, 200, 160)
    assert snow.CUT <= snow.grid(Image.fromarray(a))[0].mean() and _of(a) < snow.CUT
    # the same area as scattered specks is still a canvas
    b = _noise(256, 256)
    for y in range(0, 256, 64):
        for x in range(0, 256, 64):
            b[y:y + 16, x:x + 16] = 0
    assert _of(b) >= snow.CUT
    # full-strength noise over a picture: the tile means follow the picture
    y = np.mgrid[:256, :256][0][..., None]
    g = np.clip(RNG.integers(0, 256, (256, 256, 3)) // 2 + y // 2, 0, 255).astype(np.uint8)
    assert snow.grid(Image.fromarray(g))[0].mean() >= snow.CUT and _of(g) < snow.CUT
