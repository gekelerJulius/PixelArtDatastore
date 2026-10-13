"""`palette_use.of`: the columns that tell a fringe, a scene and an upscale apart
where the colour count cannot."""
import numpy as np
from PIL import Image

from pad import palette_use as palette


def _of(a):
    return dict(zip(palette.COLS, palette.of(Image.fromarray(a.astype(np.uint8)))))


def test_a_fringe_moves_the_count_and_not_the_coverage():
    rng = np.random.default_rng(0)
    a = np.zeros((200, 200, 3), np.uint8)
    a[:, 100:] = (200, 40, 40)
    a[:, 50:100] = (40, 200, 40)
    flat = _of(a)
    a[::20, ::20] += rng.integers(1, 6, a[::20, ::20].shape, dtype=np.uint8)   # 100 one-pixel colours
    f = _of(a)
    assert flat["c95"] == f["c95"] == 3 and flat["fringe"] == 0 and 0.002 < f["fringe"] < 0.003
    assert flat["q5"] == 1 and f["q5"] < 0.1 and f["top16"] > 0.99


def test_tiles_and_runs_read_the_native_grid():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (64, 64, 3))
    n, up = _of(noise), _of(noise.repeat(4, 0).repeat(4, 1))
    assert n["loc8"] == 64 and n["run1"] > 0.99 and n["run"] == 1
    assert up["loc8"] == 4 and up["run1"] == 0 and up["run"] == 4


def test_alpha_is_not_a_colour():
    a = np.zeros((16, 16, 4), np.uint8)
    a[..., :3] = np.arange(256).reshape(16, 16, 1)      # junk under alpha 0
    assert all(np.isnan(v) for v in _of(a).values())
    a[:8, :, :] = (255, 0, 0, 128)
    r = _of(a)
    assert r["c99"] == 1 and r["semi"] == 1 and r["alphas"] == 2 and r["loc8"] == 1
