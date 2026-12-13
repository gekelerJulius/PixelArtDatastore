import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))
import layered


def test_canvas_keeps_every_native_pixel_a_whole_cell():
    a = np.zeros((20, 30, 4), np.uint8)
    a[5:10, 5:12] = (255, 0, 0, 255)
    im, k, x, y = layered.canvas(a)
    assert k >= 1 and im.size == layered.bucket(30, 20)
    out = np.asarray(im)
    # transparent pixels are the backdrop, not black
    assert tuple(out[y, x]) == (layered.BACK,) * 3 + (255,)
    red = (out[..., 0] == 255) & (out[..., 1] == 0)
    back = layered.cells(red.astype(np.uint8) * 255, (20, 30), k, x, y) / 255
    assert np.array_equal(back > 0.5, a[..., 3] > 0) and set(np.unique(back)) == {0.0, 1.0}


def test_canvas_leaves_an_image_over_the_bucket_to_the_pipeline():
    assert layered.canvas(np.zeros((900, 1500, 4), np.uint8))[1] == 0


def test_paint_upper_hides_lower_and_parts_split_a_layer():
    low, up = np.zeros((4, 9), bool), np.zeros((4, 9), bool)
    low[:, :4] = low[:, 6:] = True
    up[:, 3:5] = True
    back = np.ones((4, 9), bool)
    lab = layered.paint([back, low, up], drop=(0,))
    assert lab[0, 3] == 3 and set(np.unique(lab)) == {0, 2, 3}
    assert len(np.unique(layered.paint([back, low, up], drop=(0,), parts=True))) == 4


def test_off_palette_is_per_pixel():
    src = np.array([[255, 0, 0], [0, 0, 0]], np.uint8)
    got = layered.off_palette(np.array([[255, 0, 0], [250, 2, 2], [0, 0, 255]], np.uint8), src)
    assert got.tolist() == [False, False, True]


def test_canvas_walks_to_a_bucket_that_is_its_own():
    im, k, x, y = layered.canvas(np.zeros((36, 162, 4), np.uint8))
    assert k >= 1 and layered.bucket(*im.size) == im.size
