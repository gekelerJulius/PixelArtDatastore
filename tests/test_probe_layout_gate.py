import numpy as np

from probes.sana_ft import buckets, canvas, ceil_grid, enlarge


def test_canvas_is_an_integer_enlargement_on_the_grid():
    assert canvas(192, 192) == (2, 384, 384)
    assert canvas(16, 16) == (32, 512, 512)
    assert canvas(100, 200) == (2, 192, 384)  # 200 rows x2 = 400 -> 384
    assert canvas(600, 20) == (1, 576, 32)  # a crop never leaves fewer than one grid cell
    assert ceil_grid(400) == 416 and ceil_grid(384) == 384


def test_enlarge_keeps_cells_whole():
    a = np.random.default_rng(0).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    k, H, W = canvas(16, 24)
    x = enlarge(a, k, H, W)
    assert x.shape == (H, W, 3) and x.min() >= -1 and x.max() <= 1
    t = (24 * k - W) // 2  # the crop is centred; every kept cell is still one colour
    assert np.allclose(x[0, :k - t % k], x[0, 0])
    assert len(buckets([(16, 24), (16, 24), (192, 192)])) == 2
