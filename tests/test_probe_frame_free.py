import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "probes"))


def test_pair_skips_cells_equal_to_the_first(tmp_path):
    import frame_free

    # 2x2 montage of 4x4 cells: cell 1 repeats cell 0, cell 2 differs, cell 3 is padding
    m = np.zeros((8, 8, 4), np.uint8)
    m[..., 3] = 255
    m[4:, :4, 0] = 200
    p = tmp_path / "m.png"
    Image.fromarray(m).save(p)
    grid = {"ch": 4, "cw": 4, "rows": 2, "cols": 2, "cells": 3}
    a, b, k = frame_free.pair(str(p), grid, np.random.default_rng(0))
    assert k == 2 and np.asarray(b)[0, 0, 0] == 200 and np.asarray(a)[0, 0, 0] == 0
    grid["cells"] = 2
    assert frame_free.pair(str(p), grid, np.random.default_rng(0)) is None


def test_diff_interval_covers_the_difference():
    import frame_free

    d, lo, hi = frame_free.diff([1] * 90 + [0] * 10, [1] * 20 + [0] * 2, np.random.default_rng(0))
    assert abs(d - (0.9 - 20 / 22)) < 1e-9 and lo < d < hi
