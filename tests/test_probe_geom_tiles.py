"""probes/geom_tiles.py's score: the wrap as a step, and how busy the border is
(entry 57, § 14it). Images are built here; nothing reads the store."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def _im(a):
    return Image.fromarray(np.asarray(a, np.uint8), "RGB")


def test_a_tile_wraps_as_an_ordinary_step_and_a_scene_does_not():
    from geom_tiles import score
    y, x = np.mgrid[:16, :16]
    # diagonal stripes of period 4 on a 16px canvas: every step, the wrap among
    # them, changes the same pixels
    wrap, border = score(_im(np.where(((x + y) % 4 < 2)[..., None], [200, 120, 60], [90, 60, 30])))
    assert abs(wrap - 1) < 1e-6 and border == 0.5
    # a ramp left to right: neighbours differ everywhere, and so does the wrap,
    # but top to bottom nothing changes at all, so the worse axis is the answer
    wrap, _ = score(_im(np.stack([x * 16, x * 0, x * 0], -1)))
    assert abs(wrap - 1) < 1e-6
    # half sky, half ground: one step inside changes every pixel, 15 change none
    wrap, _ = score(_im(np.where((y < 8)[..., None], [90, 160, 255], [60, 120, 40])))
    assert wrap > 10


def test_a_sprite_on_a_ground_wraps_for_free_and_the_border_says_so():
    from geom_tiles import score
    a = np.full((16, 16, 3), 40)
    a[4:12, 4:12] = [250, 200, 0]
    a[0, 3] = [255, 255, 255]                 # one stray pixel, so the edge is not `flat`
    wrap, border = score(_im(a))
    assert wrap <= 1 and border < 0.1
