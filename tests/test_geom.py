"""Tile and sprite geometry: the seamless score, the tile unit, the subject's
box and the fill share (TODO entry 57, `pad/geom.py`).

Every image is built from an array; nothing here reads the store.
"""
import numpy as np
from PIL import Image

from pad import geom


def _tile(n=16):
    """A brick pattern that tiles: its first row is its last row, and its first
    column is its last column.

    The pattern is periodic with period 4 in both axes, and the period starts
    and ends on the same colour, so the wrap is continuous. A pattern whose
    period does not close - a plain checkerboard - is not a tile, and the score
    says so.
    """
    y, x = np.mgrid[:n, :n]
    m, k = np.isin(x % 4, (0, 3)), np.isin(y % 4, (0, 3))
    return np.where((m == k)[..., None], [200, 120, 60], [90, 60, 30])


def test_a_seamless_tile_scores_zero_and_a_half_filled_canvas_does_not():
    assert geom.seam(Image.fromarray(_tile().astype(np.uint8), "RGB")) == 0.0
    # a block on the left half: the right edge is empty, so the wrap is a hard
    # seam, and alpha is what says so. Alpha-only mismatch is 255 on one edge
    # and 0 on the other, over the 2 x 4 x 255 the score is scaled by.
    a = np.zeros((32, 32, 4), np.uint8)
    a[:, :16] = np.array([10, 200, 220, 255])
    assert geom.seam(Image.fromarray(a, "RGBA")) == 0.125


def test_a_checkerboard_is_not_seamless():
    """The period has to close: a checkerboard's last column is the opposite of
    its first, so tiling it leaves a line every 2px. Both edges invert, which
    reads 0.75 and not 1 - the score is over four channels and alpha matches."""
    y, x = np.mgrid[:16, :16]
    a = np.where(((x + y) % 2)[..., None], [255, 255, 255], [0, 0, 0])
    assert geom.seam(Image.fromarray(a.astype(np.uint8), "RGB")) == 0.75


def test_the_unit_is_the_largest_of_8_16_32_64_dividing_both_sides():
    assert geom.unit(16, 16) == 16
    assert geom.unit(48, 64) == 16
    assert geom.unit(24, 24) == 8
    assert geom.unit(64, 128) == 64
    assert geom.unit(10, 16) is None          # not a tile at all


def test_the_box_is_the_alpha_bbox_and_the_fill_the_opaque_share():
    a = np.zeros((32, 32, 4), np.uint8)
    a[8:24, 10:22] = np.array([10, 200, 220, 255])
    s, u, box, fill = geom.of(Image.fromarray(a, "RGBA"))
    assert box == [10, 8, 22, 24]            # [x0, y0, x1, y1] exclusive, as bg._box
    assert fill == 16 * 12 / (32 * 32)
    assert u == 32


def test_a_faint_pixel_is_not_the_subject():
    """The cut is > 127, the same one `clean` uses to make alpha binary: a
    half-transparent edge pixel is not a sprite."""
    a = np.zeros((16, 16, 4), np.uint8)
    a[2:4, 2:4, 3] = 127
    assert geom.of(Image.fromarray(a, "RGBA"))[2:] == (None, 0.0)


def test_an_empty_canvas_has_no_box():
    assert geom.of(Image.fromarray(np.zeros((16, 16, 4), np.uint8), "RGBA"))[2:] == (None, 0.0)


def test_an_opaque_file_fills_its_whole_canvas():
    a = np.full((12, 20, 3), 128, np.uint8)      # height 12, width 20
    s, u, box, fill = geom.of(Image.fromarray(a, "RGB"))
    assert box == [0, 0, 20, 12] and fill == 1.0
    assert u is None


def test_the_rgb_under_a_transparent_edge_is_not_a_seam():
    """5.5% of live files carry junk RGB under alpha=0, and comparing it made a
    transparent border read as noise (§ 14hl). The alpha is the only part of
    those edges that means anything, so RGB counts only where both sides are
    opaque."""
    a = np.zeros((16, 16, 4), np.uint8)
    a[1:15, 1:15] = np.array([200, 120, 60, 255])      # the sprite, inside
    a[0, :, :3] = [255, 0, 0]                          # junk the encoder left
    a[-1, :, :3] = [0, 255, 0]
    a[:, 0, :3] = [0, 0, 255]
    a[:, -1, :3] = [255, 255, 0]
    assert geom.seam(Image.fromarray(a, "RGBA")) == 0.0
    # the same canvas with the junk under a real edge is a seam
    a[0, :, 3] = 255
    assert geom.seam(Image.fromarray(a, "RGBA")) > 0.1


def test_the_backfill_job_answers_for_a_file_and_gives_up_on_a_missing_one(tmp_path):
    a = np.zeros((16, 16, 4), np.uint8)
    a[4:8, 2:10] = 255
    p = tmp_path / "a.png"
    Image.fromarray(a, "RGBA").save(p)
    # the id goes last: the row is the UPDATE's parameters in order
    assert geom._job((7, p))[1:] == (16, "[2, 4, 10, 8]", 32 / 256, 7)
    assert geom._job((8, tmp_path / "gone.png")) is None


def test_a_flat_border_is_not_a_tile_and_a_textured_one_that_wraps_is():
    """Both canvases are seam 0. Only the border's colour count tells a sprite
    on a solid ground from a tile."""
    a = np.full((16, 16, 3), 40, np.uint8)
    a[4:12, 4:12] = 200                                # a sprite on a solid ground
    assert geom.seam(Image.fromarray(a)) == 0.0 and geom.edge(Image.fromarray(a)) == "flat"
    t = np.tile(np.array([[10, 240], [240, 10]], np.uint8), (8, 8))
    t = np.stack([np.roll(t, 1, 0)] * 3, -1)
    t[-1], t[:, -1] = t[0], t[:, 0]                    # last row and column repeat the first
    assert geom.seam(Image.fromarray(t)) == 0.0 and geom.edge(Image.fromarray(t)) == "wraps"
