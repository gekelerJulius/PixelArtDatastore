"""The per-pixel `measure` stage: the two hand-written attribute detectors
(`aa` and `dither`) and what `pixels._job` writes when a file cannot be
decoded.

`pad/pixels.py` runs both detectors off one decode, so these tests are one
file. (Consolidated from `test_aa.py` and `test_dither.py`, which each held a
copy of the same failed-decode test.)"""
import numpy as np
from PIL import Image

from _store import add, scratch
from pad import aa, dither, pixels


def _png(tmp, arr, name):
    Image.fromarray(arr.astype(np.uint8)).save(tmp / name)
    return str(tmp / name)


def _ramp():
    """A hard vertical edge softened by *one* column of the average.

    One column, not a gradient of four: a pixel whose two opposite neighbours
    are the same colour has no segment to sit on, so a wide ramp scores zero
    here and an anti-aliased edge does not. That is the feature, not a bug.
    """
    a = np.zeros((64, 64, 3), np.uint8)
    a[:, :32] = 20
    a[:, 32] = 128
    a[:, 33:] = 236
    return a


def test_a_blended_edge_scores_and_a_hard_one_does_not(tmp_path):
    # one blended column of the 62 with two opposite neighbours
    assert aa.score(_png(tmp_path, _ramp(), "aa.png")) == 1 / 62
    hard = np.zeros((64, 64, 3), np.uint8)
    hard[:, 32:] = 236
    assert aa.score(_png(tmp_path, hard, "hard.png")) == 0.0


def test_the_rgb_under_clear_pixels_is_not_read(tmp_path):
    # a dither and a blended edge drawn where alpha=0: junk the file carries,
    # which convert("RGB") scored as the drawing (§ 14jg)
    y, x = np.mgrid[:64, :64]
    for img, fn in ((np.where(((x + y) % 2)[..., None], [40, 60, 90], [70, 90, 120]), dither),
                    (_ramp(), aa)):
        rgba = np.dstack([img, np.zeros((64, 64), np.uint8)])
        assert fn.score(_png(tmp_path, rgba, "clear.png")) == 0.0


def test_dithering_is_the_complement_and_not_a_variant(tmp_path):
    """The two footprints are opposites: alternating *pure* pixels, so no pixel
    is ever between its two neighbours - that is the whole distinction."""
    y, x = np.mgrid[:64, :64]
    img = np.where(((x + y) % 2)[..., None], [40, 60, 90], [70, 90, 120])
    p = _png(tmp_path, img, "d.png")
    assert dither.score(p) > 0.9
    assert aa.score(p) < 0.01


def test_a_near_checkerboard_scores_and_a_flat_fill_does_not(tmp_path):
    y, x = np.mgrid[:64, :64]
    two = np.where(((x + y) % 2)[..., None], [40, 60, 90], [70, 90, 120])
    assert dither.score(_png(tmp_path, two, "d.png")) > 0.9
    assert dither.score(_png(tmp_path, np.full((64, 64, 3), 128), "f.png")) == 0.0


def test_a_far_checkerboard_is_a_tiled_floor_and_not_dithering():
    """NEAR is the whole feature: dithering is two colours the eye averages."""
    y, x = np.mgrid[:64, :64]
    far = np.where(((x + y) % 2)[..., None], [0, 0, 0], [255, 255, 255])
    assert np.abs(far[0, 0] - far[0, 1]).sum() > dither.NEAR


def test_a_failed_decode_leaves_the_pending_set(tmp_path):
    """The merged `measure` stage writes a row for a file it cannot open, or
    the image is pending forever and starves every cheaper stage.

    `stats` and `pixels` are one `measure` stage now (redesign § 8), so a job
    carries outliers' columns too - and a failure has to be all-FAILED/NULL
    across every one of them, never an exception.
    """
    got = pixels._job((7, str(tmp_path / "nope.png")))
    assert got[:3] == (7, dither.FAILED, aa.FAILED)
    assert all(v is None for v in got[3:-1])   # every outliers column
    assert isinstance(got[-1], Exception)      # ...and what went wrong
    # both detector constants sort below every real answer
    assert aa.FAILED < 0 and dither.FAILED < 0


def test_a_1bit_dither_scores_and_a_1bit_diagonal_does_not():
    # black against white is past NEAR, so before TODO entry 107 both scored 0
    a = np.zeros((32, 32, 3), np.int16)
    a[(np.indices((32, 32)).sum(0) % 2) == 0] = 255
    assert dither.of(a) > 0.8
    line = np.zeros((32, 32, 3), np.int16)
    line[np.arange(32), np.arange(32)] = 255
    # a 1px diagonal is a 2x2 checkerboard at every step and never a 3x3 patch
    assert dither.of(line) == 0.0


def test_an_opaque_image_survives_the_measure_stage(tmp_path):
    """`fill` is 1.0 for every image with no alpha, and `snow.retire` retires at
    share >= 0.6. When `geom` joined the end of COLS both retire sites were
    reading the last column positionally, so every opaque row that went through
    `run` or `clean` was retired as snow (§ 14hl)."""
    d = scratch()
    arr = np.zeros((64, 64, 3), np.uint8)
    arr[16:48, 16:48] = 200          # one large opaque region: art, not noise
    p = _png(tmp_path, arr, "sprite.png")
    add(d, p, clean_path=p)
    d.commit()
    list(pixels.run(d))
    state, reason = d.execute("SELECT state, reason FROM images WHERE path=?", (p,)).fetchone()
    assert (state, reason) == ("live", None), (state, reason)
    # the two columns the bug swapped, read back from the row the stage wrote
    got = d.execute("SELECT snow, fill, tile_unit FROM image_stats WHERE image_id ="
                    " (SELECT id FROM images WHERE path=?)", (p,)).fetchone()
    assert got == (0.0, 1.0, 64), got
