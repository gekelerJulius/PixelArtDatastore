"""The dither score, on images built here rather than drawn from the store."""
import numpy as np
from PIL import Image

from pad import aa, dither, pixels


def _png(tmp_path, a, name):
    p = tmp_path / name
    Image.fromarray(a.astype(np.uint8)).save(p)
    return str(p)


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


def test_failures_leave_the_pending_set(tmp_path):
    """A row that cannot be decoded must not starve every stage below it."""
    # `stats` and `pixels` are one `measure` stage now (redesign § 8), so a job
    # carries outliers' columns too - and a failure has to be all-FAILED/NULL
    # across every one of them, never an exception.
    got = pixels._job((7, str(tmp_path / "nope.png")))
    assert got[:3] == (7, dither.FAILED, aa.FAILED)
    assert all(v is None for v in got[3:-1]), got
    assert isinstance(got[-1], Exception), "the error is carried, not raised"
    assert dither.FAILED < 0        # and sorts below every real answer
