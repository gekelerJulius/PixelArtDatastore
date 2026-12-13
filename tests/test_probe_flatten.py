import numpy as np

from probes import flatten


def test_near_shade_contours_go_and_far_colours_and_wide_bands_stay():
    rng = np.random.default_rng(0)
    a = np.full((24, 24, 3), (180, 40, 40), np.uint8)
    a[rng.random((24, 24)) < 0.2] = (170, 38, 38)  # a near shade scattered as grain
    a[8:16, 8:16] = (20, 20, 90)  # a far colour: an object
    a[:, 20:] = (120, 30, 30)  # a wide band of a ramp, far enough to be its own step
    b = flatten.flatten(a)
    assert not (b == (170, 38, 38)).all(-1).any()
    assert (b[8:16, 8:16] == (20, 20, 90)).all() and (b[:, 20:] == (120, 30, 30)).all()
