import numpy as np

from probes.pixeldit_ft import enlarge


def test_enlarge_is_nearest_and_centred():
    a = np.zeros((3, 2, 3), np.uint8)
    a[1, 0] = 255
    x = enlarge(a, 4, 16, 16)
    assert x.shape == (3, 16, 16) and set(np.unique(x)) == {-1.0, 1.0}  # no invented colours
    assert (x[:, 6:10, 4:8] == 1).all() and (x[:, 2:6, 4:8] == -1).all()  # one 4x4 block, rows padded 2 above
