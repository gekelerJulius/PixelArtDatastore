import numpy as np

from probes import unworm


def test_a_contour_between_two_flats_goes_and_an_outline_stays_unless_forced():
    a = np.zeros((5, 7, 3), np.uint8)
    a[:, 4:] = 200
    a[:, 3] = 100  # a mid-grey contour between black and light grey
    b = a.copy()
    b[:, 3] = (255, 0, 0)  # a red outline is not between them
    assert unworm.shares(a)[1] > 0 and unworm.shares(unworm.unworm(a))[1] == 0
    assert (unworm.unworm(b) == b).all()
    assert unworm.shares(unworm.unworm(b, 99))[1] == 0
    assert unworm.shares(unworm.unworm(a))[2] <= unworm.shares(a)[2]
