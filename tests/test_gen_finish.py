import numpy as np

from pad.gen.finish import twins


def test_twins_merges_near_colours_into_commonest():
    im = np.zeros((4, 4, 3), np.uint8)
    im[:] = (100, 100, 100)
    im[0, 0] = (101, 100, 100)          # twin of the commonest: merged into it
    im[3, 3] = (200, 30, 30)            # far: kept
    out = twins(im, 3)
    assert (out[0, 0] == 100).all() and tuple(out[3, 3]) == (200, 30, 30)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) == 2
