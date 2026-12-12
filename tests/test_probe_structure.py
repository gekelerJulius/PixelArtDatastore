import numpy as np
from probes.structure import feats, NAMES


def test_line_and_flat():
    flat = np.zeros((32, 32, 3), np.uint8)
    f = dict(zip(NAMES, feats(flat)))
    assert f["edge"] == 0 and f["big"] == 1 and f["detail"] == 0
    line = flat.copy()
    line[16, 2:30] = 255  # one white 1-px stroke on black
    g = dict(zip(NAMES, feats(line)))
    assert g["stroke"] == 28 / 1024 and g["outline"] == 1 and g["dot"] == 0
    speck = flat.copy()
    speck[::4, ::4] = 255
    assert dict(zip(NAMES, feats(speck)))["dot"] == 64 / 1024
