"""The outline probe's measurement (TODO entry 104.2) on sprites drawn here."""
import numpy as np
from PIL import Image

from probes import outline_detector


def _sprite(ring):
    a = np.zeros((32, 32, 4), np.uint8)
    a[8:24, 8:24] = (200, 60, 60, 255)
    if ring:
        a[8, 8:24] = a[23, 8:24] = a[8:24, 8] = a[8:24, 23] = (20, 20, 20, 255)
    return Image.fromarray(a)


def test_a_dark_ring_reads_as_an_outline_and_a_flat_blob_does_not():
    dark, top2, _ = outline_detector.measure(_sprite(True))
    assert dark == 1.0 and top2 == 1.0
    assert outline_detector.measure(_sprite(False))[0] == 0.0


def test_no_background_abstains():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (32, 32, 3), np.uint8))
    assert outline_detector.measure(im) is None
