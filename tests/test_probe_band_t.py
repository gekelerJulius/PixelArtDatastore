import math

import numpy as np

from probes.band_t import bands, mass


def test_bands_dc_and_octave():
    # constant grey: all power is DC, n * mean^2 under the orthonormal DFT (SD3's resolution argument)
    c = np.full((32, 32, 3), 191, np.uint8)
    got = bands(c, 2)
    assert math.isclose(got[0], math.log(64 * 64 * (191 / 127.5 - 1) ** 2), rel_tol=1e-5)
    # a 5-cycle stripe lands in the [4, 8) octave and nowhere else above DC
    x = np.arange(64)
    s = (127.5 + 100 * np.sin(2 * np.pi * 5 * x / 64)).astype(np.uint8)
    got = bands(np.repeat(np.repeat(s[None, :, None], 64, 0), 3, 2), 1)
    assert np.nanargmax(got[1:]) + 1 == 3


def test_mass_is_the_window_share():
    assert math.isclose(mass(0, 0), math.erf(1.1 / math.sqrt(2)), rel_tol=1e-9)
    assert mass(5, 0) < 1e-3 < mass(5, 4)
