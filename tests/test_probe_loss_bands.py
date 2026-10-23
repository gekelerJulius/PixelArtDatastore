import numpy as np

from probes.loss_bands import ms_weight, shares


def test_ms_weight_levels():
    # side 128 over a 32 px base: levels 0-2 cut at radius 32 and 16, so DC is 1 + 2 + 4 and a corner past Nyquist keeps level 0
    w = ms_weight(np.array([0.0, 20.0, 40.0, 90.0]), 128)
    assert list(w) == [7, 3, 1, 1]


def test_multiscale_moves_share_low():
    rng = np.random.default_rng(0)
    a = np.kron(rng.integers(0, 255, (8, 8, 3)), np.ones((16, 16, 1))).astype(np.uint8)  # big flat blocks
    a = np.clip(a.astype(int) + rng.integers(-20, 20, a.shape), 0, 255).astype(np.uint8)  # plus pixel noise
    for plain, ms in shares(a, 2).values():
        assert 0 < plain < ms < 1
