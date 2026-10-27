import numpy as np

from probes import siglip_why as sw


def test_transforms_keep_the_reals_palette():
    rng = np.random.default_rng(0)
    a = (rng.integers(0, 4, (40, 48, 1)) * 60 + np.array([0, 10, 20])).astype(np.uint8)
    cols = {tuple(c) for c in a.reshape(-1, 3)}
    for out in (sw.snap(sw.blurred(a, 1.0), a), sw.snap(sw.down2(a), a), sw.speckle(a, 0.1, rng)):
        assert out.shape == a.shape and {tuple(c) for c in out.reshape(-1, 3)} <= cols
    assert (sw.speckle(a, 0.1, rng) != a).any()


def test_group_cv_reads_chance_on_twins_and_a_shift_when_there_is_one():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(100, 16))
    same, _ = sw.gauc(R + 0.01 * rng.normal(size=R.shape), R)  # each fake beside its own real: StratifiedKFold inverts
    shifted, xfer = sw.gauc(R + 0.5, R, ref=R + 0.5)
    assert abs(same - 0.5) < 0.15 and shifted > 0.9 and xfer > 0.9
