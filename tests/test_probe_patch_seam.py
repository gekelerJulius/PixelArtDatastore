import numpy as np

from probes.patch_seam import seam_ratio


def test_seams_only_and_uniform():
    # colour changes only across every 8th column/row: the whole excess sits on the border phase
    blocks = (np.indices((64, 64)) // 8).sum(0) % 2 * 200
    grid = np.repeat(blocks[..., None], 3, 2).astype(np.uint8)
    ratio, prof = seam_ratio([grid], 8)
    assert prof[0] == 1 and ratio > 100
    # independent noise changes colour at every phase alike
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 4, (128, 128, 3), dtype=np.uint8)
    assert abs(seam_ratio([noise], 8)[0] - 1) < 0.05
