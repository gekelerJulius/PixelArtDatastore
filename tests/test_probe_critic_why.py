import numpy as np
import torch

from probes import critic_why
from probes.pixcolor import oklab


def test_palette_gap_is_the_median_nearest_other_colour():
    a = np.random.default_rng(0).integers(0, 255, (16, 16, 3)).astype(np.uint8)
    lab = np.unique(oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy().reshape(-1, 3), axis=0)
    dm = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
    np.fill_diagonal(dm, np.inf)
    assert np.isclose(critic_why.stats(a)[8], np.median(dm.min(1)), rtol=1e-5)
