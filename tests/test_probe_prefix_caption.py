import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_micro_f1_pools_over_rows_and_survives_a_resample():
    import prefix_caption as pc
    G = [{"hold", "stand"}, set(), {"two"}]
    T = [{"hold"}, {"sit"}, {"two"}]
    c = pc.f1(G, T)
    assert c.tolist() == [[1, 2, 1], [0, 0, 1], [1, 1, 1]]
    # 2 hits, 3 written, 3 wanted: pooled, not the mean of per-row F1 (0.556)
    assert np.isclose(pc.micro(c), 2 * 2 / 6)
    assert pc.micro(c[[1, 1, 1]]) == 0 and pc.micro(c[[2, 2]]) == 1
    assert pc.micro(pc.f1([set()], [set()])) == 0   # no words either side is not a 0/0


def test_pool_grid_keeps_each_patch_in_its_own_cell():
    import torch

    import prefix_caption as pc
    g = 3 * pc.G
    h = torch.zeros(1, g * g, 2)
    h[0, 4 * g + 7, 0] = 9.0          # row 4, col 7 -> cell (1, 2)
    out = pc.pool_grid(h)
    assert out.shape == (1, pc.G * pc.G, 2)
    assert out[0, 1 * pc.G + 2, 0] == 1.0 and out[0, :, 0].sum() == 1.0
