import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_a_commitment_moves_the_rest_and_a_beam_hedges_the_first_pick():
    import noun_chain as nc
    z = np.array([2.0, 1.9, 0.0, -1.0, -2.0, -3.0])
    B = np.zeros((6, 6))
    for f in (nc.greedy, nc.beam):          # no company terms: the head, untouched
        assert np.allclose(f(z, B, 3), z)
    B[0, 2], B[1, 2] = -5.0, +5.0           # noun 0 rules noun 2 out, noun 1 calls it in
    g = nc.greedy(z, B, 1)
    assert g[0] == 2.0 and g[2] == -5.0     # committed at its own logit; the rest re-read
    b = nc.beam(z, B, 1, width=2)
    assert -5.0 < b[2] < 5.0                # both first picks weigh in, not the top one alone
