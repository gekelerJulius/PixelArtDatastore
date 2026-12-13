import numpy as np

from pad.gen import reward


def test_head_reads_the_gap_and_the_prompt():
    """Synthetic features: reals carry a shift the fakes lack, and their sig vector leans toward their own caption.
    The head must separate reals from fakes, and a real under its own caption from it under another's."""
    rng = np.random.default_rng(0)
    n = 400
    E = rng.standard_normal((n, 1152)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    noise = rng.standard_normal((n, 1152)).astype(np.float32)
    Rs, Fs = noise + 3 * E, rng.standard_normal((n, 1152)).astype(np.float32) + 0.3 * E
    Rd = rng.standard_normal((n, 1536)).astype(np.float32) + 0.5
    Fd = rng.standard_normal((n, 1536)).astype(np.float32)
    va, tr = np.arange(80), np.arange(80, n)
    _, sc = reward._fit_one((Rs, Rd), (Fs, Fd), E, tr, va, (1, 1, 1), 0.5, 0)
    assert sc["real"].mean() > sc["fake"].mean() + 1
    assert (sc["real"][:, None] > sc["mis"][None]).mean() > 0.8
