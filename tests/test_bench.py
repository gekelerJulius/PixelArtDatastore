"""The benchmark's own scoring, on vectors whose answer is known.

Nothing here loads a model: `pad bench` is what runs the real thing. This is
the guard on the scoring maths, and in particular on the NaN trap — a model
that overflows its dtype used to score a perfect 1.000.
"""
import numpy as np
import pytest

from pad.bench import retrieval


def test_a_perfect_embedding_beats_a_random_one():
    lab = np.array(list("aabb"))
    good = np.eye(4, dtype=np.float32)[[0, 0, 1, 1]]
    assert retrieval(good, lab, k=2) == (1.0, 1.0)
    bad = np.eye(4, dtype=np.float32)[[0, 1, 0, 1]]
    assert retrieval(bad, lab, k=2)[0] == 0.0


def test_nan_vectors_are_refused_not_scored():
    """NaN sorts after the -inf that excludes an item from its own neighbours,
    so every item retrieves itself and a broken model scores 1.000. Say so."""
    lab = np.array(list("aabb"))
    with pytest.raises(AssertionError, match="NaN"):
        retrieval(np.full((4, 4), np.nan, np.float32), lab, k=2)
