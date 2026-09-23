"""Entry 47's agreement: per half and pooled, with the flips told apart."""
from pad import suspects


def test_agreement_counts_and_flips():
    rows = ([("again:uniform", 1, 1)] * 8 + [("again:uniform", 1, 0)]
            + [("again:uncertain", 0, 0)] * 3 + [("again:uncertain", 0, 1)] * 2)
    got = {s: r for s, *r in suspects.agreement(rows)}
    assert got["again:uniform"][:2] == [9, 8] and got["again:uniform"][4:] == [1, 0]
    assert got["again:uncertain"][:2] == [5, 3] and got["again:uncertain"][4:] == [0, 2]
    n, k, lo, hi, kr, rk = got["again:all"]
    assert (n, k, kr, rk) == (14, 11, 1, 2) and lo < k / n < hi
