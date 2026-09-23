"""A rule retires nothing until both of its independent looks clear the bar.

The gate is the whole safety of `retire_fires`, so it is a pure function over
`tally` rows and tested with no store at all.
"""
from pad import suspects


def rows(lo):
    """`tally` output - (label, answered, rejected, lo, hi) - where only lo matters."""
    return [(s, 150, 150, v, 1.0) for s, v in lo.items()]


def test_both_looks_certify():
    assert suspects._certified(
        rows({"v9:top": 0.9629, "certify:v9 fresh": 0.9705}), "v9")


def test_one_look_is_not_enough():
    """A first pass is the luckiest of several rounds; that is what the second
    look exists to catch."""
    assert not suspects._certified(rows({"v9:top": 0.9629}), "v9")
    assert not suspects._certified(rows({"certify:v9 fresh": 0.9705}), "v9")


def test_the_biased_cohort_row_does_not_certify():
    """`certify:v9` pools the deck answers that helped place the rule and reads
    high for that reason; only the ` fresh` row is the certification."""
    assert not suspects._certified(
        rows({"v9:top": 0.99, "certify:v9": 0.99}), "v9")


def test_fails_closed():
    assert not suspects._certified([], "v9")
    assert not suspects._certified(
        rows({"v9:top": 0.99, "certify:v9 fresh": suspects.BAR - 0.001}), "v9")
    # another rule's certification is not this one's
    assert not suspects._certified(
        rows({"v10:top": 0.99, "certify:v10 fresh": 0.99}), "v9")
