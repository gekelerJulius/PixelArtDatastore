"""The two pieces of probes/dupes_sep.py that a wrong answer hides inside.

Offline: no store, no card. Both bugs these cover actually happened while
§ 14bg was being measured - `different canvas` scored as a proved relation
(27 of 63 "positives"), and an AUC quoted with no interval from 36 positives.
"""
import numpy as np

from probes import dupes_sep


def test_unknown_relations_score_in_neither_arm():
    cos = {"recolour": np.array([0.99, 0.98]),
           "copy": np.array([1.0]),
           "moved": np.array([0.97, 0.96, 0.95]),
           "different canvas": np.array([0.99, 0.99, 0.99, 0.99])}
    pos, neg, skipped = dupes_sep.arms(cos)
    assert len(pos) == 3 and len(neg) == 3
    # the whole point: four unknowns sitting at a positive-looking cosine, and
    # none of them in the arm they would have flattered.
    assert skipped == 4
    assert 0.99 not in neg


def test_auc_and_its_interval():
    hi, lo = np.linspace(0.9, 1.0, 60), np.linspace(0.5, 0.6, 60)
    a, (l, h) = dupes_sep.auc(hi, lo, boot=200)
    assert a == 1.0 and l == 1.0 == h            # separated, and known to be

    a, (l, h) = dupes_sep.auc(hi, hi.copy(), boot=200)
    assert abs(a - 0.5) < 0.02                   # identical arms: chance
    assert l < 0.5 < h                           # ...and the CI says so

    # an arm too small to conclude anything must not report a tight interval,
    # which is what quoting 0.7051 off 36 positives was doing. Overlapping on
    # purpose: a bootstrap cannot widen a *perfectly* separated small arm, and
    # dupes_sep.auc's docstring says so rather than pretending otherwise.
    a, (l, h) = dupes_sep.auc(np.array([0.9, 0.7, 0.5, 0.3]),
                              np.array([0.8, 0.6, 0.4, 0.2]), boot=500)
    assert h - l > 0.3

    assert np.isnan(dupes_sep.auc(hi, [])[0])


def test_matched_cut_carries_the_share_not_the_value():
    """Entry 37: a tower that moves every recolour up must move VETO with it."""
    old = np.linspace(0.95, 1.0, 101)
    share, cut, (lo, hi) = dupes_sep.matched(old, old + 0.005, veto=0.99, boot=200)
    assert abs(share - 0.2) < 0.02
    assert abs(cut - 0.995) < 0.001
    assert lo <= cut <= hi
    # a monotone squash keeps the same pairs above the cut
    new = old ** 8
    share, cut, _ = dupes_sep.matched(old, new, veto=0.99, boot=50)
    assert abs(np.mean(new >= cut) - share) < 0.02
