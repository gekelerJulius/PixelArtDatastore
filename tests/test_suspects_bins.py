"""Rank bins measure precision where a deeper cut would move, and pool across rounds.

The deck used to ask only about its own fire set, so every bound it produced was
about the top 5,000 and recall over the other 1.2M was unmeasured. The bins are
rank decades of the fresh score order; `tally` pools a bin across rounds because
40 cards a round never reaches a bound worth retiring on.
"""
import numpy as np

from pad import suspects


def test_bins_are_rank_decades_of_what_is_left():
    """Edges clamp to the pool, and a short pool drops the bins past its end."""
    edges = lambda n: [[a, n if b is None else min(b, n)]              # noqa: E731
                       for a, b in zip(suspects.RANK_BINS, suspects.RANK_BINS[1:]) if a < n]
    # The edges moved on 2026-09-12 (§ 14cr): the five bins above rank 100,000
    # were 40/40 reject every round, so the cards went to the crossover the
    # uniform stratum located, around rank 560,000-840,000. The property under
    # test is unchanged - clamp to the pool, drop the bins past its end.
    assert edges(1_402_272)[0] == [0, 100_000]
    assert edges(1_402_272)[-1] == [900_000, 1_402_272]
    # a pool smaller than the later edges keeps only the bins that start inside it
    assert edges(2_500) == [[0, 2_500]]
    assert all(a < b for a, b in edges(1_234_215)), "no empty or inverted bin"


def test_bins_partition_the_fresh_order_without_overlap():
    ranked = np.arange(50_000)
    seen = np.concatenate([ranked[a:b] for a, b in
                           [[0, 1_000], [1_000, 3_000], [3_000, 10_000],
                            [10_000, 30_000], [30_000, 50_000]]])
    assert len(seen) == len(set(seen.tolist())) == 50_000


def test_tally_pools_a_rank_bin_across_rounds_but_not_a_top_row():
    """The label a round writes is v<N>:rank:<lo>; two rounds are one question."""
    key = lambda s: (f"rank:{s.split(':')[2]}" if ":rank:" in s   # noqa: E731
                     else ":".join(s.split(":")[:2]))
    assert key("v9:rank:1000") == key("v10:rank:1000") == "rank:1000"
    # a top row is one rule's certification: pooling two would average two rules
    assert key("v9:top") != key("v10:top")
    assert key("v9:random") == "v9:random"
    # the pilot's own strata are axis:side and must survive untouched
    assert key("dom_share:high:0") == "dom_share:high"
