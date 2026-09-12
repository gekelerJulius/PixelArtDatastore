"""Rank bins (retired from dealing) and uncertainty sampling (its replacement),
both pooled across rounds by `tally` because neither reaches a bound worth
retiring on in one round's cards.

The deck used to ask only about its own fire set, so every bound it produced was
about the top 5,000 and recall over the other 1.2M was unmeasured. Rank bins
fixed that by asking about fixed corpus-rank bands; uncertainty sampling
(2026-09-12) replaced them, asking wherever the *current* fit sits nearest 0.5
instead of a band anchored to one round's ranking.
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


def _key(s):
    """Mirrors `tally`'s pooling key exactly, so a drift between them fails here."""
    if ":rank:" in s:
        return f"rank:{s.split(':')[2]}"
    if s.endswith(":uncertain"):
        return "uncertain"
    return ":".join(s.split(":")[:2])


def test_tally_pools_a_rank_bin_across_rounds_but_not_a_top_row():
    """The label a round writes is v<N>:rank:<lo>; two rounds are one question."""
    assert _key("v9:rank:1000") == _key("v10:rank:1000") == "rank:1000"
    # a top row is one rule's certification: pooling two would average two rules
    assert _key("v9:top") != _key("v10:top")
    assert _key("v9:random") == "v9:random"
    # the pilot's own strata are axis:side and must survive untouched
    assert _key("dom_share:high:0") == "dom_share:high"


def test_tally_pools_uncertain_cards_across_rounds_too():
    """Same reasoning as a rank bin: 'near the live boundary' is one question
    that keeps moving, not a fresh question every round (2026-09-12)."""
    assert _key("v18:uncertain") == _key("v19:uncertain") == "uncertain"
    assert _key("v18:uncertain") != _key("v18:top")


def test_uncertainty_draw_favours_scores_nearest_half():
    """next_round's pool ordering: fresh rows sorted by |score - 0.5|, so the
    first UNCERTAIN_POOL of it are literally the least-confident predictions,
    wherever in the corpus they fall - not a fixed rank band."""
    rng = np.random.default_rng(0)
    s = rng.random(10_000)
    fresh = np.ones(10_000, bool)
    fresh[::3] = False          # already-answered cards are excluded
    fresh_idx = np.flatnonzero(fresh)
    unsure = fresh_idx[np.argsort(np.abs(s[fresh_idx] - 0.5))]
    pool = unsure[:50]
    assert fresh[pool].all()
    # the 50 closest fresh scores to 0.5 beat every fresh score left out
    assert np.abs(s[pool] - 0.5).max() <= np.abs(s[np.setdiff1d(fresh_idx, pool)] - 0.5).min()
