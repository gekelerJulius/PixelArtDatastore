"""The three-tier deck (2026-09-13): both tier sizes read off one curve of
P(bad | rank), probe bands around each, and one card per recolour family.

The sizes decide what a round certifies and what a train set may hold, so an
off-by-one here moves a tier by a card's worth of images without any number
looking wrong.
"""
import numpy as np
import pytest

from pad import suspects


def _ranked(n=1_000):
    x = (np.arange(n) + 0.5) / n
    y = np.where(x < 0.3, 1.0, np.where(x < 0.4, 0.8, 0.0))
    return x, y


def test_tiers_end_where_the_edge_band_and_the_bottom_share_say():
    x, y = _ranked()
    # size 307's lowest 15 are 8 at 1.0 and 7 at 0.8 = 0.907; 308's are 0.893
    # 600 clean then 15 at 0.8 is 12/615 = 1.95%; 16 is 12.8/616 = 2.08%
    assert suspects._tiers(x, y, 1_000) == (307, 615)


def test_tiers_never_overlap_and_read_nothing_as_nothing():
    x, _ = _ranked()
    assert suspects._tiers(x, np.ones(1_000), 1_000) == (1_000, 0)
    assert suspects._tiers(x, np.zeros(1_000), 1_000) == (0, 1_000)
    assert suspects._tiers(x[:0], x[:0], 1_000) == (0, 0)


def test_train_share_is_the_widest_the_pooled_cards_confirm():
    # 300 clean cards, then every card rejected: 3/303 bounds at 0.0287, 4/304 at 0.0334
    share = np.arange(1, 401) / 1_000
    ok = (share <= 0.300).astype(float)
    got = suspects._train_share(share, ok, 1.0)
    assert got[:3] == (0.303, 303, 3) and got[3] <= 0.03 and got[4]
    assert suspects._train_share(share, ok, 0.25)[:3] == (0.25, 250, 0)      # the curve's ceiling caps it

    # 50 clean bound at 0.071, so nothing confirms: the widest at <= 2% is 1/51
    got = suspects._train_share(share[:100], (share[:100] <= 0.050).astype(float), 1.0)
    assert got[:3] == (0.051, 51, 1) and not got[4]
    assert suspects._train_share(share[:0], ok[:0], 1.0) == (0.0, 0, 0, 1.0, False)


def test_a_card_keeps_its_place_from_the_bottom_when_the_top_is_retired():
    # dealt at ranks 700, 100 and unranked of 1,000; then the top 400 are retired
    share, live = suspects._placed(np.array([1_000 - 700, 1_000 - 100, np.nan]), 600)
    assert share[0] == 0.5 and list(live) == [True, False, False]


def test_steps_follow_the_last_move_within_bounds():
    assert suspects._step(110, 100) == pytest.approx(0.1)
    assert suspects._step(100, None) == suspects.STEP_MAX
    assert suspects._step(100, 100) == suspects.STEP_MIN
    assert suspects._moved(100, None) == float("inf")


def test_probe_bands_are_each_rules_own_band_at_three_sizes():
    by = np.arange(10_000)
    strata = dict((s, pool) for s, pool, _ in suspects._probe_strata("v1", by, 4_000, 5_000, 0.5, 0.1))
    # 6,000 would reach into the 5,000 train tier, so it stops at its edge
    assert set(strata) == {"v1:rband:2666", "v1:rband:4000", "v1:rband:5000",
                           "v1:tband:4545", "v1:tband:5000", "v1:tband:5500"}
    assert list(strata["v1:rband:4000"]) == list(range(3_800, 4_000))     # the tier's lowest 5%
    assert list(strata["v1:tband:5000"]) == list(range(5_000, 5_250))     # the train tier's highest 5%

    floor = suspects._probe_strata("v1", by, 0, 0, 0.5, 0.5)
    assert [s for s, _, _ in floor] == ["v1:rband:1000", "v1:tband:1000"]
    assert [s for s, _, _ in suspects._probe_strata("v1", by, 0, 0, 0.5, 0.5, sides=("tband",))] == ["v1:tband:1000"]


def test_pick_draws_again_for_a_later_stratum_and_one_card_per_family():
    rng = np.random.default_rng(0)
    picks = suspects._pick([("a", np.arange(10), 10), ("b", np.arange(15), 5)], rng)
    assert {r for r, (s, _) in picks.items() if s == "b"} == set(range(10, 15))

    family = {r: r // 10 for r in range(100)}        # ten families of ten
    picks = suspects._pick([("a", np.arange(100), 10), ("b", np.arange(100), 5)], rng, family)
    assert len(picks) == 10 and len({family[r] for r in picks}) == 10
    assert all(s == "a" for s, _ in picks.values())
