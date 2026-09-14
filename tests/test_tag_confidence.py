from collections import Counter

from probes import tag_confidence as tc


def test_fill_caps_each_band_card_and_tag():
    scored = [(i, {"no humans": 0.95, "solo": 0.6, f"t{i}": 0.1, f"u{i}": 0.3, f"v{i}": 0.2,
                   f"w{i}": 0.08, f"x{i}": 0.4, f"y{i}": 0.75})
              for i in range(200)]
    cards, short = tc.fill(scored, per_band=10, per_card=3, per_tag=2)
    chips = [(t, p) for c in cards.values() for t, p in c.items()]
    bands = Counter(tc.band(p) for _, p in chips)
    assert all(n <= 10 for n in bands.values())
    assert all(len(c) <= 3 for c in cards.values())
    assert Counter(t for t, _ in chips)["no humans"] <= 2      # the per-tag cap
    assert not +short or short[tc.band(0.95)] > 0             # only the capped band may run short
    assert tc.band(0.05) == 0 and tc.band(0.35) == 3 and tc.band(1.0) == len(tc.EDGES) - 2
