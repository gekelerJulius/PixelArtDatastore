import random
from collections import Counter

from probes import content_chips as cc


def test_deal_mixes_sources_and_decoys_are_never_named():
    V = [f"n{k}" for k in range(20)]
    dealt, rng = Counter(), random.Random(0)
    caps = {"merged": {"n0", "n1", "n2", "n3"}, "florence2": {"n1"}}
    wd = {"n4": 0.9, "n5": 0.6, "n6": 0.2, "n1": 0.5}
    chips = cc.deal(caps, wd, V, dealt, rng)
    assert len(chips) == cc.PER_CARD
    decoys = [n for n, s in chips.items() if s == ["decoy"]]
    assert decoys and not set(decoys) & (set().union(*caps.values()) | set(wd))
    assert sum("merged" in s or "florence2" in s for s in chips.values()) >= cc.CAPS
    assert "n6" in chips and chips["n6"] == ["wd-lo"]     # the one below the cut
    assert sum(v for k, v in dealt.items() if isinstance(k, str)) == cc.PER_CARD


def test_wd_scores_a_noun_by_its_best_tag_ending_in_it():
    lemma = {"antlers": "antler", "sword": "sword", "field": "field"}
    got = cc.wd_nouns({"fake antlers": 0.5, "reindeer antlers": 0.7, "sword": 0.2,
                       "depth of field": 0.9}, {"antler", "sword"}, lemma)
    assert got == {"antler": 0.7, "sword": 0.2}
