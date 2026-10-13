import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_the_deck_shows_no_merge_that_saw_the_label():
    # the stored `merged` on the eval rows was written with gt-corpus in its
    # prompt (§ 14hu); a pair naming it would hand the owner a circular arm
    import merge_ablate as m
    arms = {a for _, a, b in m.PAIRS} | {b for _, a, b in m.PAIRS}
    assert arms <= set(m.ARMS) | {"stored qwen3-vl"}
    assert m.REF in m.ARMS and "qwen3-vl" in m.ARMS[m.REF]
