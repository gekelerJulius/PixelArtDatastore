import numpy as np

from probes.token_render import NSLOT, PATS, decode, encode, tokens


def test_tokens_are_the_15_patterns_and_round_trip_exactly():
    assert len(PATS) == 15 and NSLOT.max() == 4
    a = np.random.default_rng(0).integers(0, 3, (16, 24, 3)).astype(np.uint8) * 80
    rgb, share, idx = encode(a)
    pat, slots = tokens(idx.astype(np.uint8))  # the scene cache stores idx as uint8
    assert (rgb[decode(pat, slots)] == a).all()
    assert ((slots >= 0).sum(-1) == NSLOT[pat]).all()
