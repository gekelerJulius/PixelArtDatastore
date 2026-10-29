import numpy as np

from probes.vocab_tokens import blocks


def test_pattern_is_lightness_rank_within_the_block():
    # two 2x2 blocks with different palette ranks but the same light/dark shape are one token; a flipped order is not
    g = np.array([[5, 9, 2, 7, 7, 1],
                  [9, 9, 7, 7, 1, 7]])
    keys, colours = blocks(g, 2)
    assert keys[0] == bytes([0, 1, 1, 1]) and keys[1] == bytes([0, 1, 1, 1])
    assert keys[2] == bytes([1, 0, 0, 1])
    assert colours.tolist() == [2, 2, 2]
