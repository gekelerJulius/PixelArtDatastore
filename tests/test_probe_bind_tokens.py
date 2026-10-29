import numpy as np

from probes.bind_tokens import code


def test_checkerboard_is_one_pattern_with_two_bindings_per_block():
    a = np.zeros((4, 4, 3), np.uint8)
    a[(np.indices((4, 4)).sum(0) % 2) == 1] = 255
    _, rel, pat, bind, key, _ = code(a)
    assert len(set(key.ravel().tolist())) <= 4
    assert pat == {20: 4}  # A B / B A, labels 0 1 1 0
    assert sum(bind.values()) == 8
    assert rel[-1 - 0] == 1  # the first pixel is the darker colour, coded absolutely
