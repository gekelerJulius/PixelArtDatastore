import numpy as np

from probes.artist_chain import canon, pool, ward_levels


def test_canon_is_palette_blind():
    assert canon([7, 7, 3, 7]) == canon([1, 1, 9, 1]) == (0, 0, 1, 0)


def test_ward_merges_nested_and_nearest_first():
    lab = np.array([[0.0, 0, 0], [0.01, 0, 0], [1.0, 0, 0], [1.02, 0, 0]])
    lv = ward_levels(lab, np.ones(4), [2, 3])
    l2 = lv[2][0]
    assert l2[0] == l2[1] and l2[2] == l2[3] and l2[0] != l2[2]
    l3 = lv[3][0]
    assert all(l2[i] == l2[j] for i in range(4) for j in range(4) if l3[i] == l3[j])  # nested
    assert l3[0] == l3[1] and len(set(l3)) == 3  # the closest pair goes first


def test_pool_majority_and_tie():
    lab = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.4, 0, 0]])
    idx = np.array([[0, 0, 0, 1], [0, 1, 1, 0]])
    out, ties, nonu = pool(idx, lab)
    assert out[0, 0] == 0 and ties == 0.5 and nonu == 1.0
