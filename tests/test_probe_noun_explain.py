import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))


def test_the_top_noun_takes_its_double_down_and_leaves_an_unrelated_noun_alone():
    import noun_explain as ne
    # nouns 0 and 1 read the same direction, noun 2 an orthogonal one
    W = np.array([[1.0, 0.9, 0.0], [0.0, 0.1, 1.0]])
    D = W / np.linalg.norm(W, axis=0)
    x, b = np.array([2.0, 1.0]), np.zeros(3)
    z = x @ W + b
    assert np.allclose(ne.explain(x, W, b, D, 0), z)
    e = ne.explain(x, W, b, D, 1)
    assert e[0] == z[0] and e[1] < 0.2 < z[1] and np.isclose(e[2], z[2])
    R = np.clip(D.T @ D, 0, None)
    np.fill_diagonal(R, 0)
    n = ne.nms(z, R, 1, 1.0)
    assert n[0] == z[0] and n[1] < z[1] - 1.5 and np.isclose(n[2], z[2])
    assert np.allclose(ne.nms(z, R, 3, 0.0), z)


def test_wordnet_nests_the_three_relations():
    import noun_explain as ne
    r = ne.lexical(["sword", "blade", "weapon", "dagger", "tree"])
    assert r["syn"][0, 1] and not r["syn"][0, 2]
    assert r["hyper"][0, 2] and not r["hyper"][0, 3]
    assert r["sib"][0, 3] and not r["sib"][0, 4]
