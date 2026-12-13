import numpy as np

from probes.text_probe import score


def test_score_retrieves_a_linear_map_and_not_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 32))
    y = x @ rng.normal(size=(32, 16))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    h1, _, _, _ = score(x, y, 200)
    assert h1.mean() > 0.9
    h1, _, _, _ = score(rng.normal(size=(600, 32)), y, 200)
    assert h1.mean() < 0.05
