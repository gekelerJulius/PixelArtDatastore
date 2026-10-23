import numpy as np

from probes import scene_critic


def test_projecting_out_the_separating_axis_blinds_the_critic():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 16))
    lab = np.r_[np.ones(100), np.zeros(100)]
    w = np.eye(16)[3]
    A[:100] += 3 * w
    assert scene_critic.probe(A, lab) > 0.95
    assert scene_critic.probe(scene_critic.project_out(A, 5 * w), lab) < 0.7
    (top, word), *_ = scene_critic.phrases(A, lab, np.eye(16)[[0, 3]], ["other", "axis"])
    assert word == "axis" and top > 0.95
