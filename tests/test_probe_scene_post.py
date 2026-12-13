import numpy as np

from probes import scene_post


def test_merge_joins_close_shades_into_the_most_used():
    a = np.zeros((4, 4, 3), np.uint8)
    a[:, :3] = (100, 100, 100)
    a[:, 3] = (103, 103, 103)  # a step far under 0.08 Oklab
    a[0, 0] = (250, 20, 20)
    m = scene_post.merge(a, 0.08)
    assert len(np.unique(m.reshape(-1, 3), axis=0)) == 2 and (m[:, 3] == 100).all() and (m[0, 0] == (250, 20, 20)).all()


def test_steps_counts_one_big_step_per_boundary():
    a = np.zeros((4, 4, 3), np.uint8)
    a[:, 2:] = 255
    s = scene_post.steps(a)
    assert np.isclose(s[4], 4 / 24) and sum(s[:4]) == 0
