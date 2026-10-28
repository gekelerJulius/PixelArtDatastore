import numpy as np

from probes.bench import paired_delta


def test_paired_delta_cancels_what_two_arms_share():
    rng = np.random.default_rng(0)
    lab = np.r_[np.ones(100), np.zeros(200)]
    a = rng.normal(size=300) + lab  # a fake-ish arm
    v, lo, hi = paired_delta(a, lab, a.copy(), lab)
    assert v == lo == hi == 0  # the same scores pair to exactly zero
    b = a + 0.3 * lab  # the same draws, every fake a little easier to spot
    v, lo, hi = paired_delta(a, lab, b, lab)
    assert 0 < lo < v < hi


def test_fake_vecs_reembeds_when_the_pixels_change(tmp_path, monkeypatch):
    from pad import embed
    from probes.bench import fake_vecs
    calls = []
    monkeypatch.setattr(embed, "images", lambda paths: calls.append(paths) or np.ones((len(paths), 4)) * len(calls))
    a = [np.zeros((4, 4, 3), np.uint8)]
    assert fake_vecs(tmp_path, "x", a)[0, 0] == 1
    assert fake_vecs(tmp_path, "x", a)[0, 0] == 1 and len(calls) == 1  # same pixels: cached
    assert fake_vecs(tmp_path, "x", [a[0] + 1])[0, 0] == 2  # same name, new pixels: not the old vectors
