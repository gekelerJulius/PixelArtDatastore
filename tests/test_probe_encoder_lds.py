import numpy as np

from probes import encoder_lds


def test_lds_positive_for_smooth_field_zero_for_noise():
    g = 16
    yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    smooth = np.stack([np.cos(yy / 5), np.sin(xx / 5), np.ones((g, g))], -1)
    assert encoder_lds.lds(smooth) > 0.2
    noise = np.random.default_rng(0).normal(size=(g, g, 64))
    assert abs(encoder_lds.lds(noise)) < 0.02
