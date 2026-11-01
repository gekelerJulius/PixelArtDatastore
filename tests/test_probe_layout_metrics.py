import numpy as np

from probes.layout_metrics import grid, stats


def test_grid_keeps_aspect_on_the_long_side():
    assert grid(np.zeros((64, 128, 3), np.uint8)).shape == (8, 16, 3)


def test_stats_flat_field_and_centred_subject():
    flat = stats(grid(np.full((64, 64, 3), 200, np.uint8)))
    assert flat[0] == 1.0 and flat[1] < 1e-6  # all background, no edges
    a = np.full((96, 96, 3), 200, np.uint8)
    a[36:60, 36:60] = (200, 30, 30)
    bg, edge, centre, spread, lstd, parts = stats(grid(a))
    assert bg > 0.8 and edge > 0 and centre > 0.9 and spread < 0.3 and parts >= 1
