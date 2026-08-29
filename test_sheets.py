"""Grid detection: the cut has to land on the sheet's real cell boundaries.

An LPC character sheet is the case that broke it: ink bands wobble a pixel
either side, the min-diff pitch read 62 for a real 64, and the grid walked off
true until every cell held halves of two sprites.
"""
import numpy as np

from pad import groups


def sheet(rows, cols, pitch, jitter=(0, 2, -2, 1)):
    """A sheet of `pitch`-sized cells, each holding a blob whose position
    inside its cell wobbles — which is what a drawn sprite does."""
    a = np.zeros((rows * pitch, cols * pitch, 4), np.uint8)
    for r in range(rows):
        for c in range(cols):
            dy, dx = jitter[(r + c) % len(jitter)], jitter[(r * 2 + c) % len(jitter)]
            y, x = r * pitch + pitch // 4 + dy, c * pitch + pitch // 4 + dx
            a[y:y + pitch // 2, x:x + pitch // 2] = 255
    return a


def test_pitch_does_not_drift():
    g = groups._grid(sheet(21, 13, 64), groups._bg_mask(sheet(21, 13, 64)))
    assert g, "no grid found"
    assert g[0] == [(y, y + 64) for y in range(0, 21 * 64, 64)], g[0][:4]
    assert g[1] == [(x, x + 64) for x in range(0, 13 * 64, 64)], g[1][:4]


def test_few_bands_cut_on_the_cell_not_the_ink():
    a = sheet(2, 3, 32, jitter=(0, 1, -1, 0))   # tolerance scales with pitch
    g = groups._grid(a, groups._bg_mask(a), min_cells=4)
    assert g == ([(0, 32), (32, 64)], [(0, 32), (32, 64), (64, 96)]), g


def test_margin_sheet_is_not_snapped_through_its_sprites():
    """Cells offset from the canvas grid must not be snapped onto it: the
    divisor that tiles the axis would run straight through every sprite."""
    a = np.zeros((70, 70, 4), np.uint8)
    for r in range(2):
        for c in range(2):
            a[20 + r * 33:20 + r * 33 + 25, 20 + c * 33:20 + c * 33 + 25] = 255
    g = groups._grid(a, groups._bg_mask(a))
    ink = ~groups._bg_mask(a)
    for axis, bands in enumerate(g or ()):
        for s, e in bands[1:]:
            assert not ink.take(s - 1, axis).any() or not ink.take(s, axis).any(), \
                f"cut at {s} on axis {axis} runs through ink"


if __name__ == "__main__":
    test_pitch_does_not_drift()
    test_few_bands_cut_on_the_cell_not_the_ink()
    test_margin_sheet_is_not_snapped_through_its_sprites()
    print("ok")
