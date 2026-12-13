"""How much of a G1 draw's gap is colour assignment and how much is shape (owner, 2026-12-10: the shapes look right
where the colours are wrong). Off a G1 eval sheet (pad.gen.harness.tile: 4 blocks of real | draw, 8 rows, 64 px
cells at x3): each colour of a draw is repainted with the real window's most common colour under its pixels. That
keeps the draw's partition into regions and fixes only which colour each region gets - roughly B's job - so what
is still wrong after it is shape. An upper bound on colour fixing: a region gets the real colour it covers most.
    python probes/palette/g1_recolour.py SHEET OUT"""
import sys
from collections import Counter

import numpy as np
from PIL import Image

S, CELL, PAD = 3, 64, 24


def recolour(d, r):
    out, grey = d.copy(), (d == 128).all(-1) & (r == 128).all(-1)  # the tile's padding: outside both
    for c in np.unique(d[~grey].reshape(-1, 3), axis=0):
        at = (d == c).all(-1) & ~grey
        out[at] = Counter(map(tuple, r[at])).most_common(1)[0][0]
    return out


def main(sheet, out):
    a = np.asarray(Image.open(sheet).convert("RGB"))[::S, ::S]
    rows = []
    for b in range(4):
        for i in range(8):
            y, x = i * CELL, b * 2 * CELL
            r, d = a[y:y + CELL, x:x + CELL], a[y:y + CELL, x + CELL:x + 2 * CELL]
            rows.append(np.concatenate([r, d, recolour(d, r)], 1))
    half = len(rows) // 2
    grid = np.concatenate([np.concatenate(rows[:half], 0), np.full((half * CELL, PAD, 3), 255, np.uint8),
                           np.concatenate(rows[half:], 0)], 1)
    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
