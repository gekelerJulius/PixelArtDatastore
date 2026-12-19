"""Where the owner's 4s and 5s dither, is the colour an MSE loss would put
there in the artist's palette?

docs/generation/dithering.md argues that a regression loss, unsure which of
two colours a pixel takes, predicts their mean, and that dithering is the
artist's answer to the same question with only palette colours. That holds
only if the mean is usually *not* a palette colour - if it were, the artist
could have used it flat. This reads every near-colour 2x2 checkerboard
window (`dither.of`'s footprint, same NEAR) on the native grid of human-scored
4s and 5s, and per image reports:

* `mid_in` - share of distinct dithered pairs whose midpoint has a palette
  colour within MID_TOL (L1 over RGB), other than the pair itself;
* `base` - the same share over every pair of palette colours in the image
  that is as close as a dithered pair may be (L1 <= NEAR) - the chance rate,
  since a 60-colour palette has a colour near most midpoints by accident;
* `pair_l1` - median L1 between the two dithered colours;
* `cover` - share of native pixels inside at least one such window.

    .venv/bin/python probes/dither_midpoint.py
"""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from pad import answers, db, dither, pg, util
from pad.features import on_black, small

# ~3 levels a channel: close enough that an artist would call it the same
# shade, and below § 14jn's narrowest palette-gap band (<4 levels).
MID_TOL = 9
# a colour on fewer pixels than this is a stray (a merged JPEG speck), not
# part of the palette the artist chose
MIN_PX = 4
MAX_PAL = 400    # the pair loop is quadratic; p99 of the 5s' palettes is below it
CUT = 0.0178     # § 14at: precision 0.654 [0.568, 0.734] that the image is dithered


def one(path):
    a = small(on_black(Image.open(path)), dither.MAX_SIDE)
    tl, tr, bl, br = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    m = ((tl == br).all(-1) & (tr == bl).all(-1) & (tl != tr).any(-1)
         & (np.abs(tl - tr).sum(-1) <= dither.NEAR))
    if not m.any():
        return None
    cov = np.zeros(a.shape[:2], bool)
    for dy in (0, 1):
        for dx in (0, 1):
            cov[dy:dy + m.shape[0], dx:dx + m.shape[1]] |= m
    pairs = np.unique(np.sort(np.stack([tl[m], tr[m]], 1), axis=1).reshape(-1, 6), axis=0)
    pal, cnt = np.unique(a.reshape(-1, 3), axis=0, return_counts=True)
    pal = pal[cnt >= MIN_PX][:MAX_PAL] if (cnt >= MIN_PX).sum() >= 2 else pal

    def hit(x, y):
        d = np.abs(pal - (x + y) / 2).sum(1)
        d[(pal == x).all(1) | (pal == y).all(1)] = 1e9
        return d.min() <= MID_TOL

    hits = sum(hit(p[:3], p[3:]) for p in pairs)
    l1 = [np.abs(p[:3] - p[3:]).sum() for p in pairs]
    i, j = np.triu_indices(len(pal), 1)
    near = np.abs(pal[i] - pal[j]).sum(1) <= dither.NEAR
    base = np.mean([hit(pal[u], pal[v]) for u, v in zip(i[near], j[near])]) if near.any() else np.nan
    return hits / len(pairs), base, float(np.median(l1)), float(cov.mean()), len(pairs)


def main():
    c = db.connect()
    rows = c.execute(f"""
        SELECT i.clean_path, f.value FROM image_facts f
        JOIN images i ON i.id = f.image_id JOIN image_stats st ON st.image_id = i.id
        WHERE f.attr = 'pref' AND f.source = 'human' AND f.value IN ('4', '5')
          AND f.{answers.NOT_BULK} AND i.state = 'live' AND {pg.gate_sql()}
          AND st.dither >= ? AND i.clean_path IS NOT NULL""", (CUT,)).fetchall()
    out = {}
    for n, (path, s) in enumerate(rows):
        if n % 100 == 0:
            print(f"{n}/{len(rows)}", flush=True)
        try:
            r = one(path)
        except OSError:
            continue
        if r:
            out.setdefault(s, []).append(r)
    for s, rs in sorted(out.items()):
        mid, base, l1, cov, npairs = map(np.array, zip(*rs))
        ok = ~np.isnan(base)
        lo, hi = util.boot(lambda u, v: float(np.mean(u - v)), mid[ok], base[ok])
        print(f"score {s}: n={len(rs)}  per-image midpoint in palette "
              f"{mid.mean():.3f} against chance {base[ok].mean():.3f}, "
              f"diff {np.mean(mid[ok] - base[ok]):+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"pair L1 p50 {np.median(l1):.0f}  cover p50 {np.median(cov):.3f} "
              f"p90 {np.quantile(cov, .9):.3f}  pairs/img p50 {np.median(npairs):.0f}")


if __name__ == "__main__":
    main()
