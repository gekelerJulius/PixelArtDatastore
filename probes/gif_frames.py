"""How much of the GIF corpus is animated, and what frame 0 costs us.

Cited by docs/measured/bookkeeping.md § 14dv. Every stage in this repo opens a
path with `Image.open` and never seeks, so a 300-frame walk cycle is embedded,
captioned, hashed and scored as whatever its first frame happens to be. This
measures how often that first frame is not the picture.
"""
import sys
import numpy as np
from PIL import Image
from pad import db as padb

N = int(sys.argv[1]) if len(sys.argv) > 1 else 600


def main():
    d = padb.connect()
    rows = d.execute("SELECT id, path, bytes, width, height FROM images"
                     " WHERE format = 'GIF' ORDER BY random() LIMIT ?", (N,)).fetchall()
    nf, blank, thin, ok = [], 0, 0, 0
    for r in rows:
        try:
            with Image.open(r["path"]) as im:
                n = getattr(im, "n_frames", 1)
                nf.append(n)
                if n == 1:
                    continue
                a0 = np.asarray(im.convert("RGBA"), np.int16)
                # how much ink frame 0 has against the busiest of a few others
                cov = []
                for j in {n // 3, n // 2, 2 * n // 3, n - 1}:
                    im.seek(j)
                    cov.append((np.asarray(im.convert("RGBA"), np.int16)[..., 3] > 8).mean())
                c0 = (a0[..., 3] > 8).mean()
                ok += 1
                if c0 < 0.02:
                    blank += 1          # frame 0 is empty: the file opens on nothing
                elif c0 < 0.5 * max(cov):
                    thin += 1           # frame 0 has half the ink of a later one
        except Exception as e:
            print(f"  skip {r['id']}: {e}")
    nf = np.array(nf)
    an = nf > 1
    print(f"{len(nf)} GIFs sampled")
    print(f"  animated           {an.sum():>5} ({an.mean():.1%})")
    print(f"  frames: median {int(np.median(nf[an]))}, mean {nf[an].mean():.1f}, "
          f"p90 {int(np.percentile(nf[an], 90))}, max {nf.max()}")
    print(f"  total frames/file  {nf.mean():.1f}")
    print(f"  frame 0 empty      {blank:>5} ({blank / max(ok, 1):.1%} of animated)")
    print(f"  frame 0 half-drawn {thin:>5} ({thin / max(ok, 1):.1%} of animated)")


if __name__ == "__main__":
    main()
