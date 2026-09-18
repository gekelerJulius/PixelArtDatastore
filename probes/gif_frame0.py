"""Is a GIF's first frame the picture the corpus should be indexed on?

Cited by docs/measured/bookkeeping.md § 14dv. Every stage reads frame 0, so the
question is what the other frames would have said. SigLIP2 cosine between frame
0 and three later frames, on the scale this repo already calibrated: 0.99 is
where a pair is a recolour of one drawing (dupes.VETO), and two images drawn at
random average far below it (docs/measured/duplicates.md § 13).
"""
import os
import sys
import numpy as np
from PIL import Image
from pad import db as padb, embed

N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
K = 6      # frames sampled per GIF, evenly across it
TMP = os.environ.get("PAD_TMP", "/tmp")


def main():
    d = padb.connect()
    rows = d.execute("SELECT id, path FROM images WHERE format = 'GIF'"
                     " ORDER BY random() LIMIT ?", (N * 2,)).fetchall()
    jobs, kept = [], []
    for r in rows:
        if len(kept) >= N:
            break
        try:
            with Image.open(r["path"]) as im:
                n = getattr(im, "n_frames", 1)
                if n < K:
                    continue
                ps = []
                for j in [round(x * (n - 1) / (K - 1)) for x in range(K)]:
                    im.seek(j)
                    p = f"{TMP}/gf_{r['id']}_{j}.png"
                    im.convert("RGBA").save(p)
                    ps.append(p)
            kept.append(r["id"])
            jobs += ps
        except Exception:
            continue
    v = embed.images(jobs, batch=16)
    v = v.reshape(len(kept), K, -1)
    cos = np.einsum("ikd,id->ik", v[:, 1:], v[:, 0])   # frame 0 against the rest
    worst, mean = cos.min(1), cos.mean(1)
    # would a *better single frame* exist? the medoid is the frame closest to all
    # the others - the one summarising the animation - and this is the kill-gate
    # for a pass that re-picks every GIF's representative frame.
    all_cos = np.einsum("ikd,ijd->ikj", v, v)
    summ = (all_cos.sum(2) - 1) / (K - 1)              # per frame, mean cos to the rest
    print(f"{len(kept)} animated GIFs, {K} frames each, evenly spaced")
    print(f"  frame 0 summarises    {summ[:, 0].mean():.4f} mean cos to the other frames")
    print(f"  the medoid frame      {summ.max(1).mean():.4f}   (+{(summ.max(1)-summ[:,0]).mean():.4f})")
    print(f"  frame 0 IS the medoid  {(summ.argmax(1) == 0).mean():.1%}")
    for name, x in (("mean cos to frame 0", mean), ("worst frame", worst)):
        print(f"  {name:20} p10 {np.percentile(x, 10):.4f}  p50 {np.median(x):.4f}"
              f"  p90 {np.percentile(x, 90):.4f}")
    for c in (0.99, 0.95, 0.90, 0.80):
        print(f"  worst frame < {c:.2f}      {(worst < c).mean():>6.1%}")
    for p in jobs:
        os.remove(p)


if __name__ == "__main__":
    main()
