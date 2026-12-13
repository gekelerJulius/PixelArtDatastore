"""Entry 98's cheap extra: the stacking weight w, tuned on a second held-out
author sample.

`[unit(siglip2), unit(visreg)] / sqrt(2)` is w = 1/2, and that weight was never
tuned: the entry's table (authors +.037, frames +.012, variants -.092) is the
score at that one point. Stacking two unit vectors at w gives a cosine of
`(w^2 cos_s + (1-w)^2 cos_v) / (w^2 + (1-w)^2)`, so w is one number.

w is picked on authors the scored sample is not. `visreg_eval.authors` takes the
first 1,500 held-out authors under seed 0, so the tuning set is the authors
after that, under seed 1. Frames and variants are read at the chosen w and
never used to choose it: the variants row is -.092 at w = 1/2 and a weight that
flatters the author proxy is exactly the confounding entry 103 is meant to
break, so the two other sets are the check, not the vote.

The visreg vectors for rows outside the probe's npz are a forward pass, and
`visreg.load(ckpt, "cpu")` runs it on cores 8-19: 38.9 img/s on cached author
rows, 9.7 on frames from files, 15 min for all three sets (2026-10-09, § 14ho)
with the card left alone. The same author rows read 14.7 img/s two hours
earlier, so it is not a rate to plan on.

Run: taskset -c 8-19 env -u PYTHONPATH PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/visreg_stack_w.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "probes")
from pad import bench, db, dupes, viscache, visreg  # noqa: E402
import visreg_eval as ve  # noqa: E402

CKPT = str(viscache.ROOT / "runs/main/step-0070600.pt")
WS = (0.3, 0.4, 0.5, 0.6, 0.7)


def cache_arms(c, cache, model, ids, lab):
    """(siglip2, visreg, lab) unit vectors for the cache rows that have both."""
    j = np.searchsorted(cache.ids, ids).clip(0, len(cache) - 1)
    ok = (cache.ids[j] == ids) & (cache.hw[j, 0] > 0)
    sid, sv = dupes.vectors(c, device="cpu",
                            where=f"image_id IN ({','.join(map(str, ids[ok]))})")
    ok &= np.isin(ids, sid)
    ids, lab, j = ids[ok], lab[ok], j[ok]
    t = time.time()
    ours = visreg.vectors(model, "cpu", cache, j, batch=256, workers=12)
    dt = time.time() - t
    print(f"  visreg pass: {len(ids):,} rows in {dt:.0f}s = {len(ids) / dt:.1f} img/s",
          flush=True)
    return ve._unit(sv.numpy()[np.searchsorted(sid, ids)]), ve._unit(ours), lab


def report(name, s, v, lab, vote=True):
    """mAP@10 and cat@1 at each w, with the paired difference against SigLIP2."""
    base = bench.retrieval_hits(s, lab)
    out = {}
    print(f"{name}: {len(lab):,} rows, {len(set(lab)):,} labels", flush=True)
    # the question is whether a tuned w beats the shipped 1/2, so each w is
    # also paired against that arm: its interval is the bound on what tuning
    # buys, which the difference against SigLIP2 does not give.
    half = bench.retrieval_hits(np.hstack([s, v]), lab)[1]
    for w in WS:
        h = bench.retrieval_hits(np.hstack([w * s, (1 - w) * v]), lab)
        d = h[1] - base[1]
        lo, hi = ve.boot(d, lab)
        e = h[1] - half
        elo, ehi = ve.boot(e, lab)
        out[w] = (float(h[1].mean()), float(h[0].mean()), float(d.mean()), lo, hi)
        print(f"  w={w:.1f}  mAP {h[1].mean():.4f}  cat@1 {h[0].mean():.4f}"
              f"   d(mAP vs siglip2) {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"   vs w=0.5 {e.mean():+.4f} [{elo:+.4f}, {ehi:+.4f}]", flush=True)
    best = max(out, key=lambda w: out[w][0])
    print(f"  {name}: best w={best:.1f} by mAP"
          + ("" if vote else " (check only, not a vote)"), flush=True)
    return best, out


def main():
    c = db.connect()
    cache = viscache.Cache()
    held = viscache.held_out(c, cache)
    model, dev = visreg.load(CKPT, "cpu")

    ids, lab = ve.authors(c, cache, held, seed=1, start=ve.AUTHORS)
    w, _ = report("authors2 (tuning set)", *cache_arms(c, cache, model, ids, lab))

    ids, lab = ve.families(c)
    report("variants (proved families)", *cache_arms(c, cache, model, ids, lab), vote=False)

    paths, lab = ve.frames(c, cache, held)
    s = ve._unit(ve._siglip_frames(list(paths)))
    t = time.time()
    v = ve._unit(ve._ours_frames(model, dev, list(paths)))
    dt = time.time() - t
    print(f"  visreg pass: {len(paths):,} frames in {dt:.0f}s = {len(paths) / dt:.1f} img/s",
          flush=True)
    report("frames (held-out animations)", s, v, lab, vote=False)
    print(f"\nchosen w = {w:.1f} (the shipped stacking is 0.5)", flush=True)


if __name__ == "__main__":
    main()
