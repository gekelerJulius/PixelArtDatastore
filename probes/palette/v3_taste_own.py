"""How many training rows would a taste cut keep, scored on each row's own image (owner 2026-12-16: anneal on clean
pixel art, taste > 3 or 3.5)?

taste.npy gives a window its source's score, and 80% of v3's training rows are windows: a patch of sky cut from a
4.5 scene reads 4.5. Here the store's taste head (judges.Heads' ridge, scratchpad/pref_head.pkl) scores a uniform
sample of the rows Data.tilt can draw on their own vectors: a whole image's stored sig.npy one, an encoded window's
crop_sig one (an unencoded window has none). It prints each cut's share and row count and how the own score relates
to the stored one. Read 2026-12-16 (4,000 whole rows, 20,000 windows): whole own = stored (r 1.00, mean 2.72);
windows own 2.32 against stored 2.87, r 0.59; >= 3.0 keeps ~553k rows, >= 3.25 ~226k, >= 3.5 ~74k, >= 4.0 ~3k of
the 2.70M scorable (1.95M whole, 0.75M encoded windows), where the stored score put 12.4% of windows at >= 3.5.

    .venv/bin/python probes/palette/v3_taste_own.py [--root scratchpad/v3] [--whole 4000] [--win 20000]
"""
import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="scratchpad/v3")
    ap.add_argument("--head", default="scratchpad/pref_head.pkl")
    ap.add_argument("--whole", type=int, default=4000)
    ap.add_argument("--win", type=int, default=20000)
    a = ap.parse_args()
    z = np.load(f"{a.root}/side.npz")
    ri = z["row_img"]
    stored = z["taste"][ri]
    win = np.load(f"{a.root}/kind.npy").astype(bool)
    done = np.load(f"{a.root}/crop_done.npy")
    pool = ~z["held2"] & ~(z["rej"][ri] >= 0.5)  # Data's training pool
    cw, cc = np.flatnonzero(pool & ~win), np.flatnonzero(pool & win & done)
    g = np.random.default_rng(0)
    sw, sc = np.sort(g.choice(cw, a.whole, replace=False)), np.sort(g.choice(cc, a.win, replace=False))
    with open(a.head, "rb") as f:
        mdl, text = pickle.load(f)
    score = lambda V: np.clip(mdl.predict(np.hstack([V @ text.T, V])), 1, 5)
    sig = np.load(f"{a.root}/sig.npy", mmap_mode="r")
    csig = np.load(f"{a.root}/crop_sig.npy", mmap_mode="r")
    N, own = {"whole": len(cw), "window": len(cc)}, {}
    print(f"training pool {pool.sum():,}: whole {len(cw):,}, encoded windows {len(cc):,}, "
          f"unencoded windows {(pool & win & ~done).sum():,}")
    for name, src, rows in (("whole", sig, sw), ("window", csig, sc)):
        t, st = score(np.asarray(src[rows], np.float32)), stored[rows]
        ok = ~np.isnan(st)
        r = np.corrcoef(t[ok], st[ok])[0, 1]
        print(f"{name}: own mean {t.mean():.2f}, stored {np.nanmean(st):.2f}, r {r:.2f}; "
              f"stored >= 3.5 {(st[ok] >= 3.5).mean():.3f}")
        own[name] = t
    for c in (3.0, 3.25, 3.5, 4.0):
        n = {k: int((own[k] >= c).mean() * N[k]) for k in N}
        print(f"own >= {c}: ~{sum(n.values()):,} rows ({n['whole']:,} whole + {n['window']:,} windows)")


if __name__ == "__main__":
    main()
