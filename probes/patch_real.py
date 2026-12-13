"""Moonshot gate M1: is SigLIP's tell local? Rebuild a draw entirely out of real artists' 8x8 patches (2026-10-29).

Every arm since 2026-10-20 sits at SigLIP 0.65-0.99 and § 14ke reads the tell as local texture (speckle, grain,
low contrast). If that is right, a draw whose every neighbourhood is a real artist's patch should read near the
floor, and generation becomes "compose with a model, render from the corpus" (non-parametric texture optimisation,
Kwatra et al. 2005, over a bank of real scene patches). If it stays high, the tell is above the patch scale and no
renderer-side idea reaches it.

EM rounds: nearest real patch (Oklab, faiss PCA+IVF) for each 8x8 window at stride 4; each pixel then takes the
medoid of its covering patches' colours, so every output colour is one an artist placed (a mean would invent one).

    taskset -c 8-19 env OMP_NUM_THREADS=12 BENCH=scratchpad/scene128 PYTHONPATH=. \
        .venv/bin/python probes/patch_real.py SRC_DIR [ARM] OUT_DIR
"""
import json
import os
import pickle
import sys

import numpy as np

P, S = 8, 4
BANK_N = int(os.environ.get("BANK_N", "1500"))  # scenes in the bank; ~3k patches each at stride 4
ROUNDS = int(os.environ.get("ROUNDS", "3"))
# SNAP=1: every round ends with each pixel snapped to the source image's own colours (Oklab nearest). The first
# gate's rebuilt reals read SigLIP 0.991 with 669-1,992 colours where the source had 7-10, so this asks whether a
# shared palette is the whole tell (multiref-and-tokens.md, gate T1)
SNAP = os.environ.get("SNAP") == "1"
# QUILT=1: image quilting (Efros & Freeman 2001) in place of the medoid vote. T1 left SigLIP at 0.979 with the
# palette fixed and named seams as the rest of the tell, but its join was the crudest one: no term for agreeing
# with a neighbour, and every overlap pixel a vote. Here each block is picked from its K nearest real patches for
# matching the target plus matching what is already placed, and joins along the minimum-error path through the
# overlap, so every pixel comes whole from one artist's patch (multiref-and-tokens.md, gate T2)
QUILT = os.environ.get("QUILT") == "1"
# STRUCT=1 (with QUILT and SNAP): match each patch's Oklab pattern with its own mean removed, and move the pick to
# the target's mean before the snap. T2's quilting left SigLIP at 0.976: seams were gone and dither and outlines
# still blotched, because a patch had to be drawn in the target's colours to be near it. Mean-free, the same bank
# is colour-blind (multiref-and-tokens.md, gate T3)
STRUCT = os.environ.get("STRUCT") == "1"
Q_STRIDE, Q_K = int(os.environ.get("Q_STRIDE", "6")), int(os.environ.get("Q_K", "32"))
# FINE=f (with QUILT): the share of 4x4 cells, worst 8x8 match first, re-quilted from a bank of 4x4 patches against
# the kept 8x8 pixels as overlap. T0: even 65k 8x8 entries miss 80% of busy blocks while 2x2-4x4 patterns recur,
# so outlines and eyes need the smaller tokens; f is the split cost, since at f=1 a rebuild of a real is a
# near-copy and no longer says the output is made of real artists' strokes (multiref-and-tokens.md, gate T4)
FINE = float(os.environ.get("FINE", "0"))


def lab(a):
    import torch

    from probes.pixcolor import oklab
    return oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy()


def starts(n, S=S, P=P):
    s = list(range(0, n - P + 1, S))
    return s if s[-1] == n - P else s + [n - P]


def windows(a, P=P):
    S = P // 2
    ys, xs = starts(a.shape[0], S, P), starts(a.shape[1], S, P)
    return np.stack([a[y:y + P, x:x + P].reshape(-1) for y in ys for x in xs]), [(y, x) for y in ys for x in xs]


def bank(exclude):
    """[(index, patches)] for 8x8 and, with FINE, 4x4 windows of the same BANK_N scenes."""
    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = [r for r in pickle.load(fh) if r[0] not in exclude]
    pick = np.random.default_rng(0).choice(len(rs), BANK_N, replace=False)
    ims = [rs[i][1][..., :3] for i in pick]
    del rs
    return [_index(np.concatenate([windows(a, p)[0] for a in ims]).astype(np.uint8), p) for p in (P, 4)[:1 + (FINE > 0)]]


def _index(rgb, p):
    import faiss

    def feat(r):
        X = lab(r.reshape(-1, 3)).reshape(len(r), -1)
        return centred(X) if STRUCT else X
    # in chunks: T3 showed bank coverage is the lever, and 6,000 scenes' float patches are 18 GB at once
    idx = faiss.index_factory(rgb.shape[1], "PCA48,IVF4096,Flat")
    idx.train(feat(rgb[np.random.default_rng(1).choice(len(rgb), min(len(rgb), 300_000), replace=False)]))
    for c in range(0, len(rgb), 1_000_000):
        idx.add(feat(rgb[c:c + 1_000_000]))
    faiss.extract_index_ivf(idx).nprobe = 16
    print(f"bank: {len(rgb):,} {p}x{p} patches from {BANK_N} scenes", flush=True)
    return idx, rgb


def centred(X):
    """(n, 3P^2) Oklab patches -> each minus its own mean colour."""
    X = X.reshape(len(X), -1, 3)
    return (X - X.mean(1, keepdims=True)).reshape(len(X), -1)


def seam(e):
    """(n, m) error -> the column per row of the cheapest top-to-bottom path, steps of at most one column."""
    c = e.astype(np.float64).copy()
    for r in range(1, len(c)):
        pad = np.pad(c[r - 1], 1, constant_values=np.inf)
        c[r] += np.minimum(np.minimum(pad[:-2], pad[1:-1]), pad[2:])
    path = [int(c[-1].argmin())]
    for r in range(len(c) - 2, -1, -1):
        j = path[-1]
        lo = max(j - 1, 0)
        path.append(lo + int(c[r, lo:j + 2].argmin()))
    return np.array(path[::-1])


def quilt(a, idx, rgb, P=P, stride=Q_STRIDE, init=None):
    """init=(out, ol, done): pixels already placed; only blocks touching the rest are quilted, against them."""
    ys, xs = starts(a.shape[0], stride, P), starts(a.shape[1], stride, P)
    out, ol, done = (np.zeros_like(a), np.zeros(a.shape, np.float32), np.zeros(a.shape[:2], bool)) if init is None \
        else (init[0].copy(), init[1].copy(), init[2].copy())
    at = [(y, x) for y in ys for x in xs if not done[y:y + P, x:x + P].all()]
    if not at:
        return out, ol
    T = lab(np.stack([a[y:y + P, x:x + P] for y, x in at]).reshape(-1, 3)).reshape(len(at), P, P, 3)
    _, nn = idx.search(centred(T.reshape(len(at), -1)) if STRUCT else T.reshape(len(at), -1), Q_K)
    C = rgb[np.maximum(nn, 0)].reshape(len(at), Q_K, P, P, 3)
    CL = lab(C.reshape(-1, 3)).reshape(C.shape)
    if STRUCT:
        CL = CL - CL.mean((2, 3), keepdims=True) + T.mean((1, 2), keepdims=True)[:, None]
    for i, (y, x) in enumerate(at):
        sl = (slice(y, y + P), slice(x, x + P))
        m = done[sl]
        cost = ((CL[i] - T[i]) ** 2).sum(-1).mean((1, 2))
        if m.any():
            cost = cost + (((CL[i] - ol[sl]) ** 2).sum(-1) * m).sum((1, 2)) / m.sum()
        k = int(cost.argmin())
        e = ((CL[i, k] - ol[sl]) ** 2).sum(-1)
        new = ~m
        w = int(m[-1].cumprod().sum())  # left overlap: the bottom row is covered by the left neighbour alone
        if 0 < w < P:
            new |= np.arange(P)[None] >= seam(e[:, :w])[:, None]
        h = int(m[:, -1].cumprod().sum())  # top overlap, read down the right column
        if 0 < h < P:
            new &= ~m | (np.arange(P)[:, None] >= seam(e[:h].T)[None])
        if w == P or h == P:  # a clamped last block wholly inside placed ones: take its uncovered pixels only
            new = ~m
        out[sl][new] = C[i, k][new]
        ol[sl][new] = CL[i, k][new]
        done[sl] = True
    return out, ol


def rebuild(a, banks):
    pal = np.unique(a.reshape(-1, 3), axis=0)
    if QUILT:
        o, ol = quilt(a, *banks[0])
        if FINE:
            h, w = a.shape[0] // 4 * 4, a.shape[1] // 4 * 4
            cell = ((ol - lab(a.reshape(-1, 3)).reshape(a.shape)) ** 2).sum(-1)[:h, :w]
            cell = cell.reshape(h // 4, 4, w // 4, 4).mean((1, 3))
            keep = np.ones(a.shape[:2], bool)
            keep[:h, :w] = ~(cell >= np.quantile(cell, 1 - FINE)).repeat(4, 0).repeat(4, 1)
            o, ol = quilt(a, *banks[1], P=4, stride=3, init=(o, ol, keep))
        a = o
        if SNAP:
            la, lp = ol.reshape(-1, 3), lab(pal)
            a = pal[np.concatenate([((c[:, None] - lp[None]) ** 2).sum(-1).argmin(1)
                                    for c in np.array_split(la, max(1, len(la) // 4096))])].reshape(a.shape)
        return a
    idx, rgb = banks[0]
    for _ in range(ROUNDS):
        w, at = windows(a)
        _, nn = idx.search(lab(w.reshape(-1, 3)).reshape(len(w), -1), 1)
        cand = np.zeros(a.shape[:2] + (4, 3), np.uint8)
        k = np.zeros(a.shape[:2], int)
        for (y, x), j in zip(at, nn[:, 0]):
            # a pixel covered by more than 4 windows (the shifted last row/column) keeps its first 4
            sl = (slice(y, y + P), slice(x, x + P))
            free = k[sl] < 4
            yy, xx = np.nonzero(free)
            cand[y + yy, x + xx, k[sl][free]] = rgb[j].reshape(P, P, 3)[yy, xx]
            k[sl] += free
        L = lab(cand.reshape(-1, 3)).reshape(cand.shape)
        d = np.linalg.norm(L[:, :, :, None] - L[:, :, None], axis=-1)  # (h, w, 4, 4)
        m = np.arange(4)[None, None] < k[..., None]
        d = np.where(m[:, :, None, :], d, 0).sum(-1) + np.where(m, 0, 1e9)
        a = np.take_along_axis(cand, d.argmin(-1)[..., None, None], 2)[:, :, 0]
        if SNAP:
            la, lp = lab(a.reshape(-1, 3)), lab(pal)
            a = pal[np.concatenate([((c[:, None] - lp[None]) ** 2).sum(-1).argmin(1)
                                    for c in np.array_split(la, max(1, len(la) // 4096))])].reshape(a.shape)
    return a


def main():
    src, rest = sys.argv[1], sys.argv[2:]
    arm, out = (rest[0], rest[1]) if len(rest) == 2 else (None, rest[0])
    z = np.load(f"{src}/samples.npz", allow_pickle=True)
    arm = arm or next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
    bench = os.environ.get("BENCH", "scratchpad/scene128")
    # the bench's reals are never in the bank, or the ceiling arm (reals rebuilt) would copy itself
    banks = bank(set(json.loads(open(f"{bench}/real_ids.json").read())))
    fake = [rebuild(im[..., :3], banks) for im in z[arm]]
    os.makedirs(out, exist_ok=True)
    keep = {k: z[k] for k in ("jobs",) if k in z.files}
    np.savez(f"{out}/samples.npz", patch=np.array(fake, dtype=object), **keep)
    from PIL import Image
    for i, im in enumerate(fake[:16]):
        Image.fromarray(im).save(f"{out}/patch_{i:03d}.png")
    print(f"{len(fake)} rebuilt -> {out}", flush=True)


if __name__ == "__main__":
    main()
