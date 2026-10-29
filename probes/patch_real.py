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


def lab(a):
    import torch

    from probes.pixcolor import oklab
    return oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy()


def starts(n):
    s = list(range(0, n - P + 1, S))
    return s if s[-1] == n - P else s + [n - P]


def windows(a):
    ys, xs = starts(a.shape[0]), starts(a.shape[1])
    return np.stack([a[y:y + P, x:x + P].reshape(-1) for y in ys for x in xs]), [(y, x) for y in ys for x in xs]


def bank(exclude):
    import faiss

    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = [r for r in pickle.load(fh) if r[0] not in exclude]
    pick = np.random.default_rng(0).choice(len(rs), BANK_N, replace=False)
    rgb = np.concatenate([windows(rs[i][1][..., :3])[0] for i in pick]).astype(np.uint8)  # (n, 192)
    X = lab(rgb.reshape(-1, 3)).reshape(len(rgb), -1)
    idx = faiss.index_factory(X.shape[1], "PCA48,IVF4096,Flat")
    idx.train(X[np.random.default_rng(1).choice(len(X), min(len(X), 300_000), replace=False)])
    idx.add(X)
    faiss.extract_index_ivf(idx).nprobe = 16
    print(f"bank: {len(rgb):,} patches from {BANK_N} scenes", flush=True)
    return idx, rgb


def rebuild(a, idx, rgb):
    pal = np.unique(a.reshape(-1, 3), axis=0)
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
    idx, rgb = bank(set(json.loads(open(f"{bench}/real_ids.json").read())))
    fake = [rebuild(im[..., :3], idx, rgb) for im in z[arm]]
    os.makedirs(out, exist_ok=True)
    keep = {k: z[k] for k in ("jobs",) if k in z.files}
    np.savez(f"{out}/samples.npz", patch=np.array(fake, dtype=object), **keep)
    from PIL import Image
    for i, im in enumerate(fake[:16]):
        Image.fromarray(im).save(f"{out}/patch_{i:03d}.png")
    print(f"{len(fake)} rebuilt -> {out}", flush=True)


if __name__ == "__main__":
    main()
