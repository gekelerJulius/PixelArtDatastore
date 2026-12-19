"""What the one model's training data is (todo/219, part 37): s64b's rows by kind, their sizes, the training windows'
colour counts, flat share and caption coverage, the tokeniser's round trip on the bench reals, and a sheet of random
training windows per kind.

    CUDA_VISIBLE_DEVICES= taskset -c 8-19 env -u PYTHONPATH .venv/bin/python probes/palette/data_look.py [N] [OUT]
"""
import sys

import numpy as np

sys.path[:0] = ["."]


def main():
    import torch
    from PIL import Image
    from pad.gen import tokens as T
    from pad.gen.edgecol import data as D
    from pad.gen.edgecol import nets as N
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    out = sys.argv[2] if len(sys.argv) > 2 else "scratchpad/data_look"
    root = "scratchpad/s64b"
    maps, (held, pool) = D.Maps(root), D.split(root)
    ix, n1 = maps.ix, int(np.load(f"{root}/n_v1.npy"))
    pv = np.load(f"{root}/pals.npy", mmap_mode="r")
    taste = np.load(f"{root}/taste.npy")
    caps = np.load("scratchpad/plan_prior/caps.npz")["rows"]
    h, w = ix[:, 2], ix[:, 3]
    ok = ix[:, 1] > 0
    kind = np.where(np.arange(len(ix)) < n1, 0, np.where(np.maximum(h, w) <= 64, 1, 2))
    names = ["scene (s64 v1)", "whole <= 64 px", "crop row (short 32-127)"]
    print(f"{len(ix)} rows, {ok.sum()} readable, pool {len(pool)}, held {len(held)}")
    for k, nm in enumerate(names):
        s = ok & (kind == k)
        print(f"  {nm}: {s.sum()} rows ({s.sum() / ok.sum():.1%}); median {np.median(h[s]):.0f} x {np.median(w[s]):.0f}, "
              f"long side p10/p50/p90 {np.percentile(np.maximum(h, w)[s], [10, 50, 90]).astype(int)}; "
              f"captioned {np.isin(np.flatnonzero(s), caps).mean():.1%}; taste median {np.nanmedian(taste[s]):.2f}")
    L = np.maximum(h, w)
    print(f"  rows fitting whole: <= 64 px {(L <= 64).mean():.1%}, <= 128 px {(L <= 128).mean():.1%}, "
          f"<= 256 px {(L <= 256).mean():.1%}")
    rng = np.random.default_rng(0)
    r = np.sort(rng.choice(len(ix), 20000, replace=False))
    sig = np.abs(np.load(f"{root}/sig.npy", mmap_mode="r")[r]).sum(1) > 0
    k = (pv[r, :, 0] > 0).sum(1)
    print(f"  SigLIP image vector stored: {sig.mean():.1%} of rows ({sig[L[r] <= 64].mean():.1%} of those <= 64 px); "
          f"tokens a map uses p10/p50/p90 {np.percentile(k, [10, 50, 90]).astype(int)}, at the cap of 64 {(k >= 64).mean():.2%}")
    from pad.gen.colour import oklab
    from pad.gen.data import BGS
    key = oklab(torch.from_numpy(BGS / 127.5 - 1).float()).numpy()
    for nm, lo, hi in (("scene rows", 0, n1), ("other rows", n1, len(ix))):
        hit, cover = 0, []
        for j in rng.integers(lo, hi, 1500):
            a = maps[j]
            t = np.bincount([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]).argmax()
            if np.abs(pv[j, t, 1:].astype(np.float32) - key).max(1).min() < 0.01:  # a composite key colour (transparency)
                hit += 1
                cover.append((a == t).mean())
        print(f"  {nm}: background is a composite key colour (was transparent) in {hit / 1500:.1%}, covering "
              f"{np.mean(cover) if cover else 0:.2f} of their pixels")
    rows = rng.choice(pool, n, replace=False)
    tk, ins, geo = D.canvas([maps[i] for i in rows], rng)
    m = torch.from_numpy(np.where(ins, tk, N.OUTT))
    ncol = N.ncol(m).numpy()
    insh = ins.mean((1, 2))
    lk, v = N.alinks(m, 4), N.valid(m, 4)
    share = ((lk * v).sum((1, 2, 3)) / v.sum((1, 2, 3)).clamp(min=1)).numpy()
    fr = (ins & (tk == np.array([np.bincount(t[i].ravel(), minlength=64).argmax() for t, i in zip(tk, ins)])[:, None, None])).sum((1, 2)) / ins.sum((1, 2)).clip(1)
    kr = kind[rows]
    print(f"\n{n} training windows (canvas as the trainer cuts them):")
    for k, nm in enumerate(names):
        s = kr == k
        print(f"  {nm}: {s.mean():.1%} of windows; inside {insh[s].mean():.2f} of the canvas; colours p10/p50/p90 "
              f"{np.percentile(ncol[s], [10, 50, 90]).astype(int)}; link share {share[s].mean():.3f}; top colour "
              f"{fr[s].mean():.2f} of pixels; windows <= 2 colours {(ncol[s] <= 2).mean():.1%}, "
              f"top colour >= 90% {(fr[s] >= 0.9).mean():.1%}")
    used = np.stack([np.isin(np.arange(64), np.unique(t[i])) for t, i in zip(tk, ins)])
    print(f"  slot use: band (L) histogram of used slots {np.bincount(np.flatnonzero(used.ravel()) % 64 // 4, minlength=16)}")
    print(f"  hue slot 3 (a band's 4th hue) used in {used.reshape(n, 16, 4)[:, :, 3].any(1).mean():.1%} of windows")

    # the tokeniser on the bench reals: how many tokens hold more than one real colour, and how many pixels move
    import torch as _t
    bench = _t.load("scratchpad/edgecol/bench64.pt", map_location="cpu", weights_only=False)
    merged, moved, exact = [], [], []
    for real, btk, own in zip(bench["reals"], bench["btk"].numpy(), bench["own"]):
        r = np.asarray(real)[..., :3]
        t = btk[:r.shape[0], :r.shape[1]]
        key = r.reshape(-1, 3).astype(np.int64) @ np.array([65536, 256, 1])
        pairs = np.unique(np.stack([t.ravel(), key]), axis=1)
        merged.append((np.bincount(pairs[0]) > 1).sum() / len(np.unique(pairs[0])))
        rt = np.asarray(T.fill(t, own))[..., :3]
        moved.append((rt != r).any(-1).mean())
        exact.append(len(np.unique(pairs[0])) == len(np.unique(key)))
    print(f"\nbench round trip ({len(merged)} reals): tokens holding > 1 real colour {np.mean(merged):.1%}; reals with "
          f"no merge {np.mean(exact):.1%}; pixels whose colour moves {np.mean(moved):.1%}")

    import os
    os.makedirs(out, exist_ok=True)
    for k, nm in enumerate(names):
        sel = np.flatnonzero(kr == k)[:64]
        tiles = []
        for j in sel:
            lab = pv[rows[j], :, 1:].astype(np.float32)
            im = np.where(ins[j][..., None], T.to_rgb(lab[tk[j]]), 128).astype(np.uint8)
            tiles.append(np.pad(im, ((1, 1), (1, 1), (0, 0)), constant_values=255))
        tiles += [np.full_like(tiles[0], 255)] * (64 - len(tiles))
        grid = np.concatenate([np.concatenate(tiles[r * 8:(r + 1) * 8], 1) for r in range(8)], 0)
        Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(f"{out}/kind{k}.png")
    print(f"sheets: {out}/kind{{0,1,2}}.png")


if __name__ == "__main__":
    main()
