"""Tokenizer gate T0: does a palette-free, hierarchical vocabulary of real artists' patches cover real scenes?
(2026-10-29, docs/generation/multiref-and-tokens.md)

M1 died of palette chaos: patches from different scenes bring their own colours. So a token here carries no
colour. It is a patch's *structure*: each pixel replaced by the Oklab-lightness rank of its colour among the
patch's own colours (a 3-colour highlight pattern and the same shape in shadow are one token only if their
light/dark order agrees). Colour comes back through a binding: one pointer per distinct colour into the image's
own palette, so the palette stays global and the image is rebuilt exactly.

Hierarchy is a quadtree, the 2-D form of BPE's merges: an 8x8 block is one token if its pattern is in the
8x8 vocabulary, else each 4x4 quadrant is, else four 2x2 tokens (at most 75 patterns, so always covered).
Vocabularies are fitted on 1,500 scenes and scored on 500 others. Per-pixel palette indices are 1 symbol per pixel.

    taskset -c 8-19 env OMP_NUM_THREADS=12 PYTHONPATH=. .venv/bin/python probes/vocab_tokens.py
"""
import os
import pickle
from collections import Counter

import numpy as np

N_FIT, N_EVAL = int(os.environ.get("N_FIT", "1500")), int(os.environ.get("N_EVAL", "500"))


def ranks(a):
    """(H, W, 3) uint8 -> (H, W) rank of each pixel's colour in the image's palette sorted by Oklab L."""
    import torch

    from probes.pixcolor import oklab
    flat = a.reshape(-1, 3).astype(np.int64)
    pal, inv = np.unique(flat[:, 0] << 16 | flat[:, 1] << 8 | flat[:, 2], return_inverse=True)
    rgb = np.stack([pal >> 16, pal >> 8 & 255, pal & 255], 1).astype(np.float32)
    L = oklab(torch.from_numpy(rgb / 127.5 - 1)).numpy()[:, 0]
    return np.argsort(np.argsort(L, kind="stable"), kind="stable")[inv].reshape(a.shape[:2])


def blocks(g, p):
    """Canonical p x p patterns (lightness rank among the block's own colours) and each block's colour count."""
    h, w = g.shape[0] // p * p, g.shape[1] // p * p
    B = g[:h, :w].reshape(h // p, p, w // p, p).transpose(0, 2, 1, 3).reshape(-1, p * p)
    o = np.argsort(B, 1, kind="stable")
    s = np.take_along_axis(B, o, 1)
    d = np.concatenate([np.zeros((len(B), 1), int), (np.diff(s, axis=1) > 0).cumsum(1)], 1)
    c = np.empty_like(B)
    np.put_along_axis(c, o, d, 1)
    return [r.tobytes() for r in c.astype(np.uint8)], d[:, -1] + 1


def main():
    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = pickle.load(fh)
    pick = np.random.default_rng(0).choice(len(rs), N_FIT + N_EVAL, replace=False)
    G = [ranks(rs[i][1][..., :3]) for i in pick]
    del rs
    G = [g[:g.shape[0] // 8 * 8, :g.shape[1] // 8 * 8] for g in G if min(g.shape) >= 8]
    fit, ev = G[:N_FIT], G[N_FIT:]
    cnt = {p: Counter(k for g in fit for k in blocks(g, p)[0]) for p in (8, 4, 2)}
    print(f"fit: distinct patterns 8x8 {len(cnt[8]):,}  4x4 {len(cnt[4]):,}  2x2 {len(cnt[2])}", flush=True)
    E = [{p: blocks(g, p) for p in (8, 4, 2)} for g in ev]
    px = sum(g.size for g in ev)
    flat8 = sum(int((e[8][1] == 1).sum()) for e in E) / sum(len(e[8][1]) for e in E)
    print(f"eval: {len(ev)} scenes, {px:,} px; flat 8x8 blocks {flat8:.3f}", flush=True)
    for V in (4096, 16384, 65536):
        v8 = {k for k, _ in cnt[8].most_common(V)}
        v4 = {k for k, _ in cnt[4].most_common(V)}
        tok = bind = cov8 = cov4 = busy8 = busy_hit = 0
        for g, e in zip(ev, E):
            nb = g.shape[1] // 8
            k4, c4 = e[4]
            k2, c2 = e[2]
            w4, w2 = g.shape[1] // 4, g.shape[1] // 2
            for j, (k, c) in enumerate(zip(*e[8])):
                busy8 += c > 1
                if k in v8:
                    tok, bind, cov8, busy_hit = tok + 1, bind + c, cov8 + 64, busy_hit + (c > 1)
                    continue
                by, bx = divmod(j, nb)
                for qy in (0, 1):
                    for qx in (0, 1):
                        q = (2 * by + qy) * w4 + 2 * bx + qx
                        if k4[q] in v4:
                            tok, bind, cov4 = tok + 1, bind + c4[q], cov4 + 16
                            continue
                        for ty in (0, 1):
                            for tx in (0, 1):
                                t = (4 * by + 2 * qy + ty) * w2 + 4 * bx + 2 * qx + tx
                                tok, bind = tok + 1, bind + c2[t]
        print(f"V={V:>6} per level: tokens/px {tok / px:.4f}  bindings/px {bind / px:.4f}  "
              f"symbols/px {(tok + bind) / px:.4f}  px at 8x8 {cov8 / px:.3f} 4x4 {cov4 / px:.3f}  "
              f"busy 8x8 blocks covered {busy_hit / max(busy8, 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
