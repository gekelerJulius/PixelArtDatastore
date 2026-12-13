"""Gate T5: can a token's colours be named by role rather than by palette index? (2026-10-29, owner's fixed-pattern
tokens; docs/generation/multiref-and-tokens.md § T5)

A token is a colour-free 2x2 pattern: slots labelled in first-occurrence order, so a checkerboard is "A B / B A"
and there are 15 of them (Bell number B4). Each new slot then needs a colour. T0 found those bindings are two thirds
of the symbols, so the format stands or falls on whether a binding is predictable across images. "Palette index 7"
means nothing outside its image. "The colour to my left" or "its nearest neighbour in Oklab" means the same in every
palette. So each colour is coded as its rank among the reference pixel's palette colours by Oklab distance (0 = the
same colour, 1 = the nearest other one). The reference is the pixel to the slot's left, or above at the left edge;
a colour that differs from it but repeats one of the three pixels above is coded as one "copied from above" symbol.

The numbers are pooled zero-order entropies, so they are a comparison of codes and not a model's loss:
per-pixel absolute index (palette sorted by L), per-pixel relative rank, and 2x2 pattern plus relative bindings.

    taskset -c 0-7 env OMP_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python probes/bind_tokens.py
"""
import os
import pickle
from collections import Counter

import numpy as np

N_EVAL = int(os.environ.get("N_EVAL", "500"))
MAX_PAL = 4096


def H(c):
    """Shannon entropy in bits of a Counter, and its total count."""
    n = sum(c.values())
    p = np.array(list(c.values())) / n
    return float(-(p * np.log2(p)).sum()), n


def code(a):
    """(H, W, 3) uint8 -> per-image Counters: absolute index, per-pixel relative rank, 2x2 pattern ids, binding ranks."""
    import torch

    from probes.pixcolor import oklab
    flat = a.reshape(-1, 3).astype(np.int64)
    pal, inv = np.unique(flat[:, 0] << 16 | flat[:, 1] << 8 | flat[:, 2], return_inverse=True)
    rgb = np.stack([pal >> 16, pal >> 8 & 255, pal & 255], 1).astype(np.float32)
    lab = oklab(torch.from_numpy(rgb / 127.5 - 1)).numpy()
    if len(pal) > MAX_PAL:  # an n x n distance table: one 123k-colour fit scene asked for 170 GiB
        raise ValueError(f"{len(pal)} colours")
    byL = np.argsort(np.argsort(lab[:, 0], kind="stable"), kind="stable")
    d = ((lab[:, None] - lab[None]) ** 2).sum(-1)
    R = np.argsort(np.argsort(d, 1, kind="stable"), 1, kind="stable")  # R[r, c]: rank of c among r's neighbours
    g = inv.reshape(a.shape[:2])
    g = g[:g.shape[0] // 2 * 2, :g.shape[1] // 2 * 2]
    h, w = g.shape
    ref = np.empty_like(g)
    ref[:, 1:] = g[:, :-1]
    ref[1:, 0] = g[:-1, 0]
    ref[0, 0] = g[0, 0]
    rel = R[ref, g]
    rel[0, 0] = -1 - byL[g[0, 0]]  # the very first pixel has no reference: absolute, kept apart
    # a far jump that repeats a colour already drawn above is a copy, not a palette choice
    up = np.full((h + 1, w + 2), -1)
    up[1:, 1:-1] = g
    near = (up[:-1, :-2] == g) | (up[:-1, 1:-1] == g) | (up[:-1, 2:] == g)
    rel = np.where((rel != 0) & near, -1000, rel)
    B = g.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    Rb = rel.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    first = np.argmax(B[:, :, None] == B[:, None, :], 2)  # first[j]: earliest slot with j's colour
    new = first == np.arange(4)
    lab4 = np.take_along_axis(np.cumsum(new, 1) - 1, first, 1)
    pat = (lab4 * np.array([64, 16, 4, 1])).sum(1)
    # T6's alphabet: the pattern plus each new slot's role, a far jump as one FAR symbol whose pointer is costed
    # apart, so a token means the same in every palette
    role = np.select([Rb == -1000, (Rb < 0) | (Rb >= 6)], [7, 6], Rb) * new
    key = pat * 4096 + (role * np.array([512, 64, 8, 1])).sum(1)
    # how a renderer could point: rank of a FAR colour among the palette by distance to a 1/4-scale layout (the
    # Oklab mean of its 4x4 cell), the stand-in for an Iris draft
    far = ((role == 6) & new).reshape(h // 2, w // 2, 2, 2).transpose(0, 2, 1, 3).reshape(h, w)
    h4, w4 = h // 4 * 4, w // 4 * 4
    far[h4:], far[:, w4:] = False, False
    cell = lab[g[:h4, :w4]].reshape(h4 // 4, 4, w4 // 4, 4, 3).mean((1, 3)).repeat(4, 0).repeat(4, 1)
    ys, xs = np.nonzero(far)
    dl = ((cell[ys, xs, None] - lab[None]) ** 2).sum(-1)
    lay = (dl < dl[np.arange(len(ys)), g[ys, xs]][:, None]).sum(1)
    return (Counter(byL[g].ravel().tolist()), Counter(rel.ravel().tolist()), Counter(pat.tolist()),
            Counter(Rb[new].tolist()), key.reshape(h // 2, w // 2), Counter(np.minimum(lay, 99).tolist()))


def main():
    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = pickle.load(fh)
    pick = np.random.default_rng(0).choice(len(rs), 1500 + N_EVAL, replace=False)[1500:]  # T0's eval scenes
    ims = [rs[i][1][..., :3] for i in pick]
    del rs
    tot = [Counter() for _ in range(4)]
    px = 0
    for k, a in enumerate(ims):
        if min(a.shape[:2]) < 2:
            continue
        for t, c in zip(tot, code(a)[:4]):
            t.update(c)
        px += a.shape[0] // 2 * 2 * (a.shape[1] // 2 * 2)
        if k % 100 == 0:
            print(f"{k}/{len(ims)}", flush=True)
    (ha, _), (hr, _), (hp, nb), (hb, nbind) = (H(t) for t in tot)
    print(f"{len(ims)} scenes, {px:,} px")
    print(f"absolute index per pixel      {ha:.3f} bits/px")
    print(f"relative rank per pixel       {hr:.3f} bits/px")
    print(f"2x2 pattern + rel. bindings   {(hp * nb + hb * nbind) / px:.3f} bits/px "
          f"(pattern {hp:.2f} bits x {nb / px:.3f}/px, binding {hb:.2f} bits x {nbind / px:.3f}/px)")
    b = tot[3]
    print("binding rank shares: " + "  ".join(f"{r}:{b[r] / nbind:.3f}" for r in range(6))
          + f"  >=6:{sum(v for r, v in b.items() if r >= 6) / nbind:.3f}  copied from above:{b[-1000] / nbind:.3f}")
    print("top patterns: " + "  ".join(f"{p:03d}:{c / nb:.3f}" for p, c in tot[2].most_common(15)))


if __name__ == "__main__":
    main()
