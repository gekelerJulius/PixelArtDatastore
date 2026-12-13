"""How discrete pixel art is, and whether an artist's order of work is a usable forward process (2026-10-27).

paradigm.md asks whether a generator should decide palette indices instead of regressing colours, and in what
order. Two CPU reads on real scenes answer the cheap half:

    entropy  - colours per image and the 4x4 tile vocabulary in palette-blind form (colours renamed by first
               appearance), i.e. how many structural decisions a scene holds
    chain    - nested Ward colour merges (k = 8, 4, 2) against 2x majority-colour pooling: does each forward step
               still look like a draft an artist would make? Writes a contact sheet.

    DATA=all .venv/bin/python -m probes.artist_chain entropy|chain [SHEET.png]
"""
import collections
import os
import pickle
import sys

import numpy as np

# Ward's merge cost scales with pixel count, so at k = 2 a small high-contrast subject merges into a big field
# (count weighting erased a sea monster into its water). count ** POW < 1 was tried as a saliency weight and is worse:
# POW 0 loses the same monster at k = 8, POW 0.5 at k = 4, while POW 1 keeps it through k = 4 (paradigm.md gate 3).
POW = float(os.environ.get("POW", "1"))


def canon(p):
    """A tile's colour ids -> the same tile with colours renamed by order of first appearance (palette-blind)."""
    m = {}
    return tuple(m.setdefault(v, len(m)) for v in p)


def ward_levels(lab, cnt, ks):
    """Unique colours (n, 3) in Oklab with pixel counts -> {k: (label per colour, centres)} for the nested Ward
    merges down to each k. Naive O(n^2) per merge: callers skip images over a few hundred colours."""
    n = len(lab)
    c, w = lab.astype(np.float64).copy(), cnt.astype(np.float64).copy()
    alive, lbl, out, m = np.ones(n, bool), np.arange(n), {}, n
    cost = ((c[:, None] - c[None]) ** 2).sum(-1) * w[:, None] * w[None] / (w[:, None] + w[None])
    np.fill_diagonal(cost, np.inf)
    for k in sorted(ks, reverse=True):
        while m > k:
            i, j = np.unravel_index(np.argmin(cost), cost.shape)
            c[i] = (w[i] * c[i] + w[j] * c[j]) / (w[i] + w[j])
            w[i] += w[j]
            alive[j], m = False, m - 1
            lbl[lbl == j] = i
            cost[j, :] = cost[:, j] = np.inf
            ci = ((c - c[i]) ** 2).sum(-1) * w * w[i] / (w + w[i])
            ci[~alive] = ci[i] = np.inf
            cost[i, :] = cost[:, i] = ci
        out[k] = (lbl.copy(), c.copy())
    return out


def pool(idx, lab):
    """Colour ids (h, w) -> majority id per 2x2 block, a tie going to the id nearest the block's Oklab mean.
    -> (pooled, share of blocks tied, share of blocks not one colour)."""
    h, w = idx.shape[0] // 2 * 2, idx.shape[1] // 2 * 2
    b = idx[:h, :w].reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
    out, ties, nonu = np.empty(b.shape[:2], idx.dtype), 0, 0
    for y in range(b.shape[0]):
        for x in range(b.shape[1]):
            v, c = np.unique(b[y, x], return_counts=True)
            nonu += len(v) > 1
            top = v[c == c.max()]
            if len(top) > 1:
                ties += 1
                mu = lab[b[y, x]].mean(0)
                top = top[[np.argmin(((lab[top] - mu) ** 2).sum(-1))]]
            out[y, x] = top[0]
    return out, ties / out.size, nonu / out.size


def scenes(n, seed):
    from probes import student as s
    with open(s.SCENES, "rb") as fh:
        rs = pickle.load(fh)
    return [rs[i][1][..., :3] for i in np.random.default_rng(seed).choice(len(rs), n, replace=False)]


def entropy():
    ncol, cnt, tot = [], collections.Counter(), 0
    for a in scenes(3000, 0):
        h, w = a.shape[:2]
        _, inv = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
        idx = inv.reshape(h, w)
        ncol.append(idx.max() + 1)
        for y in range(0, h - 3, 4):
            for x in range(0, w - 3, 4):
                cnt[canon(idx[y:y + 4, x:x + 4].ravel())] += 1
                tot += 1
    f = np.array(sorted(cnt.values(), reverse=True))
    c, p = np.cumsum(f) / tot, f / tot
    print(f"colours p10/p50/p90 {np.percentile(ncol, [10, 50, 90])}; {tot} tiles, {len(cnt)} distinct shapes, "
          f"flat {cnt[(0,) * 16] / tot:.3f}, entropy {-(p * np.log2(p)).sum():.2f} bits/tile")
    for k in (16, 256, 4096, 65536):
        print(f"top {k} shapes cover {c[min(k, len(c)) - 1]:.3f}")


def chain(sheet_path):
    import torch
    from PIL import Image

    from probes.pixcolor import oklab
    ties, nonu, ncol, sheet = [[], [], []], [[], [], []], [], []
    for a in scenes(400, 1):
        h, w = a.shape[:2]
        u, inv = np.unique(a.reshape(-1, 3), axis=0, return_inverse=True)
        inv = inv.reshape(h, w)
        ncol.append(len(u))
        if len(u) > 300:  # soft-gradient images: counted, not merged
            continue
        lab = oklab(torch.from_numpy(u.astype(np.float32) / 127.5 - 1)).numpy()
        cur = inv
        for lv in range(3):
            if min(cur.shape) < 4:
                break
            cur, t, nu = pool(cur, lab)
            ties[lv].append(t), nonu[lv].append(nu)
        if len(sheet) < 6 and max(h, w) >= 160:
            cnt = np.bincount(inv.ravel(), minlength=len(u)).astype(float)
            q = pool(pool(inv, lab)[0], lab)[0]
            row = [np.repeat(np.repeat(u[q], 4, 0), 4, 1)[:h, :w]]
            for k, (lbl, _) in sorted(ward_levels(lab, cnt ** POW, [2, 4, 8]).items()):
                rgb = np.zeros((len(u), 3))
                for g in np.unique(lbl):  # a merged colour shows as its members' count-weighted mean
                    mm = lbl == g
                    rgb[mm] = (u[mm] * cnt[mm, None]).sum(0) / cnt[mm].sum()
                row.append(rgb[inv].astype(np.uint8))
            row.append(a)
            row = [np.pad(r, ((0, h - r.shape[0]), (0, w - r.shape[1]), (0, 0))) for r in row]
            sheet.append(np.concatenate([np.pad(r, ((2, 2), (2, 2), (0, 0)), constant_values=255) for r in row], 1))
    print(f"colours p50 {np.median(ncol)}, share > 300 {np.mean(np.array(ncol) > 300):.3f}")
    for lv in range(3):
        print(f"pool level {lv + 1}: blocks not one colour {np.mean(nonu[lv]):.3f}, 2-2 ties {np.mean(ties[lv]):.3f}")
    H, W = max(r.shape[0] for r in sheet), max(r.shape[1] for r in sheet)
    big = np.concatenate([np.pad(r, ((0, H - r.shape[0]), (0, W - r.shape[1]), (0, 0)), constant_values=255)
                          for r in sheet], 0)
    Image.fromarray(big).resize((big.shape[1] * 2, big.shape[0] * 2), Image.NEAREST).save(sheet_path)


if __name__ == "__main__":
    {"entropy": entropy, "chain": chain}[sys.argv[1]](*sys.argv[2:])
