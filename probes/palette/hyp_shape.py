# Part 8's T5 and T6 (idea-survey/08-hypotheses-and-tests.md, 2026-11-28), CPU only, on saved link draws.
# T6 motif coverage: each aligned 4x4 cell's partition under its own internal joins, canonical as every pixel's
# smallest joined index; a vocabulary of the most common motifs counted on NVOC real training windows; the share of
# fully-inside cells (and of the non-uniform ones) inside the top 4k / 32k / 128k, and the share never seen at all.
# T5 run regularity: crack-lattice boundaries (cuts between 4-neighbours, both inside) traced into chains between
# junctions; each chain split into staircase segments (runs alternating one horizontal and one vertical direction);
# per segment the minor-axis runs longer than 1 ("doubles"), the successive differences of the interior major runs
# (their entropy, the share with |d| <= 1) and sign changes of those differences ("slope breaks"), and segments per
# 100 crack edges ("turns"). Reals are the floor twice: the bench reals against NVOC-disjoint training reals.
# The 95% intervals bootstrap over windows.
#   taskset -c 8-19 .venv/bin/python probes/palette/hyp_shape.py   env NVOC (20000)
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path[:0] = ["."]
NVOC = int(os.environ.get("NVOC", 20000))
OUTT = 64
SETS = {  # name -> (links.npz, key); the reals all come from the first
    "hold1 s100": ("scratchpad/bdrawn1/read_hold1/7666_bb8fc5a2ef/links.npz", "drawn"),
    "hold1 s200": ("scratchpad/bdrawn1/read_hold1/7666_82bfc022e0/links.npz", "drawn"),
    "arl1 T1.0": ("scratchpad/arl1/read_t/15707_e7a6e4d57f/links.npz", "drawn"),
    "arl1 T0.9": ("scratchpad/arl1/read_t/15707_fa41498cc3/links.npz", "drawn"),
}


def alinks(m):
    """numpy nets.alinks(m, 4): (b, G, G) tokens -> (b, G, G, 4) bool, and the valid flags"""
    ins, o, v = m != OUTT, np.zeros(m.shape + (4,), bool), np.zeros(m.shape + (4,), bool)
    for ch, (a, b) in enumerate(_pairs()):
        o[(slice(None),) + a + (ch,)] = (m[(slice(None),) + a] == m[(slice(None),) + b]) & ins[(slice(None),) + a] & ins[(slice(None),) + b]
        v[(slice(None),) + a + (ch,)] = ins[(slice(None),) + a] & ins[(slice(None),) + b]
    return o, v


def _pairs():
    """nets.OFF's start / end slices over (G, G)"""
    return [((slice(None), slice(0, -1)), (slice(None), slice(1, None))),
            ((slice(0, -1), slice(None)), (slice(1, None), slice(None))),
            ((slice(0, -1), slice(0, -1)), (slice(1, None), slice(1, None))),
            ((slice(0, -1), slice(1, None)), (slice(1, None), slice(0, -1)))]


def motifs(lk, v):
    """(b, G, G, 4) joins -> (keys (b, 16, 16) uint64, inside (b, 16, 16) bool, parts (b, 16, 16)): each aligned 4x4
    cell's partition under the joins inside it"""
    b, G = lk.shape[:2]
    ins = v.any(-1)  # a pixel is inside when any link at either end of it exists
    for ch, (a, e) in enumerate(_pairs()):
        ins[(slice(None),) + e] |= v[(slice(None),) + a + (ch,)]
    c = G // 4
    lab = np.broadcast_to(np.arange(16, dtype=np.int64), (b, c, c, 16)).copy()
    yy, xx = np.divmod(np.arange(16), 4)
    pairs = []  # (i, j, channel) inside a 4x4 cell, link stored at i
    for i in range(16):
        for ch, (dy, dx) in enumerate([(0, 1), (1, 0), (1, 1), (1, -1)]):
            y2, x2 = yy[i] + dy, xx[i] + dx
            if 0 <= y2 < 4 and 0 <= x2 < 4:
                pairs.append((i, y2 * 4 + x2, ch))
    cell = lk.reshape(b, c, 4, c, 4, 4).transpose(0, 1, 3, 2, 4, 5).reshape(b, c, c, 16, 4)
    J = np.stack([cell[..., i, ch] for i, _, ch in pairs], -1)
    for _ in range(16):
        old = lab.copy()
        for k, (i, j, _) in enumerate(pairs):
            mn = np.minimum(lab[..., i], lab[..., j])
            lab[..., i] = np.where(J[..., k], mn, lab[..., i])
            lab[..., j] = np.where(J[..., k], mn, lab[..., j])
        lab = np.take_along_axis(lab, lab, -1)
        if np.array_equal(lab, old):
            break
    key = (lab.astype(np.uint64) << (4 * np.arange(16, dtype=np.uint64))).sum(-1)
    full = ins.reshape(b, c, 4, c, 4).transpose(0, 1, 3, 2, 4).reshape(b, c, c, 16).all(-1)
    parts = (lab == np.arange(16)).sum(-1)
    return key, full, parts


def chains(lk, v):
    """one window's links -> list of chains, each an array of unit moves as direction ids 0 R, 1 D, 2 L, 3 U"""
    G = lk.shape[0]
    hcut = v[:-1, :, 1] & ~lk[:-1, :, 1]  # crack under pixel (y, x): vertices (y+1, x) - (y+1, x+1)
    vcut = v[:, :-1, 0] & ~lk[:, :-1, 0]  # crack right of (y, x): vertices (y, x+1) - (y+1, x+1)
    H = G + 1
    adj = {}
    def add(a, b, d):
        adj.setdefault(a, []).append((b, d))
        adj.setdefault(b, []).append((a, (d + 2) % 4))
    for y, x in zip(*np.nonzero(hcut)):
        add((y + 1) * H + x, (y + 1) * H + x + 1, 0)
    for y, x in zip(*np.nonzero(vcut)):
        add(y * H + x + 1, (y + 1) * H + x + 1, 1)
    seen, out = set(), []
    def walk(a, b, d):
        mv = [d]
        seen.add((min(a, b), max(a, b)))
        while len(adj[b]) == 2:
            nb = [(c, e) for c, e in adj[b] if (min(b, c), max(b, c)) not in seen]
            if not nb:
                break
            a, (b, d) = b, nb[0]
            seen.add((min(a, b), max(a, b)))
            mv.append(d)
        return np.array(mv)
    for a in adj:
        if len(adj[a]) != 2:
            for b, d in adj[a]:
                if (min(a, b), max(a, b)) not in seen:
                    out.append(walk(a, b, d))
    for a in adj:  # closed loops
        for b, d in adj[a]:
            if (min(a, b), max(a, b)) not in seen:
                out.append(walk(a, b, d))
    return out


def runs_stats(chs):
    """-> dict of counts over one window's chains"""
    s = Counter()
    for mv in chs:
        s["edges"] += len(mv)
        br = np.flatnonzero(np.diff(mv)) + 1
        dirs, lens = mv[np.r_[0, br]], np.diff(np.r_[0, br, len(mv)])
        seg = [[0]]
        for k in range(1, len(dirs)):
            cur = seg[-1]
            hd = {dirs[i] for i in cur if dirs[i] % 2 == 0} | ({dirs[k]} if dirs[k] % 2 == 0 else set())
            vd = {dirs[i] for i in cur if dirs[i] % 2 == 1} | ({dirs[k]} if dirs[k] % 2 == 1 else set())
            if len(hd) > 1 or len(vd) > 1:  # a reversal ends the staircase
                seg.append([k])
            else:
                cur.append(k)
        s["segs"] += len(seg)
        for sg in seg:
            if len(sg) < 4:  # too short to have an interior run of each axis
                continue
            ax = dirs[sg] % 2
            tot = [lens[sg][ax == a].sum() for a in (0, 1)]
            maj = int(tot[1] > tot[0])
            inner = sg[1:-1]
            mi = [lens[i] for i in inner if dirs[i] % 2 != maj]
            ma = [lens[i] for i in inner if dirs[i] % 2 == maj]
            s["minor"] += len(mi)
            s["double"] += sum(r > 1 for r in mi)
            if len(ma) >= 2:
                d = np.diff(ma)
                for x in np.clip(d, -4, 4):
                    s[f"d{x}"] += 1
                s["diffs"] += len(d)
                nz = np.sign(d[d != 0])
                s["breaks"] += int((np.diff(nz) != 0).sum())
                s["breakable"] += max(len(d) - 1, 0)
    return s


def summary(cs):
    """pooled counters -> the T5 numbers"""
    S = sum(cs, Counter())
    p = np.array([S[f"d{x}"] for x in range(-4, 5)], float)
    p = p / max(p.sum(), 1)
    return {"double": S["double"] / max(S["minor"], 1), "d_entropy": float(-(p[p > 0] * np.log2(p[p > 0])).sum()),
            "d_small": float(p[3:6].sum()), "breaks": S["breaks"] / max(S["breakable"], 1),
            "turns_per100": 100 * S["segs"] / max(S["edges"], 1)}


def boot(cs, n=400, seed=0):
    r = np.random.default_rng(seed)
    pt = summary(cs)
    bs = [summary([cs[i] for i in r.integers(0, len(cs), len(cs))]) for _ in range(n)]
    return {k: (round(pt[k], 4), round(float(np.percentile([b[k] for b in bs], 2.5)), 4),
                round(float(np.percentile([b[k] for b in bs], 97.5)), 4)) for k in pt}


def train_reals(n, skip):
    """n real training windows' links, the rows after the first `skip` of a fixed shuffle of the train pool"""
    from pad.gen.edgecol import data as D
    maps = D.Maps("scratchpad/s64b")
    _, pool = D.split("scratchpad/s64b")
    ids = np.random.default_rng(1).permutation(pool)[skip:skip + n]
    out_l, out_v = [], []
    for k in range(0, n, 2000):
        tk, ins, _ = D.canvas([maps[i] for i in ids[k:k + 2000]], np.random.default_rng(k))
        lk, v = alinks(np.where(ins, tk, OUTT))
        out_l.append(lk)
        out_v.append(v)
    return np.concatenate(out_l), np.concatenate(out_v)


def main():
    z0 = np.load(SETS["hold1 s100"][0])
    real, valid = z0["real"], z0["valid"]
    for nm, (p, _) in SETS.items():
        assert np.array_equal(np.load(p)["real"], real), f"{nm} is on another bench"
    vl, vv = train_reals(NVOC, 0)
    keys, full, _ = motifs(vl, vv)
    cnt = Counter(keys[full].tolist())
    rank = {k: i for i, (k, _) in enumerate(cnt.most_common())}
    print(f"vocabulary: {full.sum()} real cells from {NVOC} windows, {len(cnt)} distinct motifs", flush=True)
    fl, fv = train_reals(256, NVOC)
    groups = {"real (bench)": (real, valid), "real (train, disjoint)": (fl, fv)}
    groups.update({nm: (np.load(p)[k], valid) for nm, (p, k) in SETS.items()})
    res = {"nvoc": NVOC, "vocab_cells": int(full.sum()), "vocab_distinct": len(cnt)}
    seen, per = np.fromiter(rank, np.uint64), {}
    for nm, (lk, v) in groups.items():
        k, f, parts = motifs(lk & v, v)
        rk = np.array([rank.get(x, 1 << 40) for x in k[f].tolist()])
        nu = parts[f] > 1
        t6 = {}
        for K in (4096, 32768, 131072):
            t6[f"cov{K // 1024}k"] = float((rk < K).mean())
            t6[f"cov{K // 1024}k_nonuniform"] = float((rk[nu] < K).mean())
        t6["unseen"], t6["unseen_nonuniform"] = float((rk == 1 << 40).mean()), float((rk[nu] == 1 << 40).mean())
        t6["nonuniform_share"] = float(nu.mean())
        t6["parts_mean"] = float(parts[f].mean())
        t6["unseen_by_parts"] = {int(q): round(float((rk[parts[f] == q] == 1 << 40).mean()), 4)
                                 for q in range(2, 7) if (parts[f] == q).sum() > 50}
        uw = f & ~np.isin(k, seen)  # never-seen cells
        per[nm] = (uw.sum((1, 2)), f.sum((1, 2)), (uw & (parts > 1)).sum((1, 2)), (f & (parts > 1)).sum((1, 2)))
        cs = [runs_stats(chains(lk[i] & v[i], v[i])) for i in range(len(lk))]
        res[nm] = {"t6": t6, "t5": boot(cs)}
        print(nm, json.dumps(res[nm]), flush=True)
    r, ref = np.random.default_rng(0), per["real (bench)"]
    bs = [r.integers(0, len(ref[0]), len(ref[0])) for _ in range(1000)]
    for nm in per:  # paired over the bench windows (the train reals are other windows: unpaired, own resample)
        a = per[nm]
        for j, lab in ((0, "unseen"), (2, "unseen_nonuniform")):
            d = lambda ix, jx: a[j][ix].sum() / a[j + 1][ix].sum() - ref[j][jx].sum() / ref[j + 1][jx].sum()
            paired = nm != "real (train, disjoint)"
            ds = [d(ix, ix if paired else r.integers(0, len(ref[0]), len(ref[0]))) for ix in bs]
            res[nm]["t6"][lab + "_minus_real"] = [round(float(d(slice(None), slice(None))), 4),
                                                  round(float(np.percentile(ds, 2.5)), 4), round(float(np.percentile(ds, 97.5)), 4)]
        print(nm, "unseen - real", res[nm]["t6"]["unseen_minus_real"], res[nm]["t6"]["unseen_nonuniform_minus_real"], flush=True)
    os.makedirs("scratchpad/hyp", exist_ok=True)
    json.dump(res, open("scratchpad/hyp/shape.json", "w"), indent=1)


def demo():
    """a 1-px diagonal staircase of slope 1/2 has no doubles and constant major runs; a fat step has a double"""
    m = np.full((1, 64, 64), OUTT)
    m[0, :16, :16] = 0
    yy, xx = np.mgrid[:16, :16]
    m[0, :16, :16][yy * 2 > xx + 2] = 1  # boundary of slope 1/2
    lk, v = alinks(m)
    s = runs_stats(chains(lk[0], v[0]))
    assert s["double"] == 0 and s["minor"] > 0 and s["d0"] == s["diffs"] > 0, s
    k, f, parts = motifs(lk, v)
    assert f[0, :4, :4].all() and not f[0, 4:, 4:].any() and parts[0, 0, 0] == 2, parts[0, :4, :4]


if __name__ == "__main__":
    demo()
    main()
