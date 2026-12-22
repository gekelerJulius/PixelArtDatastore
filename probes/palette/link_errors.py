# How do stage A's drawn link maps differ from the real ones? Distribution statistics on the eval dumps (links_<step>.npz:
# drawn, real, valid; 256 bench windows, A drawn on the real plan). Drawn and real are different samples of one plan, so a
# per-link agreement is a plan-lock read, not an error rate; the rest are distributions to match (corruption model for a B
# fine-tune on A-like links, and where A's maps are off). CPU: .venv/bin/python probes/palette/link_errors.py <npz>...
import sys
import numpy as np
from scipy.ndimage import label

KINDS = ("right", "down", "diag", "anti")
BINS = (1, 2, 5, 17, 65, 256, 10 ** 9)  # region sizes 1, 2-4, 5-16, 17-64, 65-255, 256+


def regions(lk, ins, roots=False):
    """(64, 64, 4) links, (64, 64) inside -> component sizes per inside pixel (union-find over the joined links)"""
    G = len(lk)
    par = np.arange(G * G)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    idx = np.arange(G * G).reshape(G, G)
    for ch, (dy, dx) in enumerate([(0, 1), (1, 0), (1, 1), (1, -1)]):
        ys, xs = np.nonzero(lk[..., ch])
        for a, b in zip(idx[ys, xs], idx[ys + dy, xs + dx]):
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb
    if roots:
        return np.array([find(i) for i in range(G * G)]).reshape(G, G)
    root = np.array([find(i) for i in range(G * G)])[ins.ravel()]
    _, inv, cnt = np.unique(root, return_inverse=True, return_counts=True)
    return cnt[inv]


def violations(lk, v):
    """share of 2x2 blocks (all four links of each triangle valid) where some triangle has exactly two joins: equality is
    transitive, so no colouring obeys such a map"""
    ab, cd = lk[:-1, :-1, 0], lk[1:, :-1, 0]
    ac, bd = lk[:-1, :-1, 1], lk[:-1, 1:, 1]
    ad, bc = lk[:-1, :-1, 2], lk[:-1, 1:, 3]
    ok = v[:-1, :-1, 0] & v[1:, :-1, 0] & v[:-1, :-1, 1] & v[:-1, 1:, 1] & v[:-1, :-1, 2] & v[:-1, 1:, 3]
    bad = np.zeros_like(ok)
    for t in ((ab, bd, ad), (ac, cd, ad), (ab, ac, bc), (bd, cd, bc)):
        bad |= sum(x.astype(int) for x in t) == 2
    return bad[ok].mean() if ok.any() else 0.0


def contradictions(lk, v):
    """share of valid cut links whose two ends are joined by another path: the cuts draw_c overrides (0 on real maps, where
    a join is colour equality). A model-quality read: it should fall as A improves, and the corrections with it."""
    r = regions(lk, None, roots=True)
    G, n, bad = len(r), 0, 0
    for ch, (dy, dx) in enumerate([(0, 1), (1, 0), (1, 1), (1, -1)]):
        cut = v[..., ch] & ~lk[..., ch]
        ys, xs = np.nonzero(cut)
        ok = (ys + dy < G) & (xs + dx >= 0) & (xs + dx < G)
        ys, xs = ys[ok], xs[ok]
        n += len(ys); bad += int((r[ys, xs] == r[ys + dy, xs + dx]).sum())
    return bad / max(n, 1)


def runs(lk, v):
    """mean length of straight boundary runs: consecutive cut right-links down a column, cut down-links along a row"""
    out = []
    for ch, ax in ((0, 0), (1, 1)):
        cut = (~lk[..., ch]) & v[..., ch]
        lab, n = label(cut, structure=np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]) if ax == 0 else np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))
        if n:
            out.append(np.bincount(lab.ravel())[1:])
    return np.concatenate(out).mean() if out else 0.0


def summary(lk, real, v):
    ins = v[..., :2].any(-1)
    s = {f"share_{k}": lk[..., c][v[..., c]].mean() for c, k in enumerate(KINDS)}
    s["agree_real"] = (lk == real)[v].mean()
    s["cut_given_real_join"] = (~lk & real)[v].sum() / real[v].sum()
    s["join_given_real_cut"] = (lk & ~real)[v].sum() / (~real)[v].sum()
    sz = np.concatenate([regions(lk[j], ins[j]) for j in range(len(lk))])
    for lo, hi in zip(BINS, BINS[1:]):
        s[f"area_{lo}-{hi - 1 if hi < 10 ** 9 else ''}"] = ((sz >= lo) & (sz < hi)).mean()
    s["regions_per_win"] = float(np.mean([(1.0 / regions(lk[j], ins[j])).sum() for j in range(len(lk))]))  # sum of 1/size
    s["violations_2x2"] = np.mean([violations(lk[j], v[j]) for j in range(len(lk))])
    s["contradict"] = np.mean([contradictions(lk[j], v[j]) for j in range(len(lk))])
    s["run_len"] =np.mean([runs(lk[j], v[j]) for j in range(len(lk))])
    return s


def main():
    rows = {}
    for f in sys.argv[1:]:
        z = np.load(f)
        if "real" not in rows:
            rows["real"] = summary(z["real"], z["real"], z["valid"])
        rows[f.rsplit("/", 1)[-1][6:-4]] = summary(z["drawn"], z["real"], z["valid"])
    keys = list(rows["real"])
    print(f"{'':26s}" + "".join(f"{k[:10]:>11s}" for k in rows))
    for k in keys:
        print(f"{k:26s}" + "".join(f"{r[k]:11.4f}" for r in rows.values()), flush=True)


if __name__ == "__main__":
    main()
