# Do stage A's drawn links contradict themselves? A cut (a valid link drawn 0) whose two pixels are nonetheless joined through other
# links is a contradiction no colouring can honour. Real links never have one (they come from colours). Reads the links_<step>.npz the
# evals dump (drawn / real / valid, one row per bench window), no card, no torch:  python probes/palette/links_consistency.py scratchpad/links2c/links_*.npz
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]


def stats(lk, v):
    """-> (contradicting cuts / cuts, regions per window, share of linked area in components >= 256 px) for (n, G, G, 4) bool links"""
    n, G = lk.shape[:2]
    idx = np.arange(G * G).reshape(G, G)
    bad = cuts = 0
    regs, big, area = [], 0, 0
    for k in range(n):
        a, b = [], []
        for ch, (dy, dx) in enumerate(OFF[:lk.shape[-1]]):
            ys, xs = np.nonzero(lk[k, ..., ch] & v[k, ..., ch])
            a.append(idx[ys, xs]); b.append(idx[ys + dy, xs + dx])
        a, b = np.concatenate(a), np.concatenate(b)
        _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (G * G, G * G)), directed=False)
        lab = lab.reshape(G, G)
        for ch, (dy, dx) in enumerate(OFF[:lk.shape[-1]]):
            ys, xs = np.nonzero(~lk[k, ..., ch] & v[k, ..., ch])
            cuts += len(ys); bad += int((lab[ys, xs] == lab[ys + dy, xs + dx]).sum())
        ins = v[k].any(-1)
        sz = np.bincount(lab[ins])
        sz = sz[sz > 0]
        regs.append(len(sz)); big += sz[sz >= 256].sum(); area += sz.sum()
    return bad / cuts, float(np.mean(regs)), big / area


if __name__ == "__main__":
    for p in sys.argv[1:]:
        d = np.load(p)
        (b, r_, g), (b0, r0, g0) = stats(d["drawn"], d["valid"]), stats(d["real"], d["valid"])
        print(f"{p.split('/')[-1]:18s} n {len(d['drawn'])}  cuts contradicted: drawn {b:.4f} real {b0:.4f}  regions: drawn {r_:.1f} real {r0:.1f}  "
              f"area in >=256 px: drawn {g:.3f} real {g0:.3f}", flush=True)
