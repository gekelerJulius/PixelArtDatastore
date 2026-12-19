# Owner's hypothesis (2026-11-20): a contradicted cut (a cut whose two ends a path of joins connects) marks a hard or
# detailed spot, so it is signal B could use. A draws on the real plan, so the real window's local detail is a fair
# proxy of what A was asked to draw there. Bin 8x8 cells by the real cut density (detail), and per bin read A's cut
# density and the share of its cuts that are contradicted. If the share rises with detail, contradictions locate detail.
#   .venv/bin/python probes/palette/contradiction_detail.py scratchpad/links2c/links_193027.npz
import sys
import numpy as np
from link_errors import regions

OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]


def cell_counts(lk, v, C=8):
    """per CxC cell: valid links, real-style cuts, contradicted cuts (counted at the link's start pixel)"""
    G = len(lk)
    r = regions(lk, None, roots=True)
    nv, nc, nx = (np.zeros((G // C, G // C)) for _ in range(3))
    for ch, (dy, dx) in enumerate(OFF):
        ys, xs = np.nonzero(v[..., ch])
        ok = (ys + dy < G) & (xs + dx >= 0) & (xs + dx < G)
        ys, xs = ys[ok], xs[ok]
        cut = ~lk[ys, xs, ch]
        bad = cut & (r[ys, xs] == r[ys + dy, xs + dx])
        for a, w in ((nv, 1), (nc, cut), (nx, bad)):
            np.add.at(a, (ys // C, xs // C), w)
    return nv, nc, nx


def main():
    for f in sys.argv[1:]:
        d = np.load(f)
        rows = []
        for j in range(len(d["drawn"])):
            v = d["valid"][j]
            rv, rc, _ = cell_counts(d["real"][j], v)
            dv, dc, dx = cell_counts(d["drawn"][j], v)
            m = rv >= 32  # cells mostly inside the window
            rows += list(zip((rc / np.maximum(rv, 1))[m], (dc / np.maximum(dv, 1))[m], dc[m], dx[m]))
        a = np.array(rows)
        q = np.quantile(a[:, 0], [0.25, 0.5, 0.75])
        b = np.digitize(a[:, 0], q)
        print(f"{f}: {len(a)} cells; real cut density quartile edges {q.round(3)}")
        print("quartile  real-cut  drawn-cut  contradicted share of drawn cuts")
        for k in range(4):
            s = a[b == k]
            print(f"  {k + 1}       {s[:, 0].mean():.3f}     {s[:, 1].mean():.3f}      {s[:, 3].sum() / max(s[:, 2].sum(), 1):.3f}")
        # within a drawn-density band, does real detail still predict contradictions? (separates 'more cuts' from 'detail')
        dq = np.digitize(a[:, 1], np.quantile(a[:, 1], [0.33, 0.67]))
        for k in range(3):
            s, bk = a[dq == k], b[dq == k]
            sh = [s[bk == i, 3].sum() / max(s[bk == i, 2].sum(), 1) for i in range(4)]
            print(f"  drawn-density tercile {k + 1}: contradicted share by real-detail quartile " + " ".join(f"{x:.3f}" for x in sh))
        c = np.corrcoef(a[:, 0], a[:, 3] / np.maximum(a[:, 2], 1))[0, 1]
        print(f"  cell corr(real detail, contradicted share) {c:.3f}")


if __name__ == "__main__":
    main()
