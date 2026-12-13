# Are A's drawn links a consistent same-colour relation? (docs .../8-any-vs-raster/22-a-drifts-on-its-own-draws.md)
# A link says two pixels share a colour, so links are transitive: in any triangle of a 2x2 block (corners a b / c d,
# links right, down, down-right ad, down-left bc), two joins force the third. Real links never break this. A breaks it
# when it commits links of one triangle on different hypotheses, e.g. in parallel in one step (each link from its own
# marginal) - the factorisation error a carried soft map could reduce by sharing one guess across the draw.
# Reads links_*.npz (drawn, real, valid; probes/palette/links_mdm6.py saves them) and prints per file: the share of
# all-valid triangles with exactly two joins (broken), the 4-neighbour and all-link join shares, drawn against real.
#   .venv/bin/python probes/palette/link_coherence_read.py scratchpad/soft2/links_*.npz
import sys

import numpy as np


def triangles(lk, v):
    """(broken, valid triangle count) over every 2x2 block"""
    R, D, DR, DL = (lk[..., k] for k in range(4))
    vR, vD, vDR, vDL = (v[..., k] for k in range(4))
    ab, cd, ac, bd = R[:, :-1, :-1], R[:, 1:, :-1], D[:, :-1, :-1], D[:, :-1, 1:]
    ad, bc = DR[:, :-1, :-1], DL[:, :-1, 1:]
    vab, vcd, vac, vbd = vR[:, :-1, :-1], vR[:, 1:, :-1], vD[:, :-1, :-1], vD[:, :-1, 1:]
    vad, vbc = vDR[:, :-1, :-1], vDL[:, :-1, 1:]
    br = n = 0
    for (x, y, z), (vx, vy, vz) in (((ab, bd, ad), (vab, vbd, vad)), ((ac, cd, ad), (vac, vcd, vad)),
                                    ((ab, ac, bc), (vab, vac, vbc)), ((bd, cd, bc), (vbd, vcd, vbc))):
        ok = vx & vy & vz
        br += int(((x.astype(int) + y + z == 2) & ok).sum())
        n += int(ok.sum())
    return br, n


def check():
    m = np.random.default_rng(0).integers(0, 3, (4, 9, 9))
    lk = np.zeros((*m.shape, 4), bool)
    lk[:, :, :-1, 0] = m[:, :, :-1] == m[:, :, 1:]
    lk[:, :-1, :, 1] = m[:, :-1] == m[:, 1:]
    lk[:, :-1, :-1, 2] = m[:, :-1, :-1] == m[:, 1:, 1:]
    lk[:, :-1, 1:, 3] = m[:, :-1, 1:] == m[:, 1:, :-1]
    v = np.ones_like(lk)
    assert triangles(lk, v)[0] == 0
    lk[0, 0, 0, 0] = ~lk[0, 0, 0, 0]
    assert triangles(lk, v)[0] > 0


if __name__ == "__main__":
    check()
    print("file | broken triangles drawn (real) | 4-neighbour join share drawn / real | all links drawn / real")
    for f in sys.argv[1:]:
        z = np.load(f)
        d, r, v = z["drawn"], z["real"], z["valid"]
        bd, n = triangles(d, v)
        brl, _ = triangles(r, v)
        print(f"{f.split('/')[-2]}/{f.split('/')[-1][6:-4]:34s} | {bd / n:.4f} ({brl / n:.4f}) | "
              f"{d[..., :2][v[..., :2]].mean():.3f} / {r[..., :2][v[..., :2]].mean():.3f} | {d[v].mean():.3f} / {r[v].mean():.3f}",
              flush=True)
