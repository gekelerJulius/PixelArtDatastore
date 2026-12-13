"""Constrained MALIS weights (Turaga 2009; Funke 2018, 1709.02974) for A's links: a link's weight is the number of
pixel pairs whose region membership it decides, so a leak between two large regions outweighs a link inside one.

A pair's deciding link is the maximin edge: the weakest link on the strongest path between them, which Kruskal's merge
order finds. Joins are scored with the true cuts held at 0, so every merge joins two parts of one true region; cuts
with the true joins held at 1, so the components start as the true regions and every merge joins different ones. In
both passes all |A| x |B| pairs of a merge are wrongly decided if the link is wrong, so sizes alone count them."""
import numba
import numpy as np


@numba.njit(cache=True)
def _find(par, u):
    while par[u] != u:
        par[u] = par[par[u]]
        u = par[u]
    return u


@numba.njit(parallel=True, cache=True)
def weights(aff, lk, ok, off):
    """aff, lk (b, G, G, nl) float32: the predicted and the true links; ok (b, G, G, nl) bool: the links that exist;
    off (nl, 2) int64: each kind's (dy, dx). -> (b, G, G, nl) float32 pair counts"""
    b, G, _, nl = aff.shape
    w = np.zeros(aff.shape, np.float32)
    for i in numba.prange(b):
        par, size = np.empty(G * G, np.int64), np.empty(G * G, np.float64)
        for cut in range(2):
            for u in range(G * G):
                par[u], size[u] = u, 1.0
            ey, ex, ec = np.empty(G * G * nl, np.int64), np.empty(G * G * nl, np.int64), np.empty(G * G * nl, np.int64)
            ea, n = np.empty(G * G * nl, np.float32), 0
            for y in range(G):
                for x in range(G):
                    for c in range(nl):
                        if not ok[i, y, x, c]:
                            continue
                        if (lk[i, y, x, c] < 0.5) == (cut == 1):
                            ey[n], ex[n], ec[n], ea[n], n = y, x, c, -aff[i, y, x, c], n + 1
                        elif cut == 1:  # the cut pass starts from the true regions
                            ru = _find(par, y * G + x)
                            rv = _find(par, (y + off[c, 0]) * G + x + off[c, 1])
                            if ru != rv:
                                if size[ru] < size[rv]:
                                    ru, rv = rv, ru
                                par[rv], size[ru] = ru, size[ru] + size[rv]
            for k in np.argsort(ea[:n]):
                y, x, c = ey[k], ex[k], ec[k]
                ru, rv = _find(par, y * G + x), _find(par, (y + off[c, 0]) * G + x + off[c, 1])
                if ru != rv:
                    w[i, y, x, c] = size[ru] * size[rv]
                    if size[ru] < size[rv]:
                        ru, rv = rv, ru
                    par[rv], size[ru] = ru, size[ru] + size[rv]
    return w


def demo():
    """two 2x4 regions side by side in a 2x8 window, right links only; the leak's weight is 8 x 8"""
    G, off = 8, np.array([[0, 1]], np.int64)
    lk = np.zeros((1, G, G, 1), np.float32)
    lk[0, :2, :3, 0] = lk[0, :2, 4:7, 0] = 1  # rows 0-1: pixels 0-3 joined, 4-7 joined, the cut at x 3
    ok = np.zeros_like(lk, bool)
    ok[0, :2, :7, 0] = True
    aff = lk.copy()
    aff[0, 0, 3, 0] = 0.9  # A leaks row 0's cut
    w = weights(aff, lk, ok, off)
    assert w[0, 0, 3, 0] == 16, w[0, 0, 3, 0]  # row 0's 4 + 4 pixels (rows are not joined: no down links)
    assert w[0, 1, 3, 0] == 16 and w[0, 0, :3, 0].sum() == 6  # each of a region's 4 x 3 / 2 pairs decided once
    print("ok")


if __name__ == "__main__":
    demo()
