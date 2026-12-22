"""Entry 109 part 8: where to cut an anonymous "same hand" cluster.

The rows with no author (freepixel, pxart, searx, a deleted reddit account)
come from sites no head was fit on, so the cut is read on a site no head was
fit on either: pixeljoint's named rows, <= PER an artist, one per group. Two
images are linked at cosine >= cut and a cluster is a connected component -
the split key § 14fy took, because a chain of near images must not straddle
train and eval. Per space and cut: the share of co-clustered pairs that are
one artist (precision, chaining included), the share of one-artist pairs that
are co-clustered (recall), and the largest component.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
        .venv/bin/python -m probes.author_cluster
"""
import json
from pathlib import Path

import numpy as np

from pad import db as dbmod
from pad.util import ci
from probes import author_space
from probes.visreg_eval import _unit

CUTS = (0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98)
OUT = Path(__file__).with_suffix(".json")


def pairs(n):
    return n * (n - 1) // 2


def main():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    c = dbmod.connect()
    ids, lab, _ = author_space.draw(c, "pixeljoint")
    x, ok = author_space.vecs(c, ids)
    lab = np.unique(lab[ok], return_inverse=True)[1]
    print(f"{len(x):,} images of {lab.max() + 1:,} pixeljoint artists", flush=True)
    heads = np.load(author_space.HEAD / "head.npz")
    same = sum(pairs(int(n)) for n in np.bincount(lab))
    res = {}
    for name, v in {"siglip2": x, **{k: _unit(x @ heads[k]) for k in heads.files}}.items():
        s = v @ v.T
        np.fill_diagonal(s, -1)
        for cut in CUTS:
            i, j = np.nonzero(s >= cut)
            comp = connected_components(csr_matrix((np.ones(len(i), bool), (i, j)), s.shape))[1]
            size = np.bincount(comp)
            both = sum(pairs(int(n)) for n in np.unique(
                np.stack([comp, lab]), axis=1, return_counts=True)[1])
            tot = sum(pairs(int(n)) for n in size)
            lo, hi = ci(both, tot) if tot else (0, 0)
            res[f"{name} {cut}"] = [both, tot, same, int(size.max()), int((size > 1).sum())]
            print(f"{name:>9} cut {cut:.2f}: precision {both / max(tot, 1):.3f} [{lo:.3f}, {hi:.3f}]"
                  f" ({both:,}/{tot:,} pairs), recall {both / same:.4f}, {(size > 1).sum():,}"
                  f" clusters, largest {size.max():,}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
