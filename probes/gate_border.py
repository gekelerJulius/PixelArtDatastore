"""Are the images on the border of two big Voronoi cells where the gate is weak?
(owner, 2026-09-29)

Every labelled image is a seed and a corpus image belongs to its nearest seed.
A point on the border between two big cells is far from *both* seeds, so the
measure is `far2` = 1 - cos to the second-nearest seed: it is large exactly
where two cells meet a long way from either label, and small inside a cell
however big it is (`far1` alone also rewards the middle of one lonely cell).

1. Does it matter? v5's out-of-fold `binary` (probes/gate_five_v5.npz, 5-fold
   GroupKFold on family) is scored against far1/far2 measured to the *other*
   families' seeds, the same seeds the fold was fit without. If the error does
   not rise with far2, a border deck asks where the gate already knows.
   The 280 answers since v5's freeze are 212 rescore 3s - too few and too
   one-sided to be the test, so the OOF rows are.
2. The deck: on a 1-in-13 corpus sample, greedy picks by far2 among images
   whose neighbourhood is dense (else the border point is an outlier and its
   label speaks for nobody); each pick joins the seeds before the next, so the
   deck does not spend 60 cards on one empty border.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/gate_border.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, dupes, suspects  # noqa: E402
from probes.gate_five import scores  # noqa: E402

NPZ = "probes/gate_five_v5.npz"
MOD = 13
PICK = 60
KNN = 10
OUT = "probes/gate_border.npz"


def top2(Q, S, gq=None, gs=None, k=8, block=20000):
    """cos to the nearest two seeds; with groups, seeds of the query's own
    group are skipped (the fold held them out with it)."""
    c = np.empty((len(Q), 2), np.float32)
    j1 = np.empty(len(Q), np.int64)
    for a in range(0, len(Q), block):
        v, j = (Q[a:a + block] @ S.T).topk(k if gq is not None else 2, dim=1)
        v, j = v.numpy(), j.numpy()
        if gq is not None:
            ok = gs[j] != gq[a:a + block, None]
            o = np.argsort(~ok, axis=1, kind="stable")[:, :2]
            v, j = np.take_along_axis(v, o, 1), np.take_along_axis(j, o, 1)
        c[a:a + block], j1[a:a + block] = v[:, :2], j[:, 0]
    return c, j1


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")


def main():
    import torch
    t0 = time.time()
    db = dbmod.connect()
    z = np.load(NPZ)
    ids, s, mr, p = z["ids"], z["s"], z["mr"], z["binary"]
    m = ~mr
    ids, s, p = ids[m], s[m], p[m]
    vec = suspects.vectors(db, ids.tolist())
    keep = np.array([i in vec for i in ids])
    ids, s, p = ids[keep], s[keep], p[keep]
    S = torch.nn.functional.normalize(torch.from_numpy(
        np.stack([vec[i] for i in ids]).astype(np.float32)), dim=1)
    del vec
    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                          (ids.tolist(),)))
    g = np.array([fam.get(i) or -i for i in ids])
    c, _ = top2(S, S, g, g, k=16)
    f1, f2 = 1 - c[:, 0], 1 - c[:, 1]
    print(f"{len(ids):,} v5 rows  {time.time() - t0:.0f}s", flush=True)

    # 3 is the owner's "either way" and sits out, as in gate_five.since
    y = (s >= 1) & (s <= 2)
    ev = s != 3
    err = np.abs(p - y)
    print("\n== part 1: v5 out-of-fold error by distance to the other families' labels")
    for name, f in (("far1", f1), ("far2", f2)):
        q = np.quantile(f[ev], [0, .5, .8, .9, .95, .99, 1])
        print(f"{name}: bin edges {np.round(q, 3).tolist()}")
        for lo, hi in zip(q[:-1], q[1:]):
            b = ev & (f >= lo) & (f <= hi)
            gd = b & (s >= 4)
            print(f"  {lo:.3f}-{hi:.3f}  n {b.sum():6,}  bad {y[b].mean():5.1%}  4-5 {gd.sum():5,}"
                  f"  |p-y| {err[b].mean():.3f}  AUC all {auc(y[b], p[b]):.4f}"
                  f"  AUC 1-2 vs 4-5 {auc(y[b & (y | gd)], p[b & (y | gd)]):.4f}"
                  f"  4-5 retired@0.5 {(p[gd] >= .5).mean() if gd.any() else float('nan'):5.1%}")
    # far is not independent of which deck dealt the row; the same inside one source
    src = dict(db.execute("SELECT id, split_part(source, ':', 1) FROM images WHERE id = ANY(?)",
                          (ids.tolist(),)))
    src = np.array([src.get(i, "") for i in ids])
    hi = f2 >= np.quantile(f2[ev], .9)
    for sname in ("pixilart", "spriters", "reddit"):
        for tag, b in (("top10% far2", ev & hi), ("rest", ev & ~hi)):
            b = b & (src == sname)
            print(f"  {sname:9s} {tag:12s} n {b.sum():6,}  bad {y[b].mean():5.1%}"
                  f"  |p-y| {err[b].mean():.3f}  AUC {auc(y[b], p[b]):.4f}")

    # part 2 seeds: every label as it stands now, not only v5's
    sc, _ = scores(db)
    extra = sorted(set(sc) - set(ids.tolist()))
    ev2 = suspects.vectors(db, extra)
    extra = [i for i in extra if i in ev2]
    if extra:
        S = torch.cat([S, torch.nn.functional.normalize(torch.from_numpy(
            np.stack([ev2[i] for i in extra]).astype(np.float32)), dim=1)])
    del ev2
    print(f"\n== part 2: {len(S):,} seeds now", flush=True)
    cid, V = dupes.vectors(db, device="cpu", where=f"image_id % {MOD} = 0")
    cid = np.asarray(cid)
    V = torch.nn.functional.normalize(V.float(), dim=1)
    lab = np.isin(cid, list(sc))
    c, near = top2(V, S)
    cell = np.bincount(near, minlength=len(S)) * MOD
    print(f"{len(cid):,} sampled live  {time.time() - t0:.0f}s", flush=True)

    # density: cos to the KNN-th neighbour among the sample, for the candidates
    # only - the whole 518k x 518k is an hour of CPU for a filter
    f2c = 1 - c[:, 1]
    f2c[lab] = -1
    cand = np.argsort(-f2c)[:20000]
    kth = np.empty(len(cand), np.float32)
    for a in range(0, len(cand), 2000):
        kth[a:a + 2000] = (V[cand[a:a + 2000]] @ V.T).topk(KNN + 1, dim=1).values[:, -1].numpy()
    dense = kth >= np.median(kth)
    print(f"candidates far2 {f2c[cand[-1]]:.3f}-{f2c[cand[0]]:.3f}, {KNN}-NN cos median"
          f" {np.median(kth):.3f} (kept above it), corpus far2 median {np.median(f2c[~lab]):.3f}")

    pool = cand[dense]
    c1, c2 = c[pool, 0].copy(), c[pool, 1].copy()
    picks = []
    for _ in range(PICK):
        k = int(np.argmax(1 - c2))
        picks.append(pool[k])
        x = (V[pool] @ V[pool[k]]).numpy()
        c2 = np.where(x > c1, c1, np.maximum(c2, x))
        c1 = np.maximum(c1, x)
        c2[k] = c1[k] = 2
    picks = np.array(picks)
    print(f"{PICK} picks: far2 {[round(float(x), 3) for x in np.sort(1 - c[picks, 1])[::-1]]}")
    print(f"  cells either side (images/label), median {np.median(cell[near[picks]]):,.0f}"
          f" against {np.median(cell[near]):,.0f} for the sample")
    np.savez(OUT, ids=cid[picks], far2=1 - c[picks, 1], far1=1 - c[picks, 0])
    print(f"wrote {OUT}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
