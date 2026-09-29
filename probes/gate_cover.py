"""Would a coverage pick have found the SD Gundam rip? (owner, 2026-09-29)

The gate retired 89% of a 113k-image rip the owner keeps (probes/gate_bulk.py,
arm `none`) and was confident doing it, so an uncertainty pick never dealt it:
the rip reached /label only because v4 had retired it. The proposal is to deal
from where the corpus is dense and the labels are thin. The kill-gate is this
replay: take the labels as they stood before the readgate deck opened
(2026-09-28 15:00) and ask whether either coverage measure puts the rip at the
top. If it does not, the measure is blind to the one case that motivated it.

  voronoi  every labelled image is a seed; a corpus image belongs to its
           nearest seed by cosine. A seed's cell size is how many live images
           its one label speaks for; `far` is 1 - the cosine to that seed.
  kmeans   MiniBatchKMeans on the sample, clusters ranked by images per label.

The corpus is a 1-in-13 sample of live vectors (~500k), so a cell size is x13.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/gate_cover.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, dupes, suspects  # noqa: E402
from probes.gate_bulk import PAT  # noqa: E402
from probes.gate_five import scores  # noqa: E402

CUT = "2026-09-28 15:00"
MOD = 13
K = 1000
SEED = 0


def share(mask, order, frac):
    top = order[:max(1, int(len(order) * frac))]
    return mask[top].mean()


def main():
    import torch
    from sklearn.cluster import MiniBatchKMeans

    t0 = time.time()
    db = dbmod.connect()
    rip = {i for i, in db.execute(
        "SELECT id FROM images WHERE source = 'spriters' AND path ~ ?", (PAT,))}
    late = {i for i, in db.execute(
        "SELECT image_id FROM answers GROUP BY image_id HAVING min(at) >= ?", (CUT,))}
    sc, _ = scores(db)
    seeds = sorted(set(sc) - late)
    sv = suspects.vectors(db, seeds)
    seeds = [i for i in seeds if i in sv]
    S = torch.from_numpy(np.stack([sv[i] for i in seeds]).astype(np.float32))
    S = torch.nn.functional.normalize(S, dim=1)
    del sv
    print(f"{len(seeds):,} seeds before {CUT} ({sum(i in rip for i in seeds)} in the rip),"
          f" {len(late):,} first answered after  {time.time() - t0:.0f}s", flush=True)

    ids, V = dupes.vectors(db, device="cpu", where=f"image_id % {MOD} = 0")
    V = V.float()
    r = np.array([i in rip for i in ids])
    print(f"{len(ids):,} sampled live, {int(r.sum()):,} rip ({r.mean():.2%})"
          f"  {time.time() - t0:.0f}s", flush=True)

    # topk_sim ranks a matrix against itself; this is sample x seeds, 2 columns
    near = np.empty(len(ids), np.int64)
    top = np.empty((len(ids), 2), np.float32)
    for c in range(0, len(ids), 20000):
        v, j = (V[c:c + 20000] @ S.T).topk(2, dim=1)
        top[c:c + 20000], near[c:c + 20000] = v.numpy(), j[:, 0].numpy()
    far = 1 - top[:, 0]
    cell = np.bincount(near, minlength=len(seeds)) * MOD
    print(f"voronoi done  {time.time() - t0:.0f}s", flush=True)

    print(f"\nbase rate: rip is {r.mean():.2%} of the sample")
    print(f"far (1 - cos to nearest label): rip median {np.median(far[r]):.3f},"
          f" rest {np.median(far[~r]):.3f}")
    o = np.argsort(-far)
    print("rip share of the farthest-from-any-label images: " + "  ".join(
        f"top {f:.1%} {share(r, o, f):.1%}" for f in (0.001, 0.01, 0.05)))
    o = np.argsort(-cell[near])
    print("rip share of images in the biggest voronoi cells: " + "  ".join(
        f"top {f:.1%} {share(r, o, f):.1%}" for f in (0.001, 0.01, 0.05)))
    big = np.argsort(-cell)[:20]
    print("20 biggest cells (images per label, rip share of cell, seed score):")
    for s in big:
        m = near == s
        print(f"  seed {seeds[s]:>9}  {cell[s]:>8,}  rip {r[m].mean():6.1%}  score {sc[seeds[s]]}")
    print(f"rip median cell {np.median(cell[near[r]]):,.0f} images/label,"
          f" rest {np.median(cell[near[~r]]):,.0f}")

    km = MiniBatchKMeans(K, random_state=SEED, batch_size=8192, n_init=3).fit(V.numpy())
    cl = km.labels_
    nl = np.bincount(km.predict(S.numpy()), minlength=K)
    size = np.bincount(cl, minlength=K) * MOD
    ratio = size / (nl + 1)
    rk = np.argsort(-ratio)
    rs = np.array([r[cl == k].mean() if size[k] else 0 for k in range(K)])
    print(f"\nkmeans k={K}  {time.time() - t0:.0f}s")
    print("20 most under-labelled clusters (images, labels, rip share):")
    for k in rk[:20]:
        print(f"  {k:4d}  {size[k]:>8,}  {nl[k]:>5}  rip {rs[k]:6.1%}")
    rc = np.flatnonzero(rs >= 0.5)
    pos = {k: n for n, k in enumerate(rk)}
    print(f"{len(rc)} rip-majority clusters hold {r[np.isin(cl, rc)].sum() / r.sum():.1%} of the"
          f" rip; their under-labelled ranks: {sorted(pos[k] for k in rc)}")
    o = np.argsort(-ratio[cl])
    print("rip share of images in the most under-labelled clusters: " + "  ".join(
        f"top {f:.1%} {share(r, o, f):.1%}" for f in (0.01, 0.05, 0.1)))


if __name__ == "__main__":
    main()
