"""Do content-only neighbours name the subject more often than stored ones?

§ 14ed showed palette is the dominant confounder in `emb_image` retrieval -
cat@1 0.53 -> 0.81 on recolour families for one linear projection. The
`neighbours` stage (pad/neighbors.py) reads the *texts* of an image's k=16
nearest, so if those neighbours are currently picked by palette rather than by
subject, the stage is being fed the wrong material and the projection is a free
upgrade. § 2g measured the material at 44.9% (an image has a neighbour whose own
text names its subject); this asks the same question in the projected space.

The model half is deliberately not run. `keywords()` cannot name a subject no
neighbour mentions, so the material is the ceiling, and the ceiling is CPU-only
and needs neither the card nor the pipeline stopped. If it moves, the qwen3-vl
arm is worth its hours; if it does not, nothing downstream can save it.

Two measures per arm, both paired over the same images:

* **any** - at least one of the 16 neighbour texts names the subject. § 2g's
  number, and the ceiling for any extraction.
* **quorum** - at least QUORUM=3 independent ones do, which is what the stage
  actually requires before it answers at all.

The neighbour pool is `mod(image_id, 8) = 0` (~0.9M of 7.4M live vectors): the
whole matrix is 34 GB in fp32 and the E-cores have no fp16 gemm worth the name.
Every arm searches the identical pool, so the comparison is fair; the absolute
rates are below what the stage sees against the full corpus.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=$PWD \
        .venv/bin/python probes/content_neighbours.py
"""
import sys
import time

import numpy as np

from pad import bench, dupes, neighbors, suspects
from pad import db as dbmod
from probes.colour_axes import colour_axes, drop, families, load, paired

RANKS = (4, 16, 64)
POOL = "mod(image_id, 8) = 0"


def near(Q, ids, pool_ids, M, k=neighbors.K, chunk=256):
    """{query_id: [(neighbour_id, cos)...]}, the same shape as neighbors.topk."""
    out = {}
    for s in range(0, len(ids), chunk):
        sim = Q[s:s + chunk] @ M.T
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        for r, i in enumerate(ids[s:s + chunk]):
            cs = sim[r, idx[r]]
            o = np.argsort(-cs)
            # the pool may contain the query itself; a self-match is not a witness
            out[i] = [(int(pool_ids[idx[r][j]]), float(cs[j])) for j in o
                      if cs[j] >= neighbors.FLOOR and int(pool_ids[idx[r][j]]) != i]
    return out


def score(db, Q, ids, pool_ids, M, truth):
    """(any-hit, quorum-hit) per image for one arm's vectors."""
    tx = neighbors.texts(db, near(Q, ids, pool_ids, M))
    n = np.array([sum(bench.subject_hit(t, lab, bench.BUDGET)
                      for t in tx.get(i, ())) for i, lab in zip(ids, truth)])
    return (n >= 1).astype(float), (n >= neighbors.QUORUM).astype(float)


def main(nfam=20_000):
    db = dbmod.connect()
    fit, _ = families(db, nfam)
    Vf, ff = load(db, fit)
    print(f"  colour basis fitted on {len(Vf):,} images / {len(set(ff)):,} families")
    B = colour_axes(Vf, ff)

    ids, _, truth, _, _ = bench.evalset(db, 10_000, source="opus")
    keep = [k for k in range(len(ids)) if bench.subject_words(truth[k])]
    ids, truth = [ids[k] for k in keep], [truth[k] for k in keep]
    vec = suspects.vectors(db, ids)
    ids, truth = zip(*[(i, t) for i, t in zip(ids, truth) if i in vec])
    Q = np.stack([vec[i] for i in ids]).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    t0 = time.time()
    pool_ids, M = dupes.vectors(db, device="cpu", where=POOL)
    M = M.float().numpy()
    print(f"  {len(ids)} subjects against a {len(pool_ids):,}-image pool"
          f" ({POOL}), loaded in {time.time() - t0:.0f}s", flush=True)

    a0, q0 = score(db, Q, ids, pool_ids, M, truth)
    print(f"\n  k={neighbors.K} neighbour texts naming the subject (subj@{bench.BUDGET})")
    print(f"    stored vectors         any {a0.mean():.3f}   quorum>={neighbors.QUORUM} {q0.mean():.3f}")

    def arm(name, Bs):
        a, q = score(db, drop(Q, Bs), ids, pool_ids, drop(M, Bs), truth)
        da = "{:+.3f} [{:+.3f},{:+.3f}]".format(*paired(a0, a))
        dq = "{:+.3f} [{:+.3f},{:+.3f}]".format(*paired(q0, q))
        print(f"    {name:<22} any {a.mean():.3f} ({da})   quorum {q.mean():.3f} ({dq})", flush=True)

    for r in RANKS:
        arm(f"minus {r:2d} colour axes", B[:r])
    # the § 14ed control: 64 axes are 53% of a unit vector's energy, so
    # "removing directions helps" is excluded before "removing colour" is a claim
    rng = np.random.default_rng(0)
    R = np.linalg.qr(rng.standard_normal((Q.shape[1], max(RANKS))))[0].T.astype(np.float32)
    arm(f"minus {max(RANKS):2d} random axes", R)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000)
