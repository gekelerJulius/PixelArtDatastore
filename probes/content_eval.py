"""Score the content bases probes/content_ridge.py fitted (TODO 81's yardstick).

Every arm keeps only a rank-r span of the stored vector, and the four spans are
compared at the same r, paired over the same items:

* **unweighted / agreement** - the two ridge row spaces (content, named
  positively), each read two ways: W's singular vectors, and `-rrr`, ranked by
  the caption variance they predict, and `-load`, the image directions that
  co-vary with that prediction;
* **subtractive** - the top-r principal directions of what colour+medium leave,
  i.e. the old complement given the same rank budget;
* **random** - an orthonormal control: keeping r directions of anything changes
  retrieval, so "keeping *content* helps" needs this flat line under it.

Four reads, and the first two are the discriminating ones:

1. KnownWorld class cat@1 (154 sprites, 105 still live; 8 classes) - must rise.
2. The § 14ee neighbour material (`probes/content_neighbours.py`'s measure) -
   must rise; the subtractive version already failed it.
3. Recolour retrieval on § 14ed's eval families - content is constant inside a
   recolour family, so a content span should do what dropping colour did.
4. The kind head on human_medium labels - medium is not content, so it should
   fall towards chance.

CPU only; run it beside the pipeline:

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=$PWD \
        .venv/bin/python probes/content_eval.py

`head` scores TODO 105's heads instead (probes/content_head.py). Their MLPs
run on the card:

    ./gpu-job.sh content-eval-head env PYTHONPATH=$PWD .venv/bin/python probes/content_eval.py head
"""
import json
import sys
import time

import numpy as np

from pad import bench, dupes, medium, suspects
from pad import db as dbmod
from probes.colour_axes import families, keep, load, paired
from probes.content_neighbours import POOL, score
from probes.content_ridge import CACHE

RANKS = (16, 64, 128, 256)
ARMS = ("unweighted", "agreement", "unweighted-rrr", "agreement-rrr",
        "unweighted-load", "agreement-load", "subtractive", "random")


def bases():
    out = {a: np.load(f"{CACHE}-basis-{a}.npy").astype(np.float32) for a in ARMS[:-1]}
    rng = np.random.default_rng(0)
    out["random"] = np.linalg.qr(rng.standard_normal((1152, max(RANKS))))[0].T.astype(np.float32)
    return out


def unit(ids, vec):
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def spans():
    """{arm: X -> X'}: keep each basis's top r, one arm per (rank, basis)."""
    B = bases()
    return {f"r={r:3d} {a}": lambda X, b=B[a][:r]: keep(X, b) for r in RANKS for a in ARMS}


def table(name, base, fn, T):
    """One row per arm: the per-item score and its paired delta."""
    print(f"\n  {name}: stored vectors {base.mean():.4f}", flush=True)
    for k, t in T.items():
        s = fn(t)
        dm, lo, hi = paired(base, s)
        print(f"    {k:<20} {s.mean():.4f}  ({dm:+.4f} [{lo:+.4f},{hi:+.4f}])", flush=True)


def main(mode="spans"):
    d = dbmod.connect()
    if mode == "head":  # TODO 105: the heads probes/content_head.py saved
        from probes.content_head import transforms
        B = transforms()
    else:
        B = spans()

    # 1. KnownWorld classes
    ids, _, _, lab, _ = bench.evalset(d, 1000, source="gt:knownworld")
    vec = suspects.vectors(d, ids)
    j = [k for k, i in enumerate(ids) if i in vec]
    K, kl = unit([ids[k] for k in j], vec), lab[j]
    print(f"  KnownWorld: {len(K)} sprites, {len(set(kl))} classes")
    table("KnownWorld cat@1", bench.retrieval_hits(K, kl)[0],
          lambda t: bench.retrieval_hits(t(K), kl)[0], B)

    # 3. recolour retrieval (the families colour_axes did not fit on)
    _, ev = families(d, 20_000)
    Ve, fe = load(d, ev)
    table(f"recolour cat@1 ({len(Ve):,} images)", bench.retrieval_hits(Ve, fe)[0],
          lambda t: bench.retrieval_hits(t(Ve), fe)[0], B)

    # 4. the kind head (medium_axes' collapse of medium.py's linear head)
    m = json.loads((medium.MODELS / "v2.json").read_text())
    T = np.array(m["text"], np.float32)
    coef, scale = np.array(m["coef"], np.float32), np.array(m["scale"], np.float32)
    P = len(m["prompts"])
    W = coef[:, :P] / scale[:P] @ T + coef[:, P:] / scale[P:]
    const = np.array(m["b"], np.float32) - (coef * (np.array(m["mean"], np.float32) / scale)).sum(1)
    hl = {i: k for i, k in d.execute(
        "SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"
        " AND human_medium NOT IN ('unclear', 'pixel art')")}
    vec = suspects.vectors(d, list(hl))
    hid = [i for i in hl if i in vec and hl[i] in m["kinds"]]
    H, y = unit(hid, vec), np.array([m["kinds"].index(hl[i]) for i in hid])
    hit = lambda X: ((X @ W.T + const).argmax(1) == y).astype(float)
    table(f"kind head ({len(H)} labels, chance {1 / len(m['kinds']):.3f})", hit(H),
          lambda t: hit(t(H)), B)

    # 2. neighbour material, last: it loads a 0.9M-vector pool
    ids, _, truth, _, _ = bench.evalset(d, 10_000, source="opus")
    ok = [k for k in range(len(ids)) if bench.subject_words(truth[k])]
    ids, truth = [ids[k] for k in ok], [truth[k] for k in ok]
    vec = suspects.vectors(d, ids)
    ids, truth = map(list, zip(*[(i, t) for i, t in zip(ids, truth) if i in vec]))
    Q = unit(ids, vec)
    t0 = time.time()
    pool_ids, M = dupes.vectors(d, device="cpu", where=POOL)
    M = M.float().numpy()
    print(f"\n  {len(ids)} subjects against a {len(pool_ids):,}-image pool"
          f" ({time.time() - t0:.0f}s)", flush=True)
    a0, q0 = score(d, Q, ids, pool_ids, M, truth)
    table("neighbour material, any", a0,
          lambda t: score(d, t(Q), ids, pool_ids, t(M), truth)[0], B)


if __name__ == "__main__":
    main(*sys.argv[1:])
