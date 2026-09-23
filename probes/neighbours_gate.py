"""Entry 4: is `neighbours` worth more than a last resort?

The stage fires only where every source scores below `align.GATE` - 1.7% of
the corpus - and § 2g found 44.9% of images have a k=16 neighbour whose own text
names their subject, against qwen3-vl's 38.9%. That was the material; this is
the extraction, run the way the stage runs it (`neighbors.topk` -> `texts` ->
`keywords`, one text-only qwen3-vl call) on every hand-written subject, in
memory - 2 of the 868 carry a stored `neighbours` row, so nothing stored can
answer it, and nothing here is written.

Read against the captions the corpus already has, paired by image:

* where it fires today (best align cosine below GATE) and where it does not;
* the promoted policy - keywords where the quorum agrees, else `merged` -
  against `merged` alone, which is what a promotion would change;
* calls/min with the card beside it, for the cost per image.

    ./gpu-job.sh neighbours-gate env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.neighbours_gate
"""
import time

import numpy as np

from pad import align, attrs, bench, neighbors, util
from pad import db as dbmod


def paired(a, b, boots=2000):
    rng = np.random.default_rng(0)
    d = [a[k].mean() - b[k].mean() for k in (rng.integers(0, len(a), len(a)) for _ in range(boots))]
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


def main():
    db = dbmod.connect()
    ids, _, truth, _, _ = bench.evalset(db, 10_000, source="opus")
    keep = [k for k in range(len(ids)) if bench.subject_words(truth[k])]
    ids, truth = [ids[k] for k in keep], [truth[k] for k in keep]
    best = dict(db.execute("SELECT image_id, max(cos) FROM align WHERE image_id IN (%s) GROUP BY 1"
                           % ",".join(map(str, ids))))
    caps = {m: dict(db.execute("SELECT image_id, text FROM captions WHERE model = ? AND image_id IN (%s)"
                               % ",".join(map(str, ids)), (m,)))
            for m in ("florence2", "qwen3-vl", "merged")}

    t0 = time.time()
    nb = neighbors.topk(db, ids, device="cpu")
    tx = neighbors.texts(db, nb)
    print(f"{len(ids)} subjects; neighbours and their texts in {time.time() - t0:.0f}s", flush=True)

    ask = attrs._attempt(lambda i: neighbors.keywords(tx.get(i, [])))
    need = [i for i in ids if len(tx.get(i, [])) >= neighbors.QUORUM]
    with bench.card() as smi:
        t0 = time.time()
        got = dict(zip(need, util.tmap(ask, need, attrs.PARALLEL)))
        secs = time.time() - t0
    kw = {i: (got[i][0] or "") if i in got else "" for i in ids}
    errs = sum(1 for v in got.values() if v[1] is not None)
    print(f"  {len(need)} with >= {neighbors.QUORUM} neighbour texts; {len(need) / secs * 60:.1f} calls/min"
          f" | card {smi.get('util', 0):.0f}% {smi.get('watts', 0):.0f}W; {errs} errors", flush=True)

    hit = {m: np.array([bench.subject_hit(caps[m].get(i, ""), t, bench.BUDGET) for i, t in zip(ids, truth)], float)
           for m in caps}
    hit["neighbours"] = np.array([bench.subject_hit(kw[i], t, bench.BUDGET) for i, t in zip(ids, truth)], float)
    fires = np.array([bool(kw[i]) for i in ids])
    low = np.array([best.get(i) is not None and best[i] < align.GATE for i in ids])
    for name, mask in (("all", np.ones(len(ids), bool)), ("below GATE (fires today)", low),
                       ("at or above GATE", ~low)):
        m = mask & fires
        print(f"\n  {name}: n {mask.sum()}, keywords on {m.sum()} ({m.sum() / max(1, mask.sum()):.2f})")
        for src in ("neighbours", "qwen3-vl", "florence2", "merged"):
            print(f"    {src:<10} subj@12 on those {hit[src][m].mean():.3f}")
        if m.sum() > 10:
            print("    neighbours - merged on those {:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(hit["neighbours"][m], hit["merged"][m])))
    promoted = np.where(fires, hit["neighbours"], hit["merged"])
    print("\n  promoted everywhere (keywords where the quorum agrees, else merged) - merged:"
          " {:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(promoted, hit["merged"])))
    corpus = db.execute("SELECT count(*) FROM images").fetchone()[0]
    rate = len(need) / secs
    print(f"  cost: {len(need) / len(ids):.2f} of images reach the call; corpus-wide"
          f" {corpus * len(need) / len(ids) / rate / 3600:.1f}h at this rate")
    attrs.unload()


if __name__ == "__main__":
    main()
