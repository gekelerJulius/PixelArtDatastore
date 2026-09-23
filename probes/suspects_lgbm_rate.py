"""What a LightGBM round costs: the fit, and the corpus pass priced on N rows.

TODO entry 46 asked for this before the pass was booked. Scores the same N
`ok` rows under v23 (the chunked matvec) and under a fresh `fit` (the booster),
so the two rates share one vector fetch pattern and differ only by the head.
Also counts ties at the top: a tree ensemble's scores are a finite set, and
`next_round` fires on s >= the TOP_FIRE-th score, so a tie there fires on more.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 \\
        .venv/bin/python -m probes.suspects_lgbm_rate [--n 100000]
"""
import argparse
import json
import time

import numpy as np

from pad import db as dbmod
from pad import suspects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    args = ap.parse_args()
    db = dbmod.connect()
    t = time.time()
    m, auc = suspects.fit(db)
    print(f"fit: {m['n']:,} cards, cv AUC {auc:.3f}, {time.time() - t:.1f}s,"
          f" model {len(json.dumps(m)) / 1e3:.0f} kB", flush=True)
    t = time.time()
    ids, z, names, raw, near, ok = suspects._features(db, suspects.freeze(db))
    cos = np.array([near.get(int(i), (np.nan, ""))[0] for i in ids])
    print(f"features: {len(ids):,} rows, {ok.sum():,} ok, {time.time() - t:.1f}s", flush=True)
    mask = ok & (np.cumsum(ok) <= args.n)
    v23 = json.loads((suspects.MODELS / "v23.json").read_text())
    for name, model in (("v23 linear", v23), ("lgbm", m)):
        t = time.time()
        s = suspects.score_all(db, model, ids, z, names, cos, mask)
        dt = time.time() - t
        top = np.sort(s[mask])[::-1]
        k = min(len(top), suspects.TOP_FIRE * args.n // max(ok.sum(), 1) or 1)
        print(f"{name}: {mask.sum():,} rows in {dt:.1f}s = {mask.sum() / dt:,.0f} rows/s"
              f" -> {ok.sum() / (mask.sum() / dt) / 60:.1f} min corpus-wide;"
              f" top {k}: {len(np.unique(top[:k]))} distinct, {(top >= top[k - 1]).sum()} at or above",
              flush=True)


if __name__ == "__main__":
    main()
