"""Is there a cheap detail number that tracks bench.py's SigLIP critic? (2026-10-28)

Across every scored scene128 arm, it asks which candidates move with the arm's SigLIP AUC:
  * the named pixel stats bench.py already stores (score.json, fake median minus real median);
  * three readouts of the SigLIP vector, no images needed:
    - the owner's 1-5 taste score, ridge on 122k `pref` answers (14jx: on sprites the critic WAS this axis);
    - corpus `image_stats.edge_density`, ridge on 30k gated rows, as a vector-side detail estimate;
    - the text direction "detailed pixel art" minus "simple pixel art".
Each is quoted as the fakes' mean minus the bench reals' mean, so 0 means "as detailed as the reals".

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=. .venv/bin/python probes/detail_proxy.py
"""
import glob
import json
import os

import numpy as np

BENCH = "scratchpad/scene128"
CACHE = f"{BENCH}/detail_heads.npz"


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def heads():
    """-> {name: (w, b)} linear readouts on unit SigLIP vectors, fitted once and cached."""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: (z[k][:-1], z[k][-1]) for k in z.files}
    from sklearn.model_selection import KFold, cross_val_score

    from pad import db, embed, pg, pref, suspects
    conn = db.connect()
    out = {}
    fits = {
        "pref": "SELECT image_id, value::float FROM image_facts WHERE attr='pref' AND source='human'"
                " AND value IN ('1','2','3','4','5')",
        "edge_density": f"SELECT s.image_id, s.edge_density FROM image_stats s JOIN images i ON i.id = s.image_id"
                        f" WHERE i.state = 'live' AND {pg.gate_sql()} AND s.edge_density IS NOT NULL"
                        f" ORDER BY md5(s.image_id::text) LIMIT 30000",
    }
    for name, q in fits.items():
        lab = dict(conn.execute(q).fetchall())
        vec = suspects.vectors(conn, sorted(lab))
        ids = [i for i in sorted(lab) if i in vec]
        X, y = unit(np.stack([vec[i] for i in ids]).astype(np.float32)), np.array([lab[i] for i in ids])
        # pref.model's scaled ridge: plain RidgeCV picked alpha 0.01 on 121k rows and cross-validated at r2 -42
        m = pref.model().fit(X, y)
        r2 = cross_val_score(pref.model(), X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2").mean()
        sc, rg = m[0], m[1]
        w = rg.coef_ / sc.scale_
        print(f"head {name}: {len(ids):,} rows, alpha {rg.alpha_:.3g}, cv r2 {r2:.3f}", flush=True)
        out[name] = np.r_[w, rg.intercept_ - (sc.mean_ * w).sum()]
    t = embed.query_text(["detailed pixel art", "simple pixel art"])
    out["text_detail"] = np.r_[t[0] - t[1], 0.0]
    np.savez(CACHE, **out)
    return {k: (v[:-1], v[-1]) for k, v in out.items()}


def main():
    from scipy.stats import spearmanr

    from probes import bench
    H = heads()
    R = unit(bench.cache()["sv"].astype(np.float32))
    rows = []
    for f in sorted(glob.glob("scratchpad/iris_palsample/*/score.json")):
        s = json.load(open(f))
        d = os.path.dirname(f)
        if s.get("bench") != BENCH or not os.path.exists(f"{d}/vecs.npz") or s["arm"] not in np.load(f"{d}/vecs.npz"):
            continue
        F = unit(np.load(f"{d}/vecs.npz")[s["arm"]].astype(np.float32))
        r = {"arm": os.path.basename(d), "siglip": s["siglip"][0], "pixel": s.get("pixel_ens", s["pixel"])[0]}
        r.update({k: float((F @ w).mean() - (R @ w).mean()) for k, (w, _) in H.items()})
        r.update({k: v["fake"] - v["real"] for k, v in s["stats"].items()})
        rows.append(r)
    keys = [k for k in rows[0] if k not in ("arm", "siglip", "pixel")]
    sig = np.array([r["siglip"] for r in rows])
    print(f"{len(rows)} scene128 arms; Spearman of each gap (fake - real) with the arm's SigLIP AUC:")
    for k in sorted(keys, key=lambda k: -abs(spearmanr([r[k] for r in rows], sig)[0])):
        v = np.array([r[k] for r in rows])
        print(f"  {k:14s} rho {spearmanr(v, sig)[0]:+.2f}   gap median {np.median(v):+.4f}  "
              f"[{v.min():+.4f}, {v.max():+.4f}]")
    print("\nper arm:", " ".join(keys[:3]))
    for r in sorted(rows, key=lambda r: r["siglip"]):
        print(f"  {r['arm']:28s} siglip {r['siglip']:.3f}  " + "  ".join(f"{r[k]:+.4f}" for k in keys[:3]))


if __name__ == "__main__":
    main()
