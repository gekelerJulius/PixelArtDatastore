"""Can anything already in the store predict a human attribute label?

The ladder entry 30 names: majority -> SigLIP2 probe -> wd-tagger-tag probe.
Cross-validated on the answer key, so the number is out-of-fold. `unclear` is
dropped rather than made a class: it is the answerer declining, not a property
of the image, and it is 30/101 of `viewpoint`.
"""
import os
import sys
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pad import db as dbmod, facets

MIN_TAG = 3      # a tag on fewer images than this is a memorised id, not a feature
MIN_CLASS = 5    # a class the CV cannot put in every fold is not being measured
FEATS = None     # filled from dith2 below - scratch module, imported lazily


def key(db):
    out = {}
    for r in db.execute("SELECT image_id, attr, value FROM attributes"
                        " WHERE attr NOT LIKE '%@%' AND value != ?",
                        (facets.UNCLEAR,)):
        out.setdefault(r["attr"], {})[r["image_id"]] = r["value"]
    return out


def vectors(db, ids, model="siglip2"):
    """Stored vectors where the corpus has them, computed where it does not.

    `pixel` (entry 1's merged fine-tune) has no table yet and does not need one
    to be scored: 110 images is two minutes on the E-cores, so the challenger is
    compared without a migration, a pass, or a moment of the card.
    """
    from pad import embed
    tbl = embed.table_of(model)
    q = ",".join(map(str, ids))
    have = db.execute("SELECT name FROM sqlite_master WHERE name=?", (tbl,)).fetchone()
    if have:
        v = {r[0]: np.frombuffer(r[1], np.float32)
             for r in db.execute(f"SELECT image_id, embedding FROM {tbl}"
                                 f" WHERE image_id IN ({q})")}
        if v:
            return v
    cache = f"scratchpad/vec-{model}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        v = dict(zip(z["ids"].tolist(), z["v"]))
        if set(ids) <= set(v):
            return v
    rows = db.execute(f"SELECT id, clean_path FROM images WHERE id IN ({q})"
                      " AND clean_path IS NOT NULL").fetchall()
    out = embed.images([r[1] for r in rows], model_name=model)
    v = dict(zip([r[0] for r in rows], np.asarray(out, np.float32)))
    np.savez(cache, ids=np.array(list(v)), v=np.vstack(list(v.values())))
    return v


def tags(db, ids):
    q = ",".join(map(str, ids))
    v = {}
    for r in db.execute(f"SELECT image_id, kind || ':' || tag FROM image_tags"
                        f" WHERE image_id IN ({q})"):
        v.setdefault(r[0], set()).add(r[1])
    return v


def score(X, y, name, maj_class, groups):
    """Accuracy with its CI, AUC where the attribute is binary, and McNemar
    against the majority classifier - the paired test, because the two
    classifiers are scored on the same rows and the unpaired CIs overlap by
    construction."""
    if len(set(y)) < 2:
        return
    cv = StratifiedGroupKFold(min(5, min(np.bincount(np.unique(y, return_inverse=True)[1]))),
                              shuffle=True, random_state=0)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(m, X, y, cv=cv, groups=groups)
    n = len(y)
    hit, base = p == y, y == maj_class
    ci = binomtest(int(hit.sum()), n).proportion_ci()
    line = (f"  {name:22s} n={n:4d} d={X.shape[1]:5d}  acc {hit.mean():.3f}"
            f"  [{ci.low:.3f}, {ci.high:.3f}]")
    b, c = int((hit & ~base).sum()), int((~hit & base).sum())
    if b + c:
        line += f"  McNemar {b}/{c} p={binomtest(b, b + c).pvalue:.3f}"
    if len(set(y)) == 2:
        pr = cross_val_predict(m, X, y, cv=cv, groups=groups, method="predict_proba")
        pos = sorted(set(y))[1]
        line += f"  AUC {roc_auc_score(y == pos, pr[:, list(m.fit(X, y)[-1].classes_).index(pos)]):.3f}"
    print(line)


if __name__ == "__main__":
    sys.path.insert(0, "scratchpad")
    import dith2
    FEATS = [dith2.checker_ms, dith2.quarter, dith2.specks, dith2.peak]
    db = dbmod.connect()
    K = key(db)
    allids = sorted({i for d in K.values() for i in d})
    models = sys.argv[1:] or ["siglip2"]
    SV, TG = vectors(db, allids, models[0]), tags(db, allids)
    FAM = {r[0]: r[1] for r in db.execute(
        "SELECT id, variant_id FROM images WHERE variant_id IS NOT NULL"
        " AND id IN (%s)" % ",".join(map(str, allids)))}
    vocab = None
    for attr, d in K.items():
        lab = {i: v for i, v in d.items() if i in SV}
        counts = {v: sum(x == v for x in lab.values()) for v in set(lab.values())}
        lab = {i: v for i, v in lab.items() if counts[v] >= MIN_CLASS}
        if len(set(lab.values())) < 2:
            print(f"{attr}: only one class with >= {MIN_CLASS} examples {counts}")
            continue
        ids = sorted(lab)
        y = np.array([lab[i] for i in ids])
        maj = max(np.bincount(np.unique(y, return_inverse=True)[1])) / len(y)
        print(f"\n{attr}  {counts}  majority {maj:.3f}"
              f"  (dropped {len(d) - len(lab)} of {len(d)})")
        # what a probe would have to reach to be distinguishable from majority
        hi = binomtest(int(round(maj * len(y))), len(y)).proportion_ci().high
        print(f"  {'to clear the baseline CI':22s}         needs acc > {hi:.3f}")
        grp = [FAM.get(i, -i) for i in ids]
        X = np.vstack([SV[i] for i in ids])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        top = max(counts, key=counts.get)
        score(X, y, models[0], top, grp)
        for m in models[1:]:
            V = vectors(db, allids, m)
            j = [i for i in ids if i in V]
            if len(j) < len(ids) * 0.9:
                print(f"  {m}: only {len(j)} of {len(ids)} vectors"); continue
            Z = np.vstack([V[i] for i in j])
            Z /= np.linalg.norm(Z, axis=1, keepdims=True)
            yj = np.array([lab[i] for i in j])
            score(Z, yj, m, top, [FAM.get(i, -i) for i in j])
        vocab = sorted({t for i in ids for t in TG.get(i, ())
                        if sum(t in TG.get(j, ()) for j in ids) >= MIN_TAG})
        if vocab:
            T = np.array([[t in TG.get(i, ()) for t in vocab] for i in ids], np.float32)
            score(T, y, "tags", top, grp)
            score(np.hstack([X, T]), y, "siglip2 + tags", top, grp)
        if attr == "dither":
            import dith2
            paths = {r[0]: r[1] for r in db.execute(
                "SELECT id, clean_path FROM images WHERE id IN (%s)"
                % ",".join(map(str, ids)))}
            D = np.array([[f(dith2.arr(paths[i])) for f in FEATS] for i in ids],
                         np.float32)
            score(D, y, "dither features", top, grp)
            for k, f in enumerate(FEATS):
                print(f"    {f.__name__:20s} AUC "
                      f"{roc_auc_score(y == 'dithered', D[:, k]):.3f}")


def curve(db, attr="outline"):
    """Is the key big enough, or is the probe still climbing? Same CV at
    growing n, averaged over draws, so the answer is a slope and not one point."""
    K, = (key(db)[attr],)
    SV = vectors(db, sorted(K))
    FAM = {r[0]: r[1] for r in db.execute(
        "SELECT id, variant_id FROM images WHERE variant_id IS NOT NULL")}
    ids = sorted(i for i in K if i in SV)
    y = np.array([K[i] for i in ids])
    X = np.vstack([SV[i] for i in ids])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    g = np.array([FAM.get(i, -i) for i in ids])
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    rng = np.random.default_rng(0)
    for n in [n for n in (30, 45, 60, 75) if n < len(ids)] + [len(ids)]:
        acc = []
        for _ in range(20 if n < len(ids) else 1):
            s = rng.choice(len(ids), n, replace=False) if n < len(ids) else np.arange(n)
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
            p = cross_val_predict(m, X[s], y[s], cv=cv, groups=g[s])
            acc.append((p == y[s]).mean())
        print(f"  n={n:4d}  acc {np.mean(acc):.3f} +- {np.std(acc):.3f}")
