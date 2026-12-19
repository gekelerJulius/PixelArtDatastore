"""Do `pad/palette_use.py`'s columns earn a place in the medium and reject models?
(owner, 2026-10-11, after § 14hz: the colour count is no gate, so give the
models what it was hiding.) A kill-gate on the labelled rows before any column,
migration or corpus re-measure: both models refit out of fold by family with
and without the columns, every difference a paired bootstrap interval.

Rows of every state on purpose - both models are gates and their labels sit on
both sides. Only rows whose file is still on disk, in every arm: `pad purge`
unlinks rejected rows' bytes, so a missing column would be a label.

    ./gpu-job.sh palette-feats .venv/bin/python probes/palette_features.py feats
    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/palette_features.py
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, palette_use as palette, reject, suspects, util  # noqa: E402

CACHE = "probes/palette_features.npz"
SEED, BOOT = 0, 2000


def _job(a):
    from PIL import Image
    try:
        with Image.open(a[1]) as im:
            return a[0], palette.of(im)
    except Exception:
        return a[0], None


def feats(db):
    """The palette columns of every labelled row either model trains on."""
    from probes.gate_five import scores
    sc, mr = scores(db)
    ids = sorted(set(medium.labels(db, pref=False)) | set(sc) | set(mr))
    rows = db.execute("SELECT id, coalesce(clean_path, path) FROM images WHERE id = ANY(?)", (ids,)).fetchall()
    db.rollback()
    out, t = {}, time.time()
    for k, (i, f) in enumerate(util.imap(_job, [tuple(r) for r in rows], chunksize=32)):
        if f is not None:
            out[i] = f
        if k % 5000 == 0:
            print(f"  {k:,}/{len(rows):,} read, {len(out):,} with a file, {k / (time.time() - t + 1e-9):.0f} rows/s", flush=True)
    np.savez(CACHE, ids=np.array(sorted(out)), F=np.array([out[i] for i in sorted(out)], np.float32))
    print(f"{len(out):,} of {len(rows):,} rows have a file")


def _delta(fn, a, b, n, rng):
    """fn(b) - fn(a) over row resamples, as (point, lo, hi): both arms are read
    on the same rows, so the draw is paired."""
    d = []
    for _ in range(BOOT):
        ix = rng.integers(0, n, n)
        try:
            d.append(fn(b, ix) - fn(a, ix))
        except ValueError:        # a draw with one class
            pass
    full = np.arange(n)
    return fn(b, full) - fn(a, full), *np.quantile(d, [0.025, 0.975])


def _oof(X, y, folds, mk, **kw):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = mk().fit(X[tr], y[tr], **kw).predict_proba(X[te])[:, 1]
    return p


def _stored(db, ids):
    """What `clean` and `measure` already wrote, without the source and the
    site's metadata: a medium head that reads the source fails its own
    held-out-source test by construction. Without `sheet` too: NULL until
    `split` runs, on 0.6% of the pixel art here and 25.8% of the rest, because
    a person's "not pixel art" retired the row first (§ 14fa)."""
    names, F, _, _ = reject.features(db, ids)
    keep = [k for k, n in enumerate(names) if n != "sheet" and n in ("has_alpha", "was_lossy", "aspect", "bpp")
            + reject.SCALARS + reject.STATS]
    return F[:, keep]


def med(db, P, rng):
    import lightgbm as lgb
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    lab = medium.labels(db, pref=False)
    vec = suspects.vectors(db, list(lab))
    ids = [i for i in sorted(lab) if i in vec and i in P]
    # Complete cases only. The first run left a missing scalar to LightGBM and
    # read +0.0089 AUC off it: the `measure` columns were missing on 0.4% of
    # the pixel art and 7.8% of the rest, so the NaN was the label (§ 14fa
    # found the same leak a fortnight earlier). `live` is § 14fa's second
    # control: no retirement in either class.
    keep = ~np.isnan(_stored(db, ids)).any(1)
    if "live" in sys.argv:
        st = dict(db.execute("SELECT id, state FROM images WHERE id = ANY(?)", (ids,)))
        keep &= np.array([st[i] == "live" for i in ids])
    ids = [i for i, k in zip(ids, keep) if k]
    print(f"\n== medium: {len(ids):,} of {len(lab):,} answered rows have a vector, a file and every"
          f" stored scalar{', and are live' if 'live' in sys.argv else ''}", flush=True)
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    del vec
    name = medium.models()[-1]
    X = medium._x(medium.load(name), V)           # the frozen round's prompts: no tower
    y = np.array([lab[i][0] for i in ids])
    true = np.array([lab[i][1] == medium.TRUE for i in ids])
    S, Pm = _stored(db, ids), np.array([P[i] for i in ids])
    fam = dict(db.execute("SELECT id, shape_sha FROM images WHERE shape_sha <> '' AND id = ANY(?)", (ids,)))
    g = np.array([fam.get(i) or str(i) for i in ids])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    # n_jobs spelled out: LightGBM's default under taskset was 241s a fit (§ 14ep)
    mk = lambda: lgb.LGBMClassifier(**suspects.LGBM, n_jobs=8)  # noqa: E731
    print(f"   {int(y.sum()):,} pixel art ({int(true.sum()):,} true), {int((y == 0).sum()):,} not; head {name}'s prompts")
    print("   one column alone, AUC for not pixel art (either sign): " + ", ".join(
        f"{c} {max(a, 1 - a):.3f}" for c, a in sorted(
            [(c, roc_auc_score(y[np.isfinite(col)], col[np.isfinite(col)]))
             for c, col in list(zip(palette.COLS, Pm.T)) + [("n_colors", S[:, 7]), ("true_colors", S[:, 8])]],
            key=lambda t: -max(t[1], 1 - t[1]))))
    arms = {"vector (deployed)": X, "+ stored scalars": np.hstack([X, S]),
            "+ palette": np.hstack([X, Pm]), "+ stored + palette": np.hstack([X, S, Pm])}
    p = {}
    for k, A in arms.items():
        p[k] = _oof(A, y, folds, mk)
        print(f"   {k} fit", flush=True)
    # the scalars beside the vector head's own answer: 14 columns in 1,266 are
    # drawn into 29% of the trees at the head's colsample, and a stack is how
    # the reject gate already reads them
    mk2 = lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,  # noqa: E731
                                     min_child_samples=30, subsample=0.8, subsample_freq=1,
                                     random_state=SEED, verbose=-1, n_jobs=8)
    base = p["vector (deployed)"][:, None]
    p["stack: p + stored"] = _oof(np.hstack([base, S]), y, folds, mk2)
    p["stack: p + palette"] = _oof(np.hstack([base, Pm]), y, folds, mk2)
    p["stack: p + stored + palette"] = _oof(np.hstack([base, S, Pm]), y, folds, mk2)

    def auc(q, ix):
        return roc_auc_score(y[ix], q[ix])

    def ll(q, ix):
        return log_loss(y[ix], np.clip(q[ix], 1e-6, 1 - 1e-6), labels=[0, 1])

    def caught(q, ix):
        """Not-pixel-art under the cut that loses medium.LOSS of true pixel art."""
        t = np.quantile(q[ix][true[ix]], medium.LOSS)
        return (q[ix][y[ix] == 0] < t).mean()

    full, ref = np.arange(len(y)), "vector (deployed)"
    print(f"{'arm':30s} {'AUC':>7s} {'logloss':>8s} {'caught':>7s}   against the deployed features, paired")
    for k, q in p.items():
        line = f"{k:30s} {auc(q, full):7.4f} {ll(q, full):8.4f} {caught(q, full):7.3f}"
        if k != ref:
            for nm, fn in (("AUC", auc), ("logloss", ll), ("caught", caught)):
                d, lo, hi = _delta(fn, p[ref], q, len(y), rng)
                line += f"   {nm} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        print(line, flush=True)
    for a, b in (("+ stored scalars", "+ stored + palette"), ("stack: p + stored", "stack: p + stored + palette")):
        print(f"   palette over stored, {b}: " + "  ".join(
            "{} {:+.4f} [{:+.4f}, {:+.4f}]".format(nm, *_delta(fn, p[a], p[b], len(y), rng))
            for nm, fn in (("AUC", auc), ("logloss", ll), ("caught", caught))), flush=True)
    return dict(zip(ids, p["stack: p + stored + palette"]))


def rej(db, P, rng):
    """`gate_five.py`'s binary arm (the recipe v4-v6 froze), its stack rebuilt
    here because that probe's `main` is one function and its numbers are cited."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from probes.gate_five import scores
    sc, mr = scores(db)
    ids = sorted(sc) + mr
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    del vec
    s = np.array([sc.get(i, 1) for i in ids])
    is_mr = np.array([i not in sc for i in ids])
    have = np.array([i in P for i in ids])
    y = (s >= 1) & (s <= 2)
    print(f"\n== reject: {len(ids):,} rows, {int(have.sum()):,} with a file; with a file per score: " + ", ".join(
        f"{k}: {int((have & (s == k) & ~is_mr).sum()):,}/{int(((s == k) & ~is_mr).sum()):,}" for k in range(1, 6))
        + f", manual_review {int((have & is_mr).sum()):,}/{int(is_mr.sum()):,}", flush=True)
    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)", (ids,)))
    g = np.array([fam.get(i) or -i for i in ids])
    m = medium.load(medium.models()[-1])
    p_pix, kinds, notpix = medium.predict(m, V)
    h = np.load(".head77.npz")
    head77 = V @ h["coef"][0].astype(np.float32) + float(h["b"][0])
    _, F, _, _ = reject.features(db, ids)
    db.rollback()
    Xp = medium._x({"text": np.asarray(m["text"], np.float32)}, V)
    folds = list(GroupKFold(n_splits=5).split(V, y, g))
    oof_vec, oof_pref = np.zeros(len(ids)), np.zeros(len(ids))
    for n, (tr, te) in enumerate(folds):
        a = tr[~is_mr[tr] & (s[tr] >= 0)]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))
        oof_vec[te] = clf.fit(V[a], y[a]).decision_function(V[te])
        t = tr[~is_mr[tr] & (s[tr] >= 1)]
        cnt = {c: (s[t] == c).sum() for c in range(1, 6)}
        rdg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))
        rdg.fit(Xp[t], s[t], ridgecv__sample_weight=np.array([1 / cnt[c] for c in s[t]]))
        oof_pref[te] = rdg.predict(Xp[te])
        print(f"   fold {n}: level-1 heads done", flush=True)
    base = np.column_stack([F, p_pix, notpix, kinds, head77, oof_vec, oof_pref])
    Pm = np.array([P.get(i, [np.nan] * len(palette.COLS)) for i in ids], np.float32)
    kw = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
              colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
              random_state=SEED, verbose=-1, n_jobs=8)
    mk = lambda: lgb.LGBMClassifier(**kw)  # noqa: E731
    hf = [(tr[have[tr]], te) for tr, te in folds]
    arms = {"deployed recipe, every row": _oof(base, y, folds, mk, categorical_feature=[0, 1]),
            "deployed recipe": _oof(base, y, hf, mk, categorical_feature=[0, 1]),
            "+ palette": _oof(np.hstack([base, Pm]), y, hf, mk, categorical_feature=[0, 1])}
    ev = np.flatnonzero(~is_mr & (s >= 1) & have)
    se, good = s[ev], s[ev] >= 4
    ends = (se <= 2) | good

    def auc(q, ix):
        k = ix[ends[ix]]
        return roc_auc_score(se[k] <= 2, q[k])

    def ret(q, ix, k=(1, 2), loss=0.01):
        """Share of scores `k` over the cut that loses `loss` of the 4-5s."""
        sg = np.sort(q[ix][good[ix]])[::-1]
        t = sg[min(int(len(sg) * loss), len(sg) - 1)]
        return (q[ix][np.isin(se[ix], k)] > t).mean()

    full, ref = np.arange(len(ev)), "deployed recipe"
    print(f"   scored rows with a file: " + ", ".join(f"{k}: {int((se == k).sum()):,}" for k in range(1, 6)))
    print(f"{'arm, cut at 1% of 4-5 lost':28s} {'AUC':>7s} " + " ".join(f"{'ret ' + str(k):>7s}" for k in range(1, 6)))
    for k, q in arms.items():
        q = q[ev]
        print(f"{k:28s} {auc(q, full):7.4f} " + " ".join(f"{ret(q, full, (c,)):7.1%}" for c in range(1, 6)), flush=True)
    a, b = arms[ref][ev], arms["+ palette"][ev]
    for nm, fn in (("AUC 1-2 against 4-5", auc), ("1-2 retired at 1% of 4-5 lost", ret),
                   ("1-2 retired at 2% of 4-5 lost", lambda q, ix: ret(q, ix, loss=0.02)),
                   ("3 retired at 1% of 4-5 lost", lambda q, ix: ret(q, ix, (3,)))):
        print("   + palette, {}: {:+.4f} [{:+.4f}, {:+.4f}]".format(nm, *_delta(fn, a, b, len(ev), rng)), flush=True)
    cols = [f"f{k}" for k in range(base.shape[1])] + palette.COLS
    gbm = mk().fit(np.hstack([base, Pm])[have], y[have], categorical_feature=[0, 1])
    gain = gbm.booster_.feature_importance("gain")
    rank = np.argsort(-gain)
    print("   gain rank of the palette columns among {}: ".format(len(cols)) + ", ".join(
        f"{cols[j]} #{r + 1} ({gain[j] / gain.sum():.1%})" for r, j in enumerate(rank) if cols[j] in palette.COLS))


def main():
    db = dbmod.connect()
    z = np.load(CACHE)
    P = dict(zip(z["ids"].tolist(), z["F"]))
    rng = np.random.default_rng(SEED)       # the probe's own seed: its numbers are cited
    if "rej" not in sys.argv:
        med(db, P, rng)
        db.rollback()
    if not {"med", "live"} & set(sys.argv):
        rej(db, P, rng)


if __name__ == "__main__":
    feats(dbmod.connect()) if "feats" in sys.argv else main()
