"""One reject gate over everything we know about an image, against the narrow
heads it would replace.

Target: would a person throw this image away. Only a person's answer is a
label - the `medium:%` and `reject_suspect%` retirements are the narrow models'
own verdicts, and a combined model fit on them with those models' scores as
features learns the retirement rule back (§ 14u's circularity, one level up):

  bad   a reject-deck reject, any `:notpix` answer, `is_pixel_art` false,
        pref 1 or notpix, `human_medium` not pixel art
  keep  a reject-deck keep, pref 2-5, `is_pixel_art` true, `human_medium`
        pixel art
  `manual_review%` retirements are a person's too, but chosen while browsing,
  so they are an optional extra positive (MR rows) and never scored on.

Features: the stored SigLIP2 vector through three heads - medium's P(pixel
art), kinds and notpix; head77's logit (fit on retirements, the person's
answers held out); and an out-of-fold logistic head on these labels - plus
an out-of-fold pref ridge, the file scalars, `image_stats`, and pixilart's
likes/views/age/description.

Scored out of fold, grouped by variant family. Two caveats the report prints
beside the numbers: medium v4 was fit on some of these answers, so its score
(and the combined model's use of it) is in-sample on them - `after v4` is the
subset answered after v4 froze, where it is not; and the stacked heads come
from the same folds, the usual small optimism of a one-level stack.

The yardstick is the owner's, not AUC: with the good images - pref 4 and 5 -
losing at most 0.5 / 1 / 2%, how much of the bad does each gate catch.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, medium, suspects  # noqa: E402

MR = 20_000
SEED = 0
V4 = "2026-09-21 13:27"
FROZEN = ".gate_combined.pkl"
SCALARS = ("width", "height", "native_w", "native_h", "pixel_scale", "n_colors",
           "true_colors", "alpha_ratio", "bytes", "n_frames", "sheet")
STATS = ("brightness", "contrast", "luma_range", "sat_mean", "sat_std", "cast_rg",
         "cast_yb", "colorfulness", "hue_conc", "edge_density", "entropy",
         "dom_share", "noise", "dither", "aa")


def labels(db):
    """{id: [bad answers, answers]}, pref {id: 1-5 or 0 notpix}, answer time."""
    ans, at = {}, {}

    def add(i, bad, t):
        a = ans.setdefault(i, [0, 0])
        a[0] += bad
        a[1] += 1
        at[i] = max(at.get(i, t), t)

    for i, m, ok, t in db.execute(
            "SELECT image_id, model, ok, at FROM verdicts WHERE model LIKE 'reject_suspect%'"
            " OR model LIKE 'reject_like%' OR model = 'pref:notpix' OR model = 'is_pixel_art'"):
        add(i, int(m.endswith(":notpix") or not ok), t)
    pref = {}
    for i, v, t in db.execute("SELECT image_id, value, at FROM image_facts WHERE attr = 'pref'"):
        pref[i] = 0 if v == "notpix" else int(v)
        # the direct question outranks the deck answers it may sit beside
        ans[i] = [int(pref[i] <= 1), 1]
        at[i] = t
    for i, k in db.execute("SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"):
        if i not in ans and medium.fold(k) != medium.BORDER:
            ans[i] = [int(k != medium.PIXEL), 1]
    mr = [i for i, in db.execute(
        "SELECT id FROM images WHERE state <> 'live' AND reason LIKE 'manual_review%'"
        " ORDER BY md5(id::text) LIMIT ?", (MR * 2,)) if i not in ans][:MR]
    return ans, pref, at, mr


def features(db, ids, srcs=None, fmts=None):
    """Feature matrix; `srcs`/`fmts` pin the categorical codes a frozen model
    was fit with, because codes built per batch would renumber them."""
    q = ",".join(f"i.{c}" for c in SCALARS) + "," + ",".join(f"s.{c}" for c in STATS)
    rows = {r[0]: r for r in db.execute(
        f"SELECT i.id, i.source, i.format, i.has_alpha, i.was_lossy, {q}, m.meta"
        " FROM images i LEFT JOIN image_stats s ON s.image_id = i.id"
        " LEFT JOIN image_side m ON m.image_id = i.id WHERE i.id = ANY(?)", (ids,))}
    srcs = srcs or sorted({(r[1] or "").split(":")[0] for r in rows.values()})
    fmts = fmts or sorted({r[2] or "" for r in rows.values()})
    code = lambda xs, x: xs.index(x) if x in xs else np.nan  # noqa: E731
    names = (["source", "format", "has_alpha", "was_lossy"] + list(SCALARS) + list(STATS)
             + ["aspect", "bpp", "likes", "views", "like_rate", "age_d", "desc_len", "tags"])
    out = np.full((len(ids), len(names)), np.nan, np.float32)
    for k, i in enumerate(ids):
        r = rows.get(i)
        if r is None:
            continue
        num = [np.nan if v is None else float(v) for v in r[5:5 + len(SCALARS) + len(STATS)]]
        w, h = num[0], num[1]
        m = r[-1] or {}
        m = json.loads(m) if isinstance(m, str) else m
        likes, views = m.get("score"), m.get("views")
        d = m.get("description") or ""
        age = np.nan
        if isinstance(m.get("created"), str):
            import datetime
            try:
                age = (datetime.datetime(2026, 9, 1) - datetime.datetime.fromisoformat(
                    m["created"]).replace(tzinfo=None)).days
            except ValueError:
                pass
        out[k] = ([code(srcs, (r[1] or "").split(":")[0]), code(fmts, r[2] or ""),
                   float(bool(r[3])), np.nan if r[4] is None else float(r[4])] + num
                  + [max(w, h) / max(min(w, h), 1), (num[8] or 0) / max(w * h, 1),
                     np.nan if likes is None else float(likes),
                     np.nan if views is None else float(views),
                     np.nan if not views else float(likes or 0) / views, age,
                     len(d) if m else np.nan, d.count("#") if m else np.nan])
    return names, out, srcs, fmts


def main():
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    db = dbmod.connect()
    ans, pref, at, mr = labels(db)
    ids = sorted(ans) + mr
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    is_mr = np.array([i not in ans for i in ids])
    y = np.array([1 if m else int(ans[i][0] * 2 >= ans[i][1]) for i, m in zip(ids, is_mr)])
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    del vec
    print(f"{len(ids):,} rows: {int((~is_mr).sum()):,} answered"
          f" ({y[~is_mr].mean():.3f} bad), {int(is_mr.sum()):,} manual_review", flush=True)

    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                          (ids,)))
    g = np.array([fam.get(i) or -i for i in ids])
    good = np.array([pref.get(i, -1) >= 4 for i in ids])
    late = np.array([i in at and str(at[i]) >= V4 for i in ids])
    uni = {i for i, in db.execute(
        "SELECT image_id FROM image_facts WHERE attr = 'certify:tier:reject'")}
    uni = np.array([i in uni for i in ids])
    arr = {i for i, in db.execute(
        "SELECT image_id FROM image_facts WHERE attr = 'certify:arrivals:uniform'")}
    arr = np.array([i in arr for i in ids])

    mname = sorted(medium.models())[-1]
    m = medium.load(mname)
    p_pix, kinds, notpix = medium.predict(m, V)
    h = np.load(".head77.npz")
    head77 = V @ h["coef"][0].astype(np.float32) + float(h["b"][0])
    names, F, srcs, fmts = features(db, ids)
    print(f"features {F.shape}; medium {mname}", flush=True)

    folds = list(GroupKFold(n_splits=5).split(V, y, g))
    oof_vec, oof_pref = np.zeros(len(ids)), np.full(len(ids), np.nan)
    Xp = medium._x({"text": np.asarray(m["text"], np.float32)}, V)
    pr = np.array([pref.get(i, -1) for i in ids], float)
    for n, (tr, te) in enumerate(folds):
        a = tr[~is_mr[tr]]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000,
                                                                class_weight="balanced"))
        clf.fit(V[a], y[a])
        oof_vec[te] = clf.decision_function(V[te])
        # pref ridge on the 1-5 answers only, inverse-frequency weighted as pref.py
        t = tr[pr[tr] >= 1]
        cnt = {c: (pr[t] == c).sum() for c in range(1, 6)}
        rdg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))
        rdg.fit(Xp[t], pr[t], ridgecv__sample_weight=np.array([1 / cnt[c] for c in pr[t]]))
        oof_pref[te] = rdg.predict(Xp[te])
        print(f"  fold {n}: level-1 heads done", flush=True)

    base = np.column_stack([F, p_pix, notpix, kinds, head77, oof_vec, oof_pref])
    cols = names + ["p_pix", "notpix"] + [f"kind:{k}" for k in m["kinds"]] + [
        "head77", "vec_head", "pref_pred"]
    arms = {
        "medium 1-P(pixel)": -p_pix,
        "head77": head77,
        "vec head (human labels)": oof_vec,
        "pref ridge (low = bad)": -oof_pref,
    }
    for tag, use_mr in (("combined", False), ("combined + MR", True)):
        s = np.zeros(len(ids))
        for tr, te in folds:
            if not use_mr:
                tr = tr[~is_mr[tr]]
            gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                     min_child_samples=30, colsample_bytree=0.5,
                                     subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                                     random_state=SEED, verbose=-1, n_jobs=8)
            gbm.fit(base[tr], y[tr], categorical_feature=[0, 1])
            s[te] = gbm.predict_proba(base[te])[:, 1]
        arms[tag] = s
    imp = gbm.booster_.feature_importance("gain")
    print("\ntop features (gain, last fold): " + ", ".join(
        f"{cols[j]} {imp[j] / imp.sum():.2f}" for j in np.argsort(-imp)[:14]))

    ev = ~is_mr
    print(f"\n{'gate':26s} {'AUC':>6s} {'after v4':>9s} {'uniform':>8s}"
          f" {'arrivals':>8s}   bad caught at good-loss <=0.5% / 1% / 2%   (goods n={int(good[ev].sum())})"
          "   | same cuts on arrivals: bad caught, keeps lost")
    for name, s in arms.items():
        a = roc_auc_score(y[ev], s[ev])
        l_ = ev & late
        al = roc_auc_score(y[l_], s[l_]) if len(set(y[l_])) == 2 else np.nan
        u_ = ev & uni
        au = roc_auc_score(y[u_], s[u_]) if len(set(y[u_])) == 2 else np.nan
        a_ = ev & arr
        aa = roc_auc_score(y[a_], s[a_])
        sg = np.sort(s[ev & good])[::-1]
        caught, on_arr = [], []
        for loss in (0.005, 0.01, 0.02):
            t = sg[int(len(sg) * loss)]        # the good image the cut must not pass
            caught.append((s[ev & (y == 1)] > t).mean())
            on_arr.append(f"{(s[a_ & (y == 1)] > t).mean():.2f},{(s[a_ & (y == 0)] > t).mean():.2f}")
        print(f"{name:26s} {a:6.4f} {al:9.4f} {au:8.4f} {aa:8.4f}   "
              + " / ".join(f"{c:.3f}" for c in caught) + "   | " + " / ".join(on_arr))
    print(f"\nn after v4 {int((ev & late).sum()):,}, uniform {int((ev & uni).sum())},"
          f" arrivals {int((ev & arr).sum())} ({y[ev & arr].mean():.3f} bad)")
    # paired bootstrap on arrivals: is the combined gate better than each narrow one there
    a_ = np.flatnonzero(ev & arr)
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(a_, len(a_)) for _ in range(2000)]
    for other in ("head77", "vec head (human labels)", "medium 1-P(pixel)"):
        d = [roc_auc_score(y[b], arms["combined"][b]) - roc_auc_score(y[b], arms[other][b])
             for b in boots if len(set(y[b])) == 2]
        print(f"  arrivals AUC combined - {other}: {np.mean(d):+.4f}"
              f"  95% [{np.quantile(d, .025):+.4f}, {np.quantile(d, .975):+.4f}]")
    freeze(V[~is_mr], y[~is_mr], Xp[pr >= 1], pr[pr >= 1], base, y, cols, srcs, fmts, mname)
    np.savez("probes/gate_combined.npz", ids=ids, y=y, mr=is_mr, good=good, late=late,
             uni=uni, arr=arr, **{k.split()[0].replace("-", "_") + str(n): v
                         for n, (k, v) in enumerate(arms.items())})


def freeze(Va, ya, Xp, pr, base, y, cols, srcs, fmts, mname):
    """The combined + MR gate as `score` replays it: the two level-1 heads refit
    on every answer, the booster on the out-of-fold stack it was measured on."""
    import joblib
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    vec = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000,
                                                             class_weight="balanced"))
    vec.fit(Va, ya)
    cnt = {c: (pr == c).sum() for c in range(1, 6)}
    rdg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))
    rdg.fit(Xp, pr, ridgecv__sample_weight=np.array([1 / cnt[c] for c in pr]))
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                             min_child_samples=30, colsample_bytree=0.5, subsample=0.8,
                             subsample_freq=1, reg_lambda=1.0, random_state=SEED,
                             verbose=-1, n_jobs=8)
    gbm.fit(base, y, categorical_feature=[0, 1])
    joblib.dump({"vec": vec, "pref": rdg, "gbm": gbm, "cols": cols, "srcs": srcs,
                 "fmts": fmts, "medium": mname}, FROZEN)
    print(f"froze {FROZEN}")


def score(db, ids, fz=None):
    """P(a person throws it away) for `ids` under the frozen gate; {id: p}."""
    import joblib
    fz = fz or joblib.load(FROZEN)
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    if not ids:
        return {}
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    m = medium.load(fz["medium"])
    p_pix, kinds, notpix = medium.predict(m, V)
    h = np.load(".head77.npz")
    head77 = V @ h["coef"][0].astype(np.float32) + float(h["b"][0])
    _, F, _, _ = features(db, ids, fz["srcs"], fz["fmts"])
    Xp = medium._x({"text": np.asarray(m["text"], np.float32)}, V)
    base = np.column_stack([F, p_pix, notpix, kinds, head77,
                            fz["vec"].decision_function(V), fz["pref"].predict(Xp)])
    return dict(zip(ids, fz["gbm"].predict_proba(base)[:, 1]))


if __name__ == "__main__":
    main()
