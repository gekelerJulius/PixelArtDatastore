"""The arrival gate judged on five scores (TODO entry 96, the owner's rule of
2026-09-23): a gate is good when it retires most of 1 and 2, some of 3, and
almost none of 4 and 5. Precision of the retired pile is no longer the bar.

Every answered image gets one score:

  pref 1-5          as given (the direct question outranks any deck answer)
  1                 a manual reject: reject deck, `:notpix`, `is_pixel_art`
                    false, pref notpix, `human_medium` not pixel art
  2                 answered both ways - reject once, keep once
  keep              a deck keep with no pref: not a score, so a training row
                    only, never in the per-score table

`manual_review%` retirements are a person's rejects too and train as 1s as in
v2, but were chosen while browsing, so they are never scored on.

The stack is v2's (`gate_combined.py`), out of fold by variant family, with
two changes the scores allow: the pref ridge is fit on all five scores, not
only pref's, and the arms differ in how they use them. The table is the rate
each arm retires per score at the cut where 4-5 loses 1 / 2 / 5%, per source,
and on the spriters deck (`certify:arrivals:spriters`, 60 per decile of v2's p)
the same cut as a share of spriters arrivals.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import answers, db as dbmod, medium, suspects  # noqa: E402
from pad.reject import features  # noqa: E402
from probes.gate_combined import MR, SEED, freeze  # noqa: E402
from probes.gate_deck import SPRITERS  # noqa: E402

OUT = "probes/gate_five.npz"
# v3: the `binary` arm frozen - v2's recipe on the five scores, the spriters
# deck in it. Weighting 4-5 x5 moved nothing and the regressor lost more keeps.
V3 = ".gate_combined_v3.pkl"
# v4: the same recipe with the 400 near-cut cards (`gate_deck.py --near`) in it
V4 = ".gate_combined_v4.pkl"
# v5 (`--v5`): the same recipe again, with the 990 readgate cards and every
# answer since v4's freeze. Judged on the rows v4 never saw (not in OUT's ids):
# v4 there is out of sample by construction, and the readgate cards are v4's
# own retirements, the one place its mistakes are dense.
V5 = ".gate_combined_v5.pkl"
# v6 (`--v6`): again, with the v5low and border readgate decks; judged the same
# way against v5, on the rows not in v5's npz.
V6 = ".gate_combined_v6.pkl"
VER = "v6" if "--v6" in sys.argv else "v5" if "--v5" in sys.argv else None
LOSS = (0.01, 0.02, 0.05)
GROUPS = ("all", "pixilart", "spriters", "reddit")


def scores(db):
    """{id: 1-5 or 0 for an unscored keep}, and the manual_review ids."""
    deck = {}
    for i, m, ok in db.execute(
            "SELECT image_id, model, ok FROM verdicts WHERE model LIKE 'reject_suspect%'"
            " OR model LIKE 'reject_like%' OR model IN ('pref:notpix', 'is_pixel_art')"):
        deck.setdefault(i, set()).add(bool(m.endswith(":notpix") or not ok))
    out = {i: 2 if len(a) == 2 else (1 if True in a else 0) for i, a in deck.items()}
    for i, k in db.execute("SELECT id, human_medium FROM images WHERE human_medium IS NOT NULL"):
        if i not in out and medium.fold(k) != medium.BORDER:
            out[i] = 0 if k == medium.PIXEL else 1
    for i, v in db.execute("SELECT image_id, value FROM image_facts WHERE attr = 'pref'"
                           " AND " + answers.NOT_BULK):
        out[i] = 1 if v == "notpix" else int(v)
    mr = [i for i, in db.execute(
        "SELECT id FROM images WHERE state <> 'live' AND reason LIKE 'manual_review%'"
        " ORDER BY md5(id::text) LIMIT ?", (MR * 2,)) if i not in out][:MR]
    return out, mr


def main():
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    db = dbmod.connect()
    sc, mr = scores(db)
    ids = sorted(sc) + mr
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    del vec
    s = np.array([sc.get(i, 1) for i in ids])
    is_mr = np.array([i not in sc for i in ids])
    y = (s >= 1) & (s <= 2)
    print(f"{len(ids):,} rows: " + ", ".join(
        f"{k} {int(((s == k) & ~is_mr).sum()):,}" for k in range(1, 6))
        + f", keep {int((s == 0).sum()):,}, manual_review {int(is_mr.sum()):,}", flush=True)

    src = dict(db.execute("SELECT id, split_part(source, ':', 1) FROM images WHERE id = ANY(?)",
                          (ids,)))
    src = np.array([src.get(i, "") for i in ids])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                          (ids,)))
    g = np.array([fam.get(i) or -i for i in ids])
    dk = {i: json.loads(v) for i, v in db.execute(
        "SELECT image_id, value FROM image_facts WHERE attr = ?", (SPRITERS[1],))}

    mname = sorted(medium.models())[-1]
    m = medium.load(mname)
    p_pix, kinds, notpix = medium.predict(m, V)
    h = np.load(".head77.npz")
    head77 = V @ h["coef"][0].astype(np.float32) + float(h["b"][0])
    names, F, srcs, fmts = features(db, ids)
    Xp = medium._x({"text": np.asarray(m["text"], np.float32)}, V)
    folds = list(GroupKFold(n_splits=5).split(V, y, g))
    oof_vec, oof_pref = np.zeros(len(ids)), np.zeros(len(ids))
    for n, (tr, te) in enumerate(folds):
        a = tr[~is_mr[tr] & (s[tr] >= 0)]
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.05, max_iter=2000, class_weight="balanced"))
        clf.fit(V[a], y[a])
        oof_vec[te] = clf.decision_function(V[te])
        t = tr[~is_mr[tr] & (s[tr] >= 1)]
        cnt = {c: (s[t] == c).sum() for c in range(1, 6)}
        rdg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))
        rdg.fit(Xp[t], s[t], ridgecv__sample_weight=np.array([1 / cnt[c] for c in s[t]]))
        oof_pref[te] = rdg.predict(Xp[te])
        print(f"  fold {n}: level-1 heads done", flush=True)
    base = np.column_stack([F, p_pix, notpix, kinds, head77, oof_vec, oof_pref])

    kw = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
              colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
              random_state=SEED, verbose=-1, n_jobs=8)
    good = s >= 4
    arms = {}
    # v2's recipe with flips as bad: bad = 1-2, everything else kept
    # the same, with 4-5 weighted 5x: the rule is about not losing them
    # a regressor on the five scores (keeps have none and sit out), p = low score
    for tag in ("binary", "binary 4-5 x5", "regress"):
        p = np.zeros(len(ids))
        for tr, te in folds:
            if tag == "regress":
                tr = tr[s[tr] >= 1]
                r = lgb.LGBMRegressor(**kw).fit(base[tr], s[tr], categorical_feature=[0, 1])
                p[te] = (5 - r.predict(base[te])) / 4
            else:
                w = np.where(good[tr], 5.0, 1.0) if "x5" in tag else None
                c = lgb.LGBMClassifier(**kw).fit(base[tr], y[tr], sample_weight=w,
                                                categorical_feature=[0, 1])
                p[te] = c.predict_proba(base[te])[:, 1]
        arms[tag] = p
        print(f"  {tag} done", flush=True)

    ev = ~is_mr & (s >= 1)
    for gname in GROUPS:
        gm = ev & ((src == gname) if gname != "all" else True)
        n45 = int((gm & good).sum())
        print(f"\n== {gname}: " + ", ".join(f"{k}:{int((gm & (s == k)).sum())}"
                                           for k in range(1, 6)) + f"  (cut on its own {n45} goods)")
        print(f"{'arm':16s} {'4-5 loss':>8s} {'p>=':>6s} " + " ".join(
            f"{'ret ' + str(k):>7s}" for k in range(1, 6)) + f" {'keep':>6s}")
        for tag, p in arms.items():
            sg = np.sort(p[gm & good])[::-1]
            for loss in LOSS:
                t = sg[min(int(len(sg) * loss), len(sg) - 1)]
                r = [(p[gm & (s == k)] > t).mean() if (gm & (s == k)).any() else np.nan
                     for k in range(1, 6)]
                km = (s == 0) & ((src == gname) if gname != "all" else True)
                print(f"{tag:16s} {loss:8.0%} {t:6.3f} " + " ".join(f"{x:7.1%}" for x in r)
                      + f" {(p[km] > t).mean():6.1%}")
    # the spriters deck is a stratified sample of spriters arrivals: each decile
    # is a tenth of them, so a cut's share of arrivals is the mean of the deciles'
    ix = {i: k for k, i in enumerate(ids)}
    print("\n== spriters arrivals (the 600-card deck, decile-weighted), spriters' own cut")
    sm = ev & (src == "spriters")
    for tag, p in arms.items():
        sg = np.sort(p[sm & good])[::-1]
        for loss in LOSS:
            t = sg[min(int(len(sg) * loss), len(sg) - 1)]
            by = {}
            for i, v in dk.items():
                if i in ix:
                    by.setdefault(v["stratum"], []).append((s[ix[i]] in (1, 2), p[ix[i]] > t))
            bad = np.mean([np.mean([b for b, _ in c]) for c in by.values()])
            ret = np.mean([np.mean([r for _, r in c]) for c in by.values()])
            caught = np.mean([np.mean([b and r for b, r in c]) for c in by.values()]) / bad
            lost = np.mean([np.mean([(not b) and r for b, r in c]) for c in by.values()]) / (1 - bad)
            print(f"{tag:16s} {loss:4.0%} p>={t:.3f}: retires {ret:.1%} of arrivals,"
                  f" {caught:.1%} of their rejects, {lost:.1%} of their keeps (base {bad:.1%} bad)")
    if VER:
        since(db, ids, V, s, is_mr, src, arms["binary"])
    if "--freeze" in sys.argv:
        a, r = ~is_mr & (s >= 0), ~is_mr & (s >= 1)
        cols = names + ["p_pix", "notpix"] + [f"kind:{k}" for k in m["kinds"]] + [
            "head77", "vec_head", "pref_pred"]
        freeze(V[a], y[a], Xp[r], s[r], base, y, cols, srcs, fmts, mname, {"v5": V5, "v6": V6}.get(VER, V4))
    np.savez(OUT.replace(".npz", f"_{VER}.npz") if VER else OUT, ids=ids, s=s, mr=is_mr, src=src, **{k.replace(" ", "_").replace("-", "_"): v
                                                   for k, v in arms.items()})


def since(db, ids, V, s, is_mr, src, p5):
    """Frozen v4 against the new arm, out of fold, on the scored rows v4 was
    not fit on. v4 is read at its live cuts; the new arm at the cut that
    retires as many of those rows' 1-2s, so the difference is the 3-5s kept."""
    from sklearn.metrics import roc_auc_score
    from pad import reject
    old = set(np.load(OUT.replace(".npz", "_v5.npz") if VER == "v6" else OUT)["ids"].tolist())
    new = np.array([i not in old for i in ids]) & ~is_mr & (s >= 1)
    rg = {i for i, in db.execute("SELECT image_id FROM image_facts WHERE attr = 'readgate:card'")}
    ix = np.flatnonzero(new)
    p4 = np.full(len(ids), np.nan)
    p4[ix] = reject.predict(db, [ids[k] for k in ix], V[ix])
    cut = np.array([reject.CUT.get(x, reject.DEFAULT) for x in src])
    card = np.array([i in rg for i in ids])
    stra = dict(db.execute("SELECT image_id, split_part(pad_json(value)->>'stratum', ':', 2) || ':'"
                           " || split_part(pad_json(value)->>'stratum', ':', 4) FROM image_facts"
                           " WHERE attr = 'readgate:card'"))
    st = np.array([stra.get(i, "") for i in ids])
    decks = [(k, new & (st == k)) for k in sorted(set(st[new]) - {""})]
    for name, m in [("since live", new), ("readgate", new & card),
                    ("since live, not readgate", new & ~card)] + decks:
        bad, good = m & (s <= 2), m & (s >= 4)
        print(f"\n== {name}: " + ", ".join(f"{k}:{int((m & (s == k)).sum())}" for k in range(1, 6)))
        if bad.any() and good.any():
            y = s[bad | good] <= 2
            print(f"AUC 1-2 vs 4-5: live {roc_auc_score(y, p4[bad | good]):.4f}"
                  f"  new {roc_auc_score(y, p5[bad | good]):.4f}")
        r4 = p4 >= cut
        # the v5 threshold that retires the same share of these rows' 1-2s
        t = np.quantile(p5[bad], 1 - r4[bad].mean()) if bad.any() else 1.0
        for tag, r in (("live cuts", r4), (f"new p>={t:.3f}", p5 >= t)):
            print(f"{tag:16s} " + " ".join(
                f"ret {k} {r[m & (s == k)].mean():6.1%}" if (m & (s == k)).any() else f"ret {k}    -  "
                for k in range(1, 6)))


if __name__ == "__main__":
    main()
