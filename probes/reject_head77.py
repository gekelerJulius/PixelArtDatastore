"""Entry 77 step two: a reject head fit on retired *judgement* rows, not on cards.

Positives are rows a person or a judgement rule retired (`manual_review%`,
`reject_suspect%`, `medium:%`); `blank`, `too small`, `duplicate` and `unsplit`
are left out because they are rules the head would simply relearn. Negatives are
v36's live `train` tier.

Features are the stored SigLIP2 vector alone: the 22 scalars live in
`image_stats`, whose `emb_iso` column needs a full `pad outliers --iso` pass to
be current, and the point of this entry is that the vectors are already there.

The yardstick is § 14u's: never the training label. Held out and never trained
on are every image a person answered under `reject_suspect`, and the headline is
the 300 uniform cards of `certify:tier:reject` - v36's live reject tier, read as
a disagreement rate.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod  # noqa: E402

FAM = ("manual_review%", "reject_suspect%", "medium:%")
PER_FAM = 60_000
NEG = 150_000
DIM = 1152


def ids_for(db, sql, params=()):
    return [i for i, in db.execute(sql, params)]


def load(db, ids, chunk=20_000):
    """(ids that had a vector, fp32 matrix). Own loader: dupes.vectors is
    state='live' by construction and half of these rows are retired."""
    keep, out = [], []
    for k in range(0, len(ids), chunk):
        part = sorted(ids[k:k + chunk])
        got = db.execute("SELECT image_id, v FROM emb_image WHERE image_id = ANY(?)",
                         (part,)).fetchall()
        for i, v in got:
            keep.append(i)
            out.append(v.to_numpy())
        print(f"  {len(keep):,}/{len(ids):,}", end="\r", flush=True)
    X = np.asarray(out, np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return np.array(keep, np.int64), X


def main():
    db = dbmod.connect()
    held = dict(db.execute(
        "SELECT image_id, bool_and(ok) FROM verdicts WHERE model = 'reject_suspect'"
        " GROUP BY image_id"))
    uniform = set(ids_for(db, "SELECT image_id FROM image_facts WHERE attr = ?",
                          ("certify:tier:reject",))) & set(held)
    print(f"held-out person verdicts {len(held):,}; uniform reject-tier cards {len(uniform):,}")

    pos = []
    for f in FAM:
        got = ids_for(db, "SELECT id FROM images WHERE state = 'rejected' AND reason LIKE ?"
                          " ORDER BY random() LIMIT ?", (f, PER_FAM))
        print(f"  {f}: {len(got):,}")
        pos += got
    neg = ids_for(db, "SELECT id FROM images WHERE state = 'live' AND tier = 'train'"
                      " ORDER BY random() LIMIT ?", (NEG,))
    pos = [i for i in pos if i not in held]
    neg = [i for i in neg if i not in held]
    print(f"train pool: {len(pos):,} positives, {len(neg):,} negatives")

    pid, Xp = load(db, pos)
    nid, Xn = load(db, neg)
    X = np.vstack([Xp, Xn])
    y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    print(f"\nfitting on {X.shape}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(X, y)
    print(f"train AUC (circular, ignore): {roc_auc_score(y, clf.decision_function(X)):.4f}")

    hid, Xh = load(db, list(held))
    yh = np.array([0 if held[int(i)] else 1 for i in hid], float)   # ok=keep -> 0
    s = clf.predict_proba(Xh)[:, 1]
    print(f"\nperson-answered cards n={len(hid):,} bad={yh.mean():.3f}"
          f"  AUC={roc_auc_score(yh, s):.4f}")

    m = np.array([int(i) in uniform for i in hid])
    su, yu = s[m], yh[m]
    print(f"uniform reject-tier cards n={m.sum()} bad={yu.mean():.3f}"
          f"  AUC={roc_auc_score(yu, su):.4f}")
    print("\n  cut   flagged  precision(bad)   [95% lb]")
    for q in (0.50, 0.70, 0.80, 0.90, 0.95, 0.99):
        t = np.quantile(s, q)          # threshold from the *card* score spread
        f = su >= t
        if f.sum() < 5:
            continue
        k, n = int(yu[f].sum()), int(f.sum())
        lb = _lb(k, n)
        print(f"  q{q:<5.2f} {n:5d}   {k}/{n} = {k / n:.3f}      {lb:.3f}")
    np.savez("/tmp/reject_head77.npz", coef=clf.coef_, b=clf.intercept_)


def _lb(k, n, alpha=0.05):
    """One-sided Clopper-Pearson lower bound, the same bar entry 43 uses."""
    from scipy.stats import beta
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


if __name__ == "__main__":
    main()
