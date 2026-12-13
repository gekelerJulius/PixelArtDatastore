"""Does a bulk label help the gate or teach it a style? (owner, 2026-09-29)

The SD Gundam G Generation rip on spriters (~113k images, one artist's
consistent, very detailed mechs) was scored 3 wholesale: 222 cards read one by
one in /label?q=readgate, the rest written under deck 'bulk:sdgundam'. The
human 3s in the whole training set number ~950, so taken as rows the bulk
makes the 3 class ~99% one style and the training set ~70% one rip.

The yardstick is the level-1 logistic head of `gate_five` (bad = 1-2, the
rest kept, balanced), out of fold by variant family, judged only on the
cards that are *not* the rip - what the gate does to everything else:

  none      no rip rows at all
  read      + the rip cards a person read
  bulk      + every bulk row at weight 1
  bulk=read + the bulk rows, their total weight held to the read cards' count

Reported per arm: AUC 1-2 vs 4-5 on non-rip cards, the retire rate per score
at the cut that loses 1% of their 4-5s, and the share of the bulk it retires.

    taskset -c 8-19 .venv/bin/python probes/gate_bulk.py
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pad import db as dbmod, suspects, util  # noqa: E402
from probes.gate_five import scores  # noqa: E402

PAT = r"![gr][0-9]{2,4}(u[0-9]{5})?_"
DECK = "bulk:sdgundam"
SEED = 0


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    db = dbmod.connect()
    rip = {i for i, in db.execute(
        "SELECT id FROM images WHERE source = 'spriters' AND path ~ ?", (PAT,))}
    read = {i for i, in db.execute(
        "SELECT DISTINCT image_id FROM answers WHERE task = 'f:pref' AND deck IS DISTINCT FROM ?",
        (DECK,))}
    sc, _ = scores(db)
    # a bulk row is a 3 whatever is in the store mid-write; a read one is as scored
    lab = {i: s for i, s in sc.items() if s >= 1 and (i not in rip or i in read)}
    # the bulk is the rest of the rip, by name: independent of how far the
    # write has got
    bulk = rip - read - set(lab)
    lab |= {i: 3 for i in bulk}
    ids = sorted(lab)
    vec = suspects.vectors(db, ids)
    ids = [i for i in ids if i in vec]
    V = np.stack([vec[i] for i in ids]).astype(np.float32)
    del vec
    s = np.array([lab[i] for i in ids])
    in_rip = np.array([i in rip for i in ids])
    is_bulk = np.array([i in bulk for i in ids])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets WHERE image_id = ANY(?)",
                          (ids,)))
    g = np.array([fam.get(i) or -i for i in ids])
    y = s <= 2
    ev = ~in_rip
    print(f"{len(ids):,} rows: {int(ev.sum()):,} not the rip, {int((in_rip & ~is_bulk).sum())}"
          f" rip cards read ({', '.join(f'{k}:{int((in_rip & ~is_bulk & (s == k)).sum())}' for k in range(1, 6))}),"
          f" {int(is_bulk.sum()):,} bulk 3s", flush=True)

    # folds over the non-rip rows only, so every arm is judged on the same cards
    folds = list(GroupKFold(n_splits=5).split(V[ev], y[ev], g[ev]))
    evi = np.flatnonzero(ev)
    arms = {"none": ~ev & False, "read": in_rip & ~is_bulk, "bulk": in_rip, "bulk=read": in_rip}
    n_read = int((in_rip & ~is_bulk).sum())
    for tag, extra in arms.items():
        p = np.zeros(len(ids))
        pb = []
        for n, (tr, te) in enumerate(folds):
            tr = np.concatenate([evi[tr], np.flatnonzero(extra)])
            w = np.ones(len(tr))
            if tag == "bulk=read":
                w[is_bulk[tr]] = n_read / is_bulk.sum()
            clf = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.05, max_iter=2000, class_weight="balanced"))
            clf.fit(V[tr], y[tr], logisticregression__sample_weight=w)
            p[evi[te]] = clf.predict_proba(V[evi[te]])[:, 1]
            pb.append(clf.predict_proba(V[is_bulk])[:, 1])
            print(f"  {tag} fold {n} done", flush=True)
        pe, se = p[ev], s[ev]
        m = (se <= 2) | (se >= 4)
        auc = roc_auc_score(se[m] <= 2, pe[m])
        t = np.sort(pe[se >= 4])[::-1][int((se >= 4).sum() * 0.01)]
        ret = [(pe[se == k] > t) for k in range(1, 6)]
        rb = np.mean([(q > t).mean() for q in pb])
        print(f"{tag:10s} AUC {auc:.4f}  cut {t:.3f}  " + "  ".join(
            f"ret{k} {r.mean():6.1%} [{util.ci(int(r.sum()), len(r))[0]:.1%},{util.ci(int(r.sum()), len(r))[1]:.1%}]"
            for k, r in enumerate(ret, 1)) + f"  bulk retired {rb:6.1%}", flush=True)


if __name__ == "__main__":
    main()
