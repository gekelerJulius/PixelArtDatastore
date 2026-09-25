"""The taste head as five classes plus `notpix`, and what share of the live corpus each gets
(docs/measured/bookkeeping.md § 14eu).

Two fits on SigLIP2 + the medium model's prompt cosines, both inverse-frequency
weighted so no class's count in the deck acts as its prior - the deck's counts
are not the corpus's (§ 14em: `prefhi` dealt the head's own top picks, so 4s
and 5s are over-represented five- to thirtyfold):

  * weighted ridge on 1-5, rounded - what `pad/pref.py` deploys; and
  * multinomial logistic regression, `class_weight='balanced'`, six classes.

Scored out-of-fold by variant family, pooled and on the cards answered before
the `prefhi` cut (the head had no say in which those were).

Calibration: the balanced fit assumes a uniform prior, so its posteriors are
multiplied by the class mix of the cards answered before the `prefhi` cut -
the uniform `pref` deck, the only unbiased draw (only `pref` and `prefhi` write
a score) - *that today's gates would keep*. The deck was drawn 09-17..22,
before medium's retirement (09-22, P(pixel art) < 0.5) and the v4 reject gate
(09-23) ran over the corpus, and the raw deck mix put 16% on 1s and 24% on
notpix that neither survives: the v4 gate out of fold (`gate_five.npz`) keeps
17% of the 1s and medium 33% of notpix. So a card counts toward the prior only
if medium's stored P(pixel art) >= RETIRE and its out-of-fold gate p is under
its source's cut; 1s whose card has neither score (301 of 605, retired before
either ran) sit out. Medium's P is in-sample for the notpix cards, which are
its labels, so notpix's share is if anything low. Out of fold the prior comes
from the training folds' surviving pre-cut cards.
Two label-free alternatives were tried first and failed their own check on
the pre-cut cards: Saerens EM put 0.1% on the 4s (truth 8.1%) and 0% on 1, 4
and 5 corpus-wide; adjusted classify-and-count zeroed the 1s and the 4s.
"""
import sys

import numpy as np

from pad import db as dbmod, dupes, medium, reject, suspects
from probes.pref_anneal import CUT

LAB = ["1", "2", "3", "4", "5", "notpix"]


def data(db):
    rows = db.execute("SELECT image_id, value, at < ? FROM image_facts WHERE attr='pref'"
                      " AND value = ANY(?)", (CUT, LAB)).fetchall()
    vec = suspects.vectors(db, [r[0] for r in rows])
    rows = [r for r in rows if r[0] in vec]
    ids = [r[0] for r in rows]
    m = medium.load(sorted(medium.models())[-1])
    T = np.asarray(m["text"], dtype=np.float32)
    X = medium._x({"text": T}, np.stack([vec[i] for i in ids]))
    y = np.array([LAB.index(r[1]) for r in rows])        # 0..4 = score 1..5, 5 = notpix
    early = np.array([bool(r[2]) for r in rows])
    fam = dict(db.execute("SELECT image_id, family FROM image_facets"
                          " WHERE image_id = ANY(?)", (ids,)))
    g = np.array([str(fam.get(i) or i) for i in ids])
    return X, y, early & kept(db, ids), g, T


def kept(db, ids):
    """Cards today's gates would keep had nobody answered them: medium's
    retirement cut and the v4 reject gate's out-of-fold p (module docstring)."""
    d = np.load("probes/gate_five.npz")
    gp = dict(zip(d["ids"].tolist(), d["binary"].tolist()))
    r = {i: (src, pix) for i, src, pix in db.execute(
        "SELECT i.id, split_part(i.source, ':', 1), m.conf FROM images i"
        " LEFT JOIN image_facts m ON m.image_id = i.id AND m.attr = ?"
        " WHERE i.id = ANY(?)", (medium.PIX, ids))}
    out = []
    for i in ids:
        src, pix = r.get(i, (None, None))
        p = gp.get(i)
        out.append(pix is not None and p is not None and pix >= medium.RETIRE
                   and p < reject.CUT.get(src, reject.DEFAULT))
    return np.array(out)


def ridge():
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 12)))


def logit(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=3000))


def invw(y):
    cnt = np.bincount(y, minlength=len(LAB)).astype(float)
    return 1.0 / cnt[y]


def fit_ridge(X, y):
    s = y < 5
    return ridge().fit(X[s], y[s] + 1.0, ridgecv__sample_weight=invw(y[s]))


def oof(X, y, g, early, C):
    from sklearn.model_selection import GroupKFold
    pr = np.zeros(len(y))
    P = np.zeros((len(y), len(LAB)))
    Q = np.zeros_like(P)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        pr[te] = np.clip(fit_ridge(X[tr], y[tr]).predict(X[te]), 1, 5)
        P[te] = logit(C).fit(X[tr], y[tr]).predict_proba(X[te])
        Q[te] = shift(P[te], prior(y[tr][early[tr]]))
    return pr, P, Q


def prior(y):
    return np.bincount(y, minlength=len(LAB)) / len(y)


def shift(P, pi):
    """Posteriors under prior `pi` from a fit whose training prior was uniform
    (every class weighted to equal mass)."""
    Q = P * pi
    return Q / Q.sum(1, keepdims=True)


def report(name, y, pr, P, Q):
    from sklearn.metrics import f1_score
    s = y < 5
    t = y[s] + 1
    r = np.rint(pr[s]).astype(int)
    f = f1_score(t, r, labels=[1, 2, 3, 4, 5], average=None, zero_division=0)
    print(f"\n{name}: n={len(y)} (1-5: {s.sum()}, notpix: {(~s).sum()})")
    print(f"  ridge  1-5   MAE {np.abs(pr[s] - t).mean():.3f}  macro F1 {f.mean():.3f}  "
          + "  ".join(f"{c}:{x:.3f}" for c, x in zip(LAB, f)))
    print("  mix  true       " + " ".join(f"{x:.3f}" for x in prior(y)))
    for tag, R in (("logit", P), ("logit+prior", Q)):
        a = R.argmax(1)
        f6 = f1_score(y, a, labels=range(6), average=None, zero_division=0)
        # MAE on the 1-5 cards from the classifier's best 1-5 class, so a
        # notpix call does not have to be given a number
        a5 = R[s, :5].argmax(1) + 1
        print(f"  {tag:<12} 6-way MAE {np.abs(a5 - t).mean():.3f}  macro F1 {f6.mean():.3f}"
              f" (1-5 only {f6[:5].mean():.3f})  "
              + "  ".join(f"{c}:{x:.3f}" for c, x in zip(LAB, f6)))
        print(f"       argmax     " + " ".join(f"{x:.3f}" for x in prior(a))
              + "   mean posterior " + " ".join(f"{x:.3f}" for x in R.mean(0)))


def corpus(db, X, y, early, T, C, bias):
    import torch
    rm = fit_ridge(X, y)
    lm = logit(C).fit(X, y)
    dev = "cuda"

    def lin(pipe, coef, b):
        sc = pipe[0]
        W = coef / sc.scale_[None, :]
        b = b - W @ sc.mean_
        return (torch.tensor(W.T, dtype=torch.float32, device=dev),
                torch.tensor(b, dtype=torch.float32, device=dev))
    Wr, br = lin(rm, rm[-1].coef_[None, :], np.atleast_1d(rm[-1].intercept_))
    Wl, bl = lin(lm, lm[-1].coef_, lm[-1].intercept_)
    Tt = torch.tensor(T.T, device=dev)
    print("\nloading live vectors...", flush=True)
    ids, V = dupes.vectors(db, device="cpu")
    n = len(ids)
    print(f"  {n:,} live vectors", flush=True)
    rc = torch.zeros(5, dtype=torch.long, device=dev)
    pi = torch.tensor(prior(y[early]), dtype=torch.float32, device=dev)
    print("prior (pre-cut uniform deck past today's gates): " + " ".join(
        f"{c}:{x:.3f}" for c, x in zip(LAB, pi.tolist())))
    ac = torch.zeros(6, dtype=torch.long, device=dev)
    qc = torch.zeros(6, dtype=torch.long, device=dev)
    qm = torch.zeros(6, dtype=torch.float64, device=dev)
    pm = torch.zeros(6, dtype=torch.float64, device=dev)
    for k in range(0, n, 200_000):
        v = V[k:k + 200_000].to(dev, torch.float32)
        x = torch.cat([v @ Tt, v], 1)
        r = torch.clamp(torch.round(x @ Wr + br).squeeze(1), 1, 5).long() - 1
        rc += torch.bincount(r, minlength=5)
        p = torch.softmax(x @ Wl + bl, 1)
        ac += torch.bincount(p.argmax(1), minlength=6)
        pm += p.sum(0).double()
        q = p * pi
        q /= q.sum(1, keepdim=True)
        qc += torch.bincount(q.argmax(1), minlength=6)
        qm += q.sum(0).double()
    bm = pm * torch.tensor(bias, dtype=torch.float64, device=dev)
    bm *= n / bm.sum()
    print(f"\ncorpus: {n:,} live images")
    print("  class   ridge-round        logit-argmax     logit+prior argmax  logit+prior mean"
          "   logit mean         bias-corrected")
    for c in range(6):
        rr = f"{rc[c].item():>9,} {rc[c].item() / n:6.1%}" if c < 5 else " " * 16
        print(f"  {LAB[c]:>6}  {rr}   {ac[c].item():>9,} {ac[c].item() / n:6.1%}"
              f"   {qc[c].item():>9,} {qc[c].item() / n:6.1%}"
              f"   {qm[c].item():>11,.0f} {qm[c].item() / n:6.1%}"
              f"   {pm[c].item():>11,.0f} {pm[c].item() / n:6.1%}"
              f"   {bm[c].item():>11,.0f} {bm[c].item() / n:6.1%}")


def main():
    db = dbmod.connect()
    X, y, early, g, T = data(db)
    print(f"{len(y):,} cards: " + " ".join(f"{c}:{(y == i).sum()}" for i, c in enumerate(LAB))
          + f"  ({early.sum()} before the prefhi cut and past today's gates)")
    C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
    pr, P, Q = oof(X, y, g, early, C)
    report("pooled, out-of-fold", y, pr, P, Q)
    report("pre-prefhi past the gates, out-of-fold", y[early], pr[early], P[early], Q[early])
    # the prior shift crushes the edge classes on its own check (§ 14eu), so the
    # corpus mean posterior is instead rescaled per class by
    # how far it missed the surviving pre-cut cards out of fold
    corpus(db, X, y, early, T, C, prior(y[early]) / P[early].mean(0))


if __name__ == "__main__":
    main()
