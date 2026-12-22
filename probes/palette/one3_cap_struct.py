"""What can the caption input say at all? (weakness review 2026-12-16, todo/221). No model, CPU, a minute.

  1. The corpus: the share of training rows that are windows, whose caption (Data.caption with crops()) is the noun
     head's tags off the window's own SigLIP2 vector, averaged "It shows <noun>." vectors; and the parts a whole
     row's caption has (title, view, desc, tags, author).
  2. On the local rows (gap/v3/_rows.npz: bench, train and other, 256 each): how much each kind of caption says
     about its own image, by retrieval of the image's vector among the same kind's rows at equal n (rule 78), and
     how far apart the two kinds of caption vector sit (a linear probe's AUC: the deploy kind is the whole row's).
  3. Whether the 1 x 1 plan code is one a caption can name (rule 89): nats of the code a caption explains under a
     cross-validated logistic fit, for the DINO code the model draws (pyr_k32_s1) and for a 32-way k-means of the
     SigLIP2 image vectors (text-aligned), with the image vector's own as the ceiling and the zero-shot share for
     the SigLIP code (the caption's nearest centre, no fit).

    env -u PYTHONPATH .venv/bin/python probes/palette/one3_cap_struct.py --data DIR [--boot 500]
"""
import argparse
import sys

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


def corpus(D):
    z = D.win[D.pool]
    out = {"pool_rows": len(D.pool), "window_share": float(z.mean())}
    whole = D.pool[~z]
    rng = np.random.default_rng(0)
    s = rng.choice(whole, min(200_000, len(whole)), replace=False)
    u = D.row_img[s]
    n = np.diff(D.tx["off"])[u]
    out["whole_with_caption"] = float((n > 0).mean())
    names = ["title", "view", "desc", "tags", "author"]
    off, part = D.tx["off"], D.tx["part"]
    has = np.zeros((len(u), 5), bool)
    for j, i in enumerate(u):
        has[j, np.unique(part[off[i]:off[i + 1]])] = True
    out["whole_part_share"] = {k: float(has[:, i].mean()) for i, k in enumerate(names)}
    return out


def retrieval(cap, vec, n, rng, reps=50):
    """own image's rank among n same-kind rows by cos to the caption: top-1, top-5 (mean over random subsets)"""
    t1, t5 = [], []
    for _ in range(reps):
        i = rng.choice(len(cap), n, replace=False)
        S = cap[i] @ vec[i].T
        rank = (S > S.diagonal()[:, None]).sum(1)
        t1.append((rank == 0).mean()), t5.append((rank < 5).mean())
    return {"top1": float(np.mean(t1)), "top5": float(np.mean(t5)), "chance_top1": 1 / n}


def nats(X, y, k, folds=5, C=1.0):
    """-> (H(code), CE(code | X)) in nats, X's logistic fit cross-validated by fold, add-0.5 smoothed marginal"""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    f = rng.permutation(len(y)) % folds
    ce, h = np.zeros(len(y)), np.zeros(len(y))
    for i in range(folds):
        tr, te = f != i, f == i
        prior = np.bincount(y[tr], minlength=k) + 0.5
        prior = prior / prior.sum()
        h[te] = -np.log(prior[y[te]])
        m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
        p = np.full((te.sum(), k), 1e-9)
        p[:, m.classes_] = m.predict_proba(X[te])
        p = 0.9 * p / p.sum(1, keepdims=True) + 0.1 * prior  # a fold can miss a class: no infinite CE
        ce[te] = -np.log(p[np.arange(te.sum()), y[te]])
    return h, ce


def boot(a, b, n, rng):
    d = a - b
    i = rng.integers(0, len(d), (n, len(d)))
    return float(d.mean()), np.percentile(d[i].mean(1), [2.5, 97.5]).round(3).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr13.toml")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    torch.set_num_threads(4)
    r = config.load(a.recipe, O.Train, [])
    D = O.Data(a.data, "cpu", r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw))
    D.crops()
    print("corpus", corpus(D), flush=True)

    z = np.load(f"{a.data}/_rows.npz")
    rows = np.unique(np.concatenate([z[k] for k in z]))
    rows = rows[np.diff(D.tx["off"])[D.row_img[rows]] > 0]  # the source has a caption (capuse's rows)
    *_, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    vec = torch.nn.functional.normalize(torch.from_numpy(D.crop_vecs(rows)), dim=-1).numpy()
    cap = D.caption(rows, np.random.default_rng(0)).numpy()
    ok = np.abs(cap).sum(1) > 0
    rows, vec, cap, code = rows[ok], vec[ok], cap[ok], plan[0][ok][:, 0, 0].numpy()
    win = D.win[rows]
    print(f"rows {len(rows)} windows {win.sum()} whole {(~win).sum()}", flush=True)
    rng = np.random.default_rng(0)
    n = int(min(win.sum(), (~win).sum()))
    for nm, sel in (("window (noun bag)", win), ("whole (composed)", ~win)):
        c = cap[sel]
        pair = float((c @ c.T)[np.triu_indices(len(c), 1)].mean())
        print(f"{nm:>18}: retrieval at n {n} {retrieval(c, vec[sel], n, rng)}, cos(cap, own image)"
              f" {float((c * vec[sel]).sum(1).mean()):.3f}, mean pairwise cos of captions {pair:.3f}", flush=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    p = cross_val_predict(LogisticRegression(max_iter=2000), cap, win, cv=5, method="predict_proba")[:, 1]
    print(f"caption kind separable: AUC {roc_auc_score(win, p):.3f} (0.5: one distribution)", flush=True)

    from sklearn.cluster import KMeans
    km = KMeans(32, n_init=10, random_state=0).fit(vec)
    scode = km.labels_
    cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    zs = (cap @ cen.T).argmax(1)
    zs5 = (np.argsort(-(cap @ cen.T), 1)[:, :5] == scode[:, None]).any(1)
    print(f"SigLIP-32 code: zero-shot caption -> nearest centre top-1 {(zs == scode).mean():.3f}"
          f" top-5 {zs5.mean():.3f}", flush=True)
    for cn, y in (("DINO 1x1 (pyr_k32_s1)", code), ("SigLIP-32 k-means", scode)):
        _, y = np.unique(y, return_inverse=True)
        k = y.max() + 1
        h, ce_c = nats(cap, y, k)
        _, ce_v = nats(vec, y, k)
        gc, ci_c = boot(h, ce_c, a.boot, rng)
        gv, ci_v = boot(h, ce_v, a.boot, rng)
        for nm, sel in (("all", slice(None)), ("window", win), ("whole", ~win)):
            print(f"{cn:>22} {nm:>6}: H {h[sel].mean():.3f} nats; caption explains {(h - ce_c)[sel].mean():.3f}"
                  f", image vector {(h - ce_v)[sel].mean():.3f}" + (f" (CI caption {ci_c}, image {ci_v})"
                                                                     if nm == "all" else ""), flush=True)
        print(f"{cn:>22}: caption / image share {gc / max(gv, 1e-9):.2f}", flush=True)


if __name__ == "__main__":
    main()
