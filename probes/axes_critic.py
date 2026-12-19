"""Which named axes of emb_image (docs/measured/embedder.md § 14ff) carry the bench's SigLIP tell? The probe is bench.py's
own (logistic C=1, balanced, StratifiedKFold(c2st.FOLDS) on draws' vecs.npz vs the bench reals' stored vectors). Per
axis, against random orthonormal bases of the same rank:
  rm     the probe's AUC with the axis projected out (does the tell survive without it?)
  only   the probe on the axis's coordinates alone (can the axis tell by itself?)
  shift  share of |mean(draws) - mean(reals)|^2 inside the axis (chance r/1152)
  w      share of the full probe's weight energy inside the axis (chance r/1152)
"content" is the remainder after the union of the five clean bases (§ 14ff: flip and bg overlap colour).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. OMP_NUM_THREADS=12 .venv/bin/python probes/axes_critic.py DRAWDIR..."""
import os
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")
CLEAN = ("colour", "medium", "dither", "aa", "perspective")
RANDOM = 20


def main(dirs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from pad import db
    from probes import c2st
    z = np.load(db.STORE / "axes" / "v1.npz")
    bases = {k: z[k] for k in z.files}
    U = np.linalg.qr(np.concatenate([bases[k] for k in CLEAN]).T)[0].T
    bases["union5"] = U
    reals = np.load(f"{BENCH}/bench_cache.npz")["sv"]
    D = reals.shape[1]

    def probe(X, lab):
        return cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, lab,
                                 cv=StratifiedKFold(c2st.FOLDS, shuffle=True, random_state=0), method="decision_function")

    def rand(r, seed):
        return np.linalg.qr(np.random.default_rng(seed).standard_normal((D, r)))[0].T

    for d in dirs:
        F = np.load(f"{d}/vecs.npz")["pal"].astype(np.float32)
        X, lab = np.concatenate([F, reals]), np.r_[np.ones(len(F)), np.zeros(len(reals))]
        base = probe(X, lab)
        b_auc = roc_auc_score(lab, base)
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, len(lab), len(lab)) for _ in range(500)]
        w = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, lab).coef_[0]
        mu = F.mean(0) - reals.mean(0)

        def reads(B):
            rm = probe(X - (X @ B.T) @ B, lab)
            only = probe(X @ B.T, lab)
            return (roc_auc_score(lab, rm), roc_auc_score(lab, only),
                    float(((B @ mu)**2).sum() / (mu**2).sum()), float(((B @ w)**2).sum() / (w**2).sum()), rm)

        print(f"\n{d}  n {len(F)} draws / {len(reals)} reals   probe AUC {b_auc:.3f}")
        print(f"{'axis':12s} {'r':>3s}  {'rm AUC [d vs base 95%]':>30s} {'rnd rm':>7s}  {'only':>6s} {'rnd':>6s}"
              f"  {'shift':>6s} {'rnd':>6s}  {'w':>6s} {'chance':>6s}")
        for k, B in bases.items():
            a_rm, a_only, sh, ws, s_rm = reads(B)
            dl = [roc_auc_score(lab[i], s_rm[i]) - roc_auc_score(lab[i], base[i]) for i in idx]
            lo, hi = np.percentile(dl, [2.5, 97.5])
            rr = np.array([reads(rand(len(B), s))[:3] for s in range(RANDOM)])
            print(f"{k:12s} {len(B):3d}  {a_rm:.3f} [{a_rm - b_auc:+.3f} {lo:+.3f},{hi:+.3f}] {rr[:, 0].mean():7.3f}"
                  f"  {a_only:6.3f} {rr[:, 1].mean():6.3f}  {sh:6.3f} {rr[:, 2].mean():6.3f}  {ws:6.3f} {len(B) / D:6.3f}",
                  flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
