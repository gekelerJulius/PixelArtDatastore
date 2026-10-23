"""What does bench.py's SigLIP critic read on scenes? Every scene intervention (T_MU, the edge
term, 4 h, shift 6, CFG 3/3) left it at 0.92-0.95, so this asks four things of one arm's vectors:
  * the path: bench's reals are `emb_image` rows and its fakes are fresh embeds of saved PNGs, so
    the reals' own PNGs (scratchpad/pathctl_<bench>, arm "real") re-embedded the fakes' way give
    the cosine to their stored vector and the mean shift the path alone makes;
  * the pref axis: on sprites projecting it out took the critic to chance (§ 14jx);
  * how many principal directions the critic needs;
  * which phrases the fakes match more than the reals (each phrase's text vector as a scorer).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python probes/scene_critic.py \
        scratchpad/iris_palsample/s128_k2_tmu1 pal
"""
import os
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")
WORDS = ["pixel art", "detailed pixel art", "simple pixel art", "flat vector illustration", "clean digital illustration",
         "dithering", "noisy image", "grainy texture", "speckled noise", "blurry image", "sharp details",
         "high contrast", "low contrast", "washed out colors", "dark moody scene", "bright colorful scene",
         "saturated colors", "muted colors", "3d render", "photograph", "painting", "anime style", "cartoon",
         "video game screenshot", "retro game sprite", "isometric pixel art", "landscape", "interior room",
         "character portrait", "text and user interface", "empty background", "busy cluttered scene",
         "symmetrical composition", "lots of small details", "large flat areas of colour", "gradient sky",
         "outlines", "no outlines", "amateur drawing", "professional artwork", "masterpiece"]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def project_out(A, w):
    w = w / np.linalg.norm(w)
    return A - np.outer(A @ w, w)


def probe(A, lab, k=None):
    """bench.py's critic (balanced logistic, five folds), optionally on the top k components."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
    m = make_pipeline(PCA(k), m) if k else m
    s = cross_val_predict(m, A, lab, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    return roc_auc_score(lab, s)


def phrases(A, lab, T, words):
    """(AUC, phrase) by distance from 0.5: > 0.5 means the fakes match the phrase more."""
    from sklearn.metrics import roc_auc_score
    return sorted(((roc_auc_score(lab, A @ t), w) for w, t in zip(words, T)), key=lambda x: -abs(x[0] - 0.5))


def main(d, arm):
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import roc_auc_score

    from pad import db, embed, pref
    c = np.load(f"{BENCH}/bench_cache.npz")
    F, R = np.load(f"{d}/vecs.npz")[arm].astype(np.float32), c["sv"]
    A, lab = np.concatenate([F, R]), np.r_[np.ones(len(F)), np.zeros(len(R))]
    ctl = f"scratchpad/pathctl_{os.path.basename(BENCH)}/vecs.npz"
    if os.path.exists(ctl):  # "real" is real_ids order, which is c["R"]'s
        P, Rr, Fu = unit(np.load(ctl)["real"]), unit(c["R"]), unit(F)
        shift = lambda X: np.linalg.norm(X.mean(0) - Rr.mean(0))
        dp, df = P.mean(0) - Rr.mean(0), Fu.mean(0) - Rr.mean(0)
        print(f"path: cos to own stored vector p50 {np.median((P * Rr).sum(1)):.4f} min {(P * Rr).sum(1).min():.4f};"
              f" mean shift {shift(P):.4f} against the arm's {shift(Fu):.4f},"
              f" cos between {dp @ df / np.linalg.norm(dp) / np.linalg.norm(df):.3f}")
    X, y, _, _ = pref.data(db.connect())
    r = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[:, -F.shape[1]:], y, sample_weight=pref.weights(y))
    print(f"pref: fake p50 {np.median(r.predict(F)):.2f} real {np.median(r.predict(R)):.2f},"
          f" alone AUC {roc_auc_score(lab, A @ r.coef_):.3f}; critic {probe(A, lab):.3f},"
          f" pref projected out {probe(project_out(A, r.coef_), lab):.3f}")
    print("critic on the top k PCs: " + "  ".join(f"{k}: {probe(A, lab, k):.3f}" for k in (1, 2, 4, 8, 16, 32, 64)))
    for auc, w in phrases(unit(A), lab, embed.query_text(WORDS), WORDS):
        print(f"{auc:.3f}  {w}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
