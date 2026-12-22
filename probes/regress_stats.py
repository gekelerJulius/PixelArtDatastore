"""What changed between two student checkpoints' scene128 draws, image by image (student-recipe-review.md, the
8 h -> 15 h regression). Both arms share every job's prompt and noise, so each statistic is a paired difference
with a bootstrap interval over jobs, and a third arm (CTRL) that did not regress on pixel_ens is the same
difference run as a control. Then two learned reads: c2st.py's CNN and critic_why's logistic trained to tell the
two arms apart (a texture change the named numbers miss shows as CNN >> logistic), and which jobs regressed: each
fake's ensemble score as a percentile among its own run's reals, so two runs' critics share one scale.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/regress_stats.py BASE NEW [CTRL]
"""
import json
import pickle
import sys

import numpy as np

BENCH = "scratchpad/scene128"
# klein_vae_roundtrip.composite's keys: a draw that fills with one of them repeats the corpus's unnamed backdrop
KEYS = np.array([(255, 0, 255), (0, 255, 0), (0, 255, 255), (255, 255, 0), (255, 0, 0), (0, 0, 255), (128, 0, 255),
                 (255, 128, 0)], np.float32)
EXTRA = ["key", "flat", "sat", "mean_L"]


def extra(a):
    """key: share of pixels within 40 of a key colour. flat: share whose 3x3 neighbourhood spans <= 6 levels on
    every channel (a fill, drawn or smeared). sat: mean HSV saturation. mean_L: mean luma."""
    from scipy import ndimage
    f = a[..., :3].astype(np.float32)
    key = float((np.linalg.norm(f[:, :, None] - KEYS, axis=-1).min(-1) < 40).mean())
    span = np.max([ndimage.maximum_filter(f[..., c], 3) - ndimage.minimum_filter(f[..., c], 3) for c in range(3)], 0)
    mx, mn = f.max(-1), f.min(-1)
    sat = float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0).mean())
    return [key, float((span <= 6).mean()), sat, float((f @ [0.299, 0.587, 0.114]).mean() / 255)]


def feats(ims):
    from probes import critic_why
    return np.array([critic_why.stats(a) + extra(a) for a in ims])


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.quantile(m, [0.025, 0.975])


def pct(d):
    """Each fake's ensemble score as the share of this run's reals the critic scored as less fake."""
    z = np.load(f"{d}/scores.npz")
    s, lab = z["pixel"], z["pixel_lab"]
    r = np.sort(s[lab == 0])
    return np.searchsorted(r, s[lab == 1]) / len(r)


def main():
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from probes import c2st, critic_why
    dirs = sys.argv[1:]
    ims = {d: list(np.load(f"{d}/samples.npz", allow_pickle=True)["student"]) for d in dirs}
    want = json.load(open(f"{BENCH}/real_ids.json"))
    by = {i: a for i, a, _ in pickle.load(open(f"{BENCH}/data.pkl", "rb"))}
    real = [by[i] for i in want]
    names = critic_why.STATS + EXTRA
    F = {d: feats(v) for d, v in ims.items()}
    R = feats(real)
    base, new = dirs[:2]
    print(f"{'stat':12s} {'reals':>8s} {'base':>8s} {'new - base [95%]':>30s}" + (f" {'ctrl - base [95%]':>30s}" if len(dirs) > 2 else ""))
    for k, nm in enumerate(names):
        line = f"{nm:12s} {np.median(R[:, k]):8.4f} {np.median(F[base][:, k]):8.4f}"
        for d in dirs[1:][::-1][::-1]:
            m, lo, hi = boot(F[d][:, k] - F[base][:, k])
            line += f"   {m:+9.4f} [{lo:+.4f}, {hi:+.4f}]"
        print(line, flush=True)

    # learned: base vs new, the two draws of one job always in one fold (c2st.auc folds by image, so pair by seed)
    lab = np.r_[np.zeros(len(ims[base])), np.ones(len(ims[new]))]
    X = np.r_[F[base], F[new]]
    grp = np.r_[np.arange(len(ims[base])), np.arange(len(ims[new]))]
    fold = np.random.default_rng(0).permutation(len(ims[base]))[grp] % 5
    s = np.zeros(len(lab))
    for f in range(5):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[fold != f], lab[fold != f])
        s[fold == f] = m.decision_function(X[fold == f])
    print(f"named-stat logistic, new vs base: AUC {roc_auc_score(lab, s):.3f}")
    print("  per stat AUC (> 0.5: new has more):", {nm: round(float(roc_auc_score(lab, X[:, k])), 3) for k, nm in enumerate(names)})
    cnn = [c2st.auc(ims[new], ims[base], seed=k)[0] for k in range(3)]
    print(f"c2st CNN, new vs base (unpaired folds), 3 seeds: {np.round(cnn, 3)}", flush=True)

    # which jobs regressed
    p = {d: pct(d) for d in dirs}
    dj = p[new] - p[base]
    print(f"fake percentile among reals: base {p[base].mean():.3f}, new {p[new].mean():.3f}; d {boot(dj)}")
    caps = json.load(open(f"{BENCH}/prompts.json"))
    side = np.array([np.sqrt(h * w) for _, h, w in caps])
    attrs = {"side": side, "cap_len": np.array([len(c) for c, _, _ in caps]),
             "real_log_colours": R[:, 1], "real_key": R[:, names.index("key")], "real_flat": R[:, names.index("flat")]}
    attrs.update({f"d_{nm}": F[new][:, k] - F[base][:, k] for k, nm in enumerate(names)})
    for nm, v in attrs.items():
        rho, pv = spearmanr(v, dj)
        print(f"  rho(d_pct, {nm:16s}) = {rho:+.3f}  p {pv:.3g}")
    worst = np.argsort(-dj)[:8]
    print("most regressed jobs:", [(int(j), round(float(dj[j]), 2)) for j in worst])
    critic_why.sheet([ims[base][j] for j in worst], f"{new}/regressed_vs_base_before.png")
    critic_why.sheet([ims[new][j] for j in worst], f"{new}/regressed_vs_base_after.png")
    np.savez(f"{new}/regress.npz", dj=dj, **{f"F_{k}": v for k, v in enumerate(F.values())}, R=R)


if __name__ == "__main__":
    main()
