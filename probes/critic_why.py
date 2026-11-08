"""What does the pixel critic read? c2st.py's CNN separates fakes from their matched reals
at 0.60-0.67 and says nothing about why. Lopez-Paz & Oquab (ICLR 2017, arXiv 1610.06545)
recommend reading a C2ST's surest calls, so this does that and two things more:
  * a C2ST on a handful of named per-image statistics alone (logistic, same folds as
    the CNN): if it reaches the CNN's AUC, the gap is in those statistics and a sampler
    or projection fix can target one; if it sits near 0.5, the CNN reads something
    texture-level that no listed number holds;
  * each statistic's own AUC (> 0.5: fakes have more of it) and its Spearman with the
    CNN's per-image score, so the one the critic leans on stands out;
  * a sheet of the 8 surest fakes and 8 surest reals, at 4x, for the eye.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/critic_why.py \
        scratchpad/iris_palsample/ncol_prompt/samples.npz pal

Reals are scratchpad/matched's (or BENCH's) real_ids, in prompt order.
"""
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/matched")
DATA = f"{BENCH}/data.pkl" if "BENCH" in os.environ else "scratchpad/iris_caption/data.pkl"
STATS = ["dither", "log_colours", "soft", "edge", "isolated", "run_px", "Lrange", "chroma", "pal_gap", "hf"]


def stats(a):
    """Named numbers of a native RGB array; alpha is dropped because the bench's reals and
    fakes are both composited RGB here."""
    import torch

    from probes.iris_caption import style
    from probes.pixcolor import oklab
    a = a[..., :3]
    dith, n, soft, edge = style(a)
    lab = oklab(torch.from_numpy(a.astype(np.float32) / 127.5 - 1)).numpy()
    q = a.astype(np.int32) @ np.array([65536, 256, 1])
    p = np.pad(q, 1, mode="edge")
    # a pixel unlike all four neighbours: the speckle that DDO's CFG 1 samples grew
    iso = ((q != p[:-2, 1:-1]) & (q != p[2:, 1:-1]) & (q != p[1:-1, :-2]) & (q != p[1:-1, 2:])).mean()
    runs = (q.shape[1] * q.shape[0]) / max(1, (np.diff(q, axis=1) != 0).sum() + q.shape[0])
    uniq = np.unique(lab.reshape(-1, 3), axis=0)
    if len(uniq) > 1:  # palette spacing: median distance from each colour to its nearest other
        # a tree, not the pairwise matrix: an unquantised student sample has 142,747 colours (228 GiB of matrix)
        from scipy.spatial import cKDTree
        gap = float(np.median(cKDTree(uniq).query(uniq, k=2)[0][:, 1]))
    else:
        gap = 0.0
    L = lab[..., 0]
    f = np.abs(np.fft.fftshift(np.fft.fft2(L - L.mean()))) ** 2
    h, w = L.shape
    yy, xx = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    r = np.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2)
    hf = float(f[r > 0.5].sum() / max(f.sum(), 1e-9))  # luminance energy above half Nyquist (Ricker et al. 2022)
    return [dith, np.log(n), soft, edge, iso, runs, float(np.ptp(L)), float(np.linalg.norm(lab[..., 1:], axis=-1).mean()),
            gap, hf]


def sheet(imgs, path):
    from PIL import Image
    tiles = [Image.fromarray(a[..., :3].astype(np.uint8)).resize((a.shape[1] * 2, a.shape[0] * 2), Image.NEAREST)
             for a in imgs]
    W, H = sum(t.width for t in tiles) + 4 * len(tiles), max(t.height for t in tiles)
    out = Image.new("RGB", (W, H), (40, 40, 40))
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width + 4
    out.save(path)


def main():
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from pad import util
    from probes import c2st
    path, arm = sys.argv[1], sys.argv[2]
    fake = list(np.load(path, allow_pickle=True)[arm])
    want = json.load(open(f"{BENCH}/real_ids.json"))
    with open(DATA, "rb") as fh:
        d = {i: a for i, a, _ in pickle.load(fh)}
    real = [d[i] for i in want]
    cnn, score, lab = c2st.auc(fake, real)
    X = np.array([stats(a) for a in fake + real])
    s = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), X, lab,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    lo, hi = util.boot(roc_auc_score, lab, s)
    print(f"{arm}: CNN AUC {cnn:.3f}   named-stats logistic AUC {roc_auc_score(lab, s):.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"{'stat':12s} {'fake p50':>9s} {'real p50':>9s} {'AUC':>6s}  rho(CNN score)")
    nf = len(fake)
    for k, name in enumerate(STATS):
        a = roc_auc_score(lab, X[:, k])
        print(f"{name:12s} {np.median(X[:nf, k]):9.4f} {np.median(X[nf:, k]):9.4f} {a:6.3f}  {spearmanr(X[:, k], score)[0]:+.2f}")
    out = os.path.dirname(path)
    np.savez(f"{out}/critic_why_{arm}.npz", X=X, score=score, lab=lab, stats=STATS)  # for splits by canvas or prompt
    sheet([fake[i] for i in np.argsort(-score[:nf])[:8]], f"{out}/critic_surest_fake_{arm}.png")
    sheet([real[i] for i in np.argsort(score[nf:])[:8]], f"{out}/critic_surest_real_{arm}.png")
    sheet([real[i] for i in np.argsort(-score[nf:])[:8]], f"{out}/critic_fakest_real_{arm}.png")
    print(f"sheets in {out}/critic_*_{arm}.png", flush=True)


if __name__ == "__main__":
    main()
