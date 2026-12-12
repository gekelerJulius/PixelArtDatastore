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
from pad.gen.evaluate import STATS, pixel_stats as stats  # noqa: E402,F401  moved; bench and probes read it here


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
