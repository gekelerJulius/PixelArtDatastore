# Is the draws' flatness what the DINO / CLIP probes see? Real held-out windows with a share p of their row colour
# changes deleted (the left run carried on to the next real change), probed against the untouched reals with the suite's
# probe (l4_ar.Clip), beside the model's own whole draws. Folds split by scene: a window and its flattened twin share one.
#   CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/flat_probe.py scratchpad/s64r9G/prefix_ema_66400_t1_c0.pkl
import pickle, sys
import numpy as np

sys.path[:0] = [".", "scratchpad"]
import tok as T
from l4_ar import Clip, OUTT


def flatten(m, p, rng):
    m = m.copy()
    for y in range(m.shape[0]):
        for x in range(1, m.shape[1]):
            if m[y, x] != OUTT and m[y, x - 1] != OUTT and m[y, x] != m[y, x - 1] and rng.random() < p:
                k = x
                r = m[y, x]  # the run being swallowed, in the real map: stop where it ends
                while k < m.shape[1] and m[y, k] == r:
                    m[y, k] = m[y, x - 1]; k += 1
    return m


def changes(ms):
    return np.mean([((m[:, 1:] != m[:, :-1]) & (m[:, 1:] != OUTT) & (m[:, :-1] != OUTT)).sum() for m in ms])


def probe(c, R, G):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    out = []
    for dino in (False, True):
        x = np.concatenate([c.feats(R, dino=dino), c.feats(G, dino=dino)])
        y, g = np.r_[np.zeros(len(R)), np.ones(len(G))], np.r_[np.arange(len(R)), np.arange(len(G))]
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")),
                              x, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
        out.append(roc_auc_score(y, p))
    return out


d = pickle.load(open(sys.argv[1], "rb"))
rgb = lambda m, pv: (T.to_rgb(pv[:, 1:].astype(np.float32)[np.where(m == OUTT, 0, m)])[np.ix_((m != OUTT).any(1), (m != OUTT).any(0))])
real = d["real"]
c = Clip("cpu", [rgb(m, v) for m, v in zip(real, d["pv"])])
R = [rgb(m, v) for m, v in zip(real, d["pv"])]
rng = np.random.default_rng(0)
for name, ms in [("whole draws", d["whole"])] + [(f"reals, p {p}", [flatten(m, p, rng) for m in real]) for p in map(float, sys.argv[2:] or ["0.15", "0.3"])]:
    cp, dp = probe(c, R, [rgb(m, v) for m, v in zip(ms, d["pv"])])
    print(f"{name:14s} row changes {changes(ms) / changes(real):.3f} of the reals'  clip_probe {cp:.3f}  dino_probe {dp:.3f}", flush=True)
