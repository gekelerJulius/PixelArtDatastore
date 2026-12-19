# The suite's feature probes (l4_ar.Clip, logistic, folds by scene) on exit 2's dumps, which hold thousands of window
# pairs where the eval has 128: how much of the probe gap did each round's tilt close? (08-the-head-s-view.md)
# flat_probe's probe, copied: flat_probe runs on import.
#   ./gpu-job.sh dprobe env -u PYTHONPATH .venv/bin/python probes/palette/dump_probe.py 2048 scratchpad/s64r9D2 scratchpad/s64r9D3
import os, pickle, sys
import numpy as np

sys.path[:0] = [".", "scratchpad"]
import tok as T
from l4_ar import Clip, OUTT


def changes(ms):  # flat_probe's; it runs on import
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


TILE = int(os.environ.get("TILE", "0"))  # shuffle t px tiles, the same way in a real and its draw: is the tell local?


def shuffle(m, rng):
    g = m.shape[0] // TILE
    t = m.reshape(g, TILE, g, TILE).transpose(0, 2, 1, 3).reshape(g * g, TILE, TILE)[rng.permutation(g * g)]
    return t.reshape(g, g, TILE, TILE).transpose(0, 2, 1, 3).reshape(m.shape)


rgb = lambda m, pv: T.to_rgb(pv.astype(np.float32)[np.where(m == OUTT, 0, m)])[np.ix_((m != OUTT).any(1), (m != OUTT).any(0))]
if __name__ == "__main__":
    n = int(sys.argv[1])
    for path in sys.argv[2:]:
        d = pickle.load(open(f"{path}/dump_train_66400.pkl", "rb"))
        real, own, pv = d["real"][:n], d["own"][:n], d["pv"][:n]
        if TILE:
            real = [shuffle(np.asarray(m), np.random.default_rng(i)) for i, m in enumerate(real)]
            own = [shuffle(np.asarray(m), np.random.default_rng(i)) for i, m in enumerate(own)]
        R, G = [rgb(m, v) for m, v in zip(real, pv)], [rgb(m, v) for m, v in zip(own, pv)]
        cp, dp = probe(Clip("cuda", R), R, G)
        print(f"{path}: tile {TILE}, {len(R)} pairs, row changes {changes(own) / changes(real):.3f} of the reals', clip_probe {cp:.3f}, dino_probe {dp:.3f}", flush=True)
