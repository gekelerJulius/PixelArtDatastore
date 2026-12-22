# Where does the chain's gap live: busy windows or all of them? (2026-11-23, part 23.) The sheet shows simple scenes
# drawn plausibly and busy ones (forest, desk) in fragments, while the judges average over all 256 bench windows. This
# splits the windows into thirds by the real window's same-colour region count and reads a held-out linear critic per
# third on each judge's per-window features (the c2st of pad.gen.judges, folds by scene), for each eval dir given.
#   .venv/bin/python probes/palette/busy_split.py NAME=EVAL_DIR[,EVAL_DIR...] ...
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")


def sizes(im):
    """the pixel sizes of one (h, w, 3) uint8 window's 4-connected same-colour regions"""
    from scipy import ndimage
    flat = im[..., 0].astype(np.int64) << 16 | im[..., 1].astype(np.int64) << 8 | im[..., 2]
    return np.concatenate([np.bincount(ndimage.label(flat == c)[0].ravel())[1:] for c in np.unique(flat)])


def regions(im):
    return len(sizes(im))


def size_mix(ims, third):
    """per third: the mean count a window of regions of 1, 2-4, 5-16 and 17+ pixels (are extra regions specks?)"""
    h = np.array([np.histogram(sizes(a), [1, 2, 5, 17, 1 << 30])[0] for a in ims]).reshape(-1, len(third), 4).mean(0)
    return " / ".join(",".join(f"{v:.0f}" for v in h[third == k].mean(0)) for k in range(3))


def main(arms):
    from sklearn.metrics import roc_auc_score
    from pad.gen import judges as J, reward
    dj = J.Judges.__new__(J.Judges)  # only its DINO features (dino_fd32's), not the whole suite
    dj.f, dj.dev = reward.Feats("cpu"), "cpu"
    feats = {"dino": lambda ims: dj._dino(ims), "struct": lambda ims: np.stack([J.structure_feats(a) for a in ims]),
             "stroke": lambda ims: np.stack([J.stroke_feats(a) for a in ims])}
    reals = None
    for arm in arms:
        name, dirs = arm.split("=")
        draws = []
        for d in dirs.split(","):
            p = pickle.load(open(f"{d}/draws.pkl", "rb"))
            draws += [np.asarray(a)[..., :3] for a in p["draw"]]
            if reals is None:
                reals = [np.asarray(a)[..., :3] for a in p["real"]]
                n = np.array([regions(a) for a in reals])
                third = np.searchsorted(np.quantile(n, [1 / 3, 2 / 3]), n, side="right")
                print("real regions a window by third: " + " / ".join(
                    f"{n[third == k].min()}-{n[third == k].max()} (median {np.median(n[third == k]):.0f})" for k in range(3)))
                RF = {k: f(reals) for k, f in feats.items()}
                print("real regions of 1,2-4,5-16,17+ px by third: " + size_mix(reals, third), flush=True)
        k_draw = len(draws) // len(reals)
        t = np.r_[np.tile(third, k_draw), third]
        lab = np.r_[np.ones(len(draws)), np.zeros(len(reals))]
        grp = np.r_[np.tile(np.arange(len(reals)), k_draw), np.arange(len(reals))]
        dn = np.array([regions(a) for a in draws]).reshape(k_draw, -1).mean(0)
        row = [f"{name} ({k_draw} draws a window): draw regions by third " +
               " / ".join(f"{np.median(dn[third == k]):.0f}" for k in range(3)),
               "  regions of 1,2-4,5-16,17+ px by third: " + size_mix(draws, third)]
        for k, f in feats.items():
            s = J.c2st(np.r_[f(draws), RF[k]], lab, grp)
            row.append(f"  {k:6s} AUC all {roc_auc_score(lab, s):.3f}, by third (simple / mid / busy) " +
                       " / ".join(f"{roc_auc_score(lab[t == j], s[t == j]):.3f}" for j in range(3)))
        print("\n".join(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
