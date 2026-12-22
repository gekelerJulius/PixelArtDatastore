"""Drawing-structure statistics: what the suite's local pixel stats miss. G10j's draws matched the reals' colours and
coarse layout and drew no lines, outlines or object parts (2026-11-13, four bench windows looked at), while the
suite's AUC said 0.65-0.75. These read the native grid by exact colour (pixel art: no tolerance) and ask about
shapes: thin strokes, strong outlines, how pixels split into same-colour shapes by size, and how much detail sits
below an 8 px block.

    python probes/structure.py DUMP.npz   (gen, real: (n, h, w, 3) uint8, from scratchpad/g10_dump.py)
"""
import sys

import numpy as np

NAMES = ("edge", "outline", "ramp", "dot", "stroke", "tiny", "small", "mid", "big", "detail")


def feats(rgb):
    """(h, w, 3) uint8 -> one row of NAMES"""
    import torch
    from scipy import ndimage
    from pad.gen.colour import oklab, SOFT
    key = (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2]
    lab = oklab(torch.from_numpy(rgb).float() / 127.5 - 1).numpy()
    dh, dv = key[:, 1:] != key[:, :-1], key[1:] != key[:-1]
    de = np.concatenate([np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1)[dh], np.linalg.norm(lab[1:] - lab[:-1], axis=-1)[dv]])
    edge = (dh.sum() + dv.sum()) / (dh.size + dv.size)
    outline = (de > 0.25).mean() if len(de) else 0.0  # a change that reads as a drawn line, not shading
    ramp = (de < SOFT).mean() if len(de) else 0.0
    # sizes and shapes of same-colour 8-connected components, pixel-weighted
    size = np.zeros(key.shape)
    stroke = np.zeros(key.shape, bool)
    for c in np.unique(key):
        lb, n = ndimage.label(key == c, np.ones((3, 3)))
        cnt = np.bincount(lb.ravel())
        size[lb > 0] = cnt[lb[lb > 0]]
        for i, sl in enumerate(ndimage.find_objects(lb), 1):
            area = (sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)
            if cnt[i] >= 6 and cnt[i] / area < 0.35 or cnt[i] >= 6 and min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) <= 2:
                stroke[lb == i] = True  # long and thin, or sparse in its box: a line or outline, not a blob
    dot = (size == 1).mean()
    tiny, small, mid, big = (((size >= lo) & (size < hi)).mean() for lo, hi in ((2, 4), (4, 32), (32, 256), (256, 1 << 30)))
    h, w = (s // 8 * 8 for s in key.shape)
    blk = key[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(h // 8, w // 8, 64)
    detail = 1 - np.mean([np.unique(b, return_counts=True)[1].max() for b in blk.reshape(-1, 64)]) / 64
    return np.array([edge, outline, ramp, dot, stroke.mean(), tiny, small, mid, big, detail], float)


def gap(real, gen):
    """median(gen) - median(real) over the reals' IQR per stat, as gen.evaluate.Reference.gap"""
    q1, q3 = np.percentile(real, [25, 75], 0)
    return dict(zip(NAMES, np.round((np.median(gen, 0) - np.median(real, 0)) / np.maximum(q3 - q1, 1e-6), 3)))


def auc(real, gen, seed=0):
    """5-fold logistic regression on the standardised stats -> held-out ROC AUC (0.5 = indistinguishable)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    x, y = np.concatenate([real, gen]), np.r_[np.zeros(len(real)), np.ones(len(gen))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), x, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)


if __name__ == "__main__":
    d = np.load(sys.argv[1])
    r, g = np.stack([feats(a) for a in d["real"]]), np.stack([feats(a) for a in d["gen"]])
    print("real median", dict(zip(NAMES, np.round(np.median(r, 0), 4))))
    print("gen  median", dict(zip(NAMES, np.round(np.median(g, 0), 4))))
    print("gap  gen-real", gap(r, g))
    print("auc  gen-real", auc(r, g))
    h = len(r) // 2
    print("ctrl real-real gap", gap(r[:h], r[h:]), "auc", auc(r[:h], r[h:]))
