"""Classifier two-sample test: how easily does a small CNN tell generated native
pixel art from real gated art? Held-out AUC 0.5 is indistinguishable, 1.0 is
trivially fake. The pref ridge and medium P read SigLIP2's view of a whole image;
this reads raw native pixels, where softness, missing dither and stray colours live.

    python probes/c2st.py scratchpad/iris_palsample/dith16/samples.npz pal dith
    python probes/c2st.py --siglip scratchpad/iris_palsample/dith16/vecs.npz pal dith

Real side: random gated pref >= 4 images from iris_caption's data.pkl. Crops are
32 x 32 native pixels, folds are split by image so no image is on both sides of a
fold. Small and CPU-sized on purpose - a stronger critic would sit at 1.0 for every
arm and rank nothing.
"""
import json
import os
import pickle
import random
import sys

import numpy as np

DATA = os.environ.get("C2ST_DATA", "scratchpad/iris_caption/data.pkl")  # bench256 brings its own reals
# a json list of image ids for the real side: the held-out images whose captions
# prompted the fakes, so content and canvas size match and only the drawing differs
REAL = os.environ.get("C2ST_REAL")
CROP, PER, FOLDS, EPOCHS, MINCOL = 32, 8, 5, 6, 4


def crops(imgs, rng):
    out, owner = [], []
    for i, a in enumerate(imgs):
        h, w = a.shape[:2]
        if h < CROP or w < CROP:
            continue
        got = 0
        for _ in range(4 * PER):
            if got == PER:
                break
            y, x = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
            c = a[y:y + CROP, x:x + CROP]
            # a flat crop is background, and backgrounds are content: the first critic
            # ranked flat white (one prompt's backdrop) surest fake and chroma-key green
            # surest real, which says nothing about how either side draws
            if len(np.unique(c.reshape(-1, c.shape[-1]), axis=0)) < MINCOL:
                continue
            got += 1
            k = rng.integers(4)  # the medium's own augmentations: right angles and a flip
            c = np.rot90(c, k)
            out.append(c[:, ::-1] if rng.integers(2) else c)
            owner.append(i)
    return np.stack(out).astype(np.float32) / 127.5 - 1, np.array(owner)


def net():
    from torch import nn
    return nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                         nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                         nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(64, 1))


def auc(fake, real, seed=0):
    """Per-image held-out AUC over FOLDS folds; returns (auc, per-image scores, labels)."""
    import torch
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Xf, of = crops(fake, rng)
    Xr, orr = crops(real, rng)
    X = torch.from_numpy(np.concatenate([Xf, Xr])).permute(0, 3, 1, 2).contiguous()
    y = torch.cat([torch.ones(len(Xf)), torch.zeros(len(Xr))])
    owner = np.concatenate([of, orr + len(fake)])
    fold = rng.permutation(len(fake) + len(real)) % FOLDS
    score = np.zeros(len(fake) + len(real))
    for f in range(FOLDS):
        tr = torch.from_numpy(fold[owner] != f)
        m = net()
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
        # classes are balanced by weight, since the real side is the larger pool
        pw = (y[tr] == 0).sum() / (y[tr] == 1).sum().clamp(min=1)
        Xt, yt = X[tr], y[tr]
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(Xt)).split(128):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(m(Xt[idx])[:, 0], yt[idx], pos_weight=pw)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            te = ~tr.numpy()
            s = m(X[te])[:, 0].numpy()
        for o in np.unique(owner[te]):
            score[o] = s[owner[te] == o].mean()
    lab = np.r_[np.ones(len(fake)), np.zeros(len(real))]
    return roc_auc_score(lab, score), score, lab


def reals(d, n):
    """The same reals for every arm: REAL's ids, else 4n drawn with a fixed seed."""
    if REAL:
        with open(REAL) as fh:
            want = set(json.load(fh))
        return [r for r in d if r[0] in want]
    return random.Random(0).sample(d, 4 * n)


def siglip(path, arms, d):
    """The same test in SigLIP2's space: a logistic probe on the stored image vectors
    of the same reals against the fakes' vectors from iris_palsample.score. It reads
    what medium P and pref read, so a pass here is the whole-image half of the bar."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from pad import db, dupes, util
    z = np.load(path)
    conn = db.connect()
    for arm in arms:
        fake = z[arm].astype(np.float32)
        want = [i for i, _, _ in reals(d, len(fake))]
        _, V = dupes.vectors(conn, device="cpu", where=f"image_id IN ({','.join(map(str, want))})")
        real = V.float().numpy()
        X, lab = np.concatenate([fake, real]), np.r_[np.ones(len(fake)), np.zeros(len(real))]
        s = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, lab,
                              cv=StratifiedKFold(FOLDS, shuffle=True, random_state=0), method="decision_function")
        lo, hi = util.boot(roc_auc_score, lab, s)
        print(f"{arm:8s} siglip n={len(fake)} vs {len(real)} real  AUC {roc_auc_score(lab, s):.3f} [{lo:.3f}, {hi:.3f}]",
              flush=True)


def main():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    from pad import util
    with open(DATA, "rb") as fh:
        d = pickle.load(fh)
    if sys.argv[1] == "--siglip":
        return siglip(sys.argv[2], sys.argv[3:], d)
    z = np.load(sys.argv[1], allow_pickle=True)
    for arm in sys.argv[2:]:
        fake = list(z[arm])
        real = [a for _, a, _ in reals(d, len(fake))]
        a, s, lab = auc(fake, real)
        from sklearn.metrics import roc_auc_score
        lo, hi = util.boot(roc_auc_score, lab, s)
        print(f"{arm:8s} n={len(fake)} vs {len(real)} real  AUC {a:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)


if __name__ == "__main__":
    main()
