"""Is a native-pixel critic aimed at SigLIP's gap? (owner, 2026-10-30: a live discriminator on the pixels that
adapts to speckle). reward_pick.py's resample test with c2st's CNN in place of a frozen encoder's head: on W's 4 seeds
of drawn128, a critic trained on native 32 px crops (realctl's reals against the other folds' fakes) picks the
least-fake seed per prompt, and the pick's SigLIP C2ST is set beside the single seeds (mean 0.820), DINOv2-B's
pick (0.794) and SigLIP's own (0.754). A pick near the single seeds says training against this critic buys pixel
stats SigLIP does not read, the way pix_adv's runs paid SigLIP in speckle.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/pixel_pick.py

2026-10-30: c2st.net on 32 px crops picks 0.821 (rho +0.003 to SigLIP's head within fakes); NET=deep CROP=64, a
critic over nearly the whole sprite, picks 0.800 (rho -0.009), at the bottom edge of the single seeds' 0.805-0.830.
A pixel critic is orthogonal to SigLIP's ranking at either receptive field, so it cannot be the critic that closes
SigLIP's gap; its job in a joint run is the speckle SigLIP's gradient asks for (past-ddo.md, "pixel critic's gate").
"""
import os

import numpy as np

from probes.reward_pick import ARM, N, O

# c2st.net's receptive field is ~18 px, a bag of local textures; NET=deep sees the whole crop (5 stride-2 stages)
NET, CROP = os.environ.get("NET", "c2st"), int(os.environ.get("CROP", "32"))


def deep():
    from torch import nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
                             nn.Conv2d(o, o, 3, stride=2, padding=1), nn.GELU())
    return nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 96), blk(96, 128), blk(128, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1))


def scores(fakes, reals, seed=0):
    """Per-fake logit (higher = faker) from a critic that never saw that fake's prompt; folds split by prompt."""
    import torch
    import torch.nn.functional as F

    from probes import c2st
    c2st.CROP = CROP
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Xf, of = c2st.crops(fakes, rng)
    Xr, _ = c2st.crops(reals, rng)
    Xf, Xr = (torch.from_numpy(a).permute(0, 3, 1, 2).contiguous() for a in (Xf, Xr))
    out = np.full(len(fakes), np.nan)
    for k in range(4):
        te = (of % N) % 4 == k
        X = torch.cat([Xf[torch.from_numpy(~te)], Xr])
        y = torch.cat([torch.ones(int((~te).sum())), torch.zeros(len(Xr))])
        m = deep() if NET == "deep" else c2st.net()
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
        pw = (y == 0).sum() / (y == 1).sum()
        for _ in range(c2st.EPOCHS):
            for idx in torch.randperm(len(X)).split(128):
                loss = F.binary_cross_entropy_with_logits(m(X[idx])[:, 0], y[idx], pos_weight=pw)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            s = m(Xf[torch.from_numpy(te)])[:, 0].numpy()
        for o in np.unique(of[te]):
            out[o] = s[of[te] == o].mean()
        print(f"fold {k} done", flush=True)
    return out


def main():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    from scipy.stats import spearmanr

    from probes import reward_pick
    fakes = list(np.load(f"{O}/samples.npz", allow_pickle=True)[ARM])
    reals = list(np.load("scratchpad/matched256/realctl/samples.npz", allow_pickle=True)["ctl"])
    V = np.load(f"{O}/vecs.npz")[ARM].astype(np.float32)
    seeds = len(V) // N
    s = scores(fakes, reals)
    s = np.where(np.isnan(s), np.nanmax(s), s)  # a fake with no textured crop is never picked
    pick = s.reshape(seeds, N).argmin(0) * N + np.arange(N)
    R = np.load("scratchpad/matched256/realctl/vecs.npz")["ctl"].astype(np.float32)
    sig = np.zeros(len(V))  # SigLIP's own cross-fitted fakeness, for the within-fake agreement
    for k in range(4):
        te = (np.arange(len(V)) % N) % 4 == k
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=4000, C=0.1, class_weight="balanced").fit(
            np.r_[V[~te], R], np.r_[np.ones((~te).sum()), np.zeros(len(R))])
        sig[te] = m.decision_function(V[te])
    print(f"rho(pixel critic, siglip head) within fakes {spearmanr(s, sig)[0]:+.3f}", flush=True)
    print(f"pixel-critic pick SigLIP C2ST {reward_pick_auc(V[pick]):.4f}  (single seeds mean 0.820, DINOv2-B 0.794, "
          f"SigLIP's own 0.754)", flush=True)


def reward_pick_auc(F):
    """bench.py's SigLIP C2ST, as reward_pick.main computes it."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from probes import bench
    sv = bench.cache()["sv"]
    X, lab = np.concatenate([F, sv]), np.r_[np.ones(len(F)), np.zeros(len(sv))]
    s = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"), X, lab,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    return roc_auc_score(lab, s)


if __name__ == "__main__":
    main()
