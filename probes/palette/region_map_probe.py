# Is the A+B images' probe tell in A's structure or in B's colouring of it? (2026-11-21) A's suite reads clip_probe
# 0.91 and dino_probe 0.97 on A+B draws, yet a CNN critic on A's link maps reads 0.52 (link_critic_read.py). Here each
# region (component of the links, B's regions) of drawn and real links is painted one random colour, the same colour
# for the same label in both, and the suite's own probes (l4_ar.Clip, logistic, 5 folds) read drawn maps against real
# ones. High: A's structure carries the tell the image probes see. Near the real-vs-real control: the tell is B's
# painting of A's links, which B trained on A's drawn links (partial redraw) targets.
# usage: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD:$PWD/scratchpad CUDA_VISIBLE_DEVICES= .venv/bin/python \
#        probes/palette/region_map_probe.py scratchpad/linksrp3/links_45852_sq.npz [...]
import os
import sys

import numpy as np
import torch

sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
from link_critic_read import inside  # noqa: E402
from links_reg import labels  # noqa: E402


# TILE=t: the whole 64 px canvas, its t px tiles shuffled by one permutation a window, the same for drawn and real
# (TILE=64 is the uncropped baseline). A tell that survives small tiles is local; one that dies is in the layout.
TILE = int(os.environ.get("TILE", "0"))


def maps(lk, ins, pal):
    lab = labels(lk, ins).numpy()
    out = pal[lab]
    out[~ins.numpy()] = 0
    if not TILE:
        return [o[np.ix_(m.any(1), m.any(0))] for o, m in zip(out, ins.numpy())]
    g = 64 // TILE
    t = out.reshape(len(out), g, TILE, g, TILE, 3).transpose(0, 1, 3, 2, 4, 5).reshape(len(out), g * g, TILE, TILE, 3)
    t = np.stack([w[np.random.default_rng(i).permutation(g * g)] for i, w in enumerate(t)])
    return list(t.reshape(len(out), g, g, TILE, TILE, 3).transpose(0, 1, 3, 2, 4, 5).reshape(out.shape))


def which(path, R, D, z, v, ins):
    """WHICH=1: which windows does the DINO probe flag? Out-of-fold scores of the drawn maps against the window's real
    region count and log(drawn / real regions), and a sheet of the 8 most and least flagged (drawn above real)."""
    from PIL import Image
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from l4_ar import Clip
    c = Clip("cpu", R[:64])  # its PCA needs 32 reals
    x = np.concatenate([c.feats(R, dino=True), c.feats(D, dino=True)])
    n = len(R)
    y, g = np.r_[np.zeros(n), np.ones(n)], np.r_[np.arange(n), np.arange(n)]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced")),
                          x, y, groups=g, cv=GroupKFold(5), method="decision_function")
    nr = lambda lk: torch.tensor([len(np.unique(lab[m])) for lab, m in zip(labels(lk, ins).numpy(), ins.numpy())]).float()
    rr, rd = nr(torch.from_numpy(z["real"]) & v), nr(torch.from_numpy(z["drawn"]) & v)
    s = p[n:] - p[:n]  # drawn's score over its own real's: the window's content cancels
    print(f"{path}: drawn-minus-real probe score per window, Spearman with real regions "
          f"{spearmanr(s, rr).statistic:+.3f}, with log(drawn / real regions) {spearmanr(s, (rd / rr).log()).statistic:+.3f}, "
          f"with |log ratio| {spearmanr(s, (rd / rr).log().abs()).statistic:+.3f}, with window size "
          f"{spearmanr(s, ins.flatten(1).sum(1)).statistic:+.3f}", flush=True)
    o = np.argsort(-s)
    for name, idx in (("most", o[:8]), ("least", o[-8:])):
        pad = lambda a: np.pad(a, ((0, 66 - a.shape[0]), (0, 66 - a.shape[1]), (0, 0)), constant_values=255)
        sheet = np.concatenate([np.concatenate([pad(D[i]) for i in idx], 1), np.concatenate([pad(R[i]) for i in idx], 1)])
        f = f"scratchpad/linkcrit/{name}_flagged.png"
        Image.fromarray(sheet).resize((sheet.shape[1] * 4, sheet.shape[0] * 4), Image.NEAREST).save(f)
        print(f"  {name} flagged windows {idx.tolist()}: real regions {rr[idx].mean():.0f}, drawn {rd[idx].mean():.0f}; sheet {f}")


def main():
    sys.path[:0] = ["scratchpad"]  # link_critic_read put probes/palette first, whose l4_ar / g10e_flow are the old 128 px ones
    from l4_ar import Clip
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    pal = np.random.default_rng(0).integers(0, 256, (64 * 64, 3), dtype=np.uint8)
    for path in sys.argv[1:]:
        z = np.load(path)
        v = torch.from_numpy(z["valid"])
        ins = inside(v)
        R = maps(torch.from_numpy(z["real"]) & v, ins, pal)
        D = maps(torch.from_numpy(z["drawn"]) & v, ins, pal)
        if os.environ.get("WHICH"):
            which(path, R, D, z, v, ins)
            continue
        h = len(R) // 2
        c = Clip("cpu", R[:h])
        cr, dr = c.probe(R[h:])
        c = Clip("cpu", R)
        cp, dp = c.probe(D)
        print(f"{path}: {len(R)} windows, region maps in random colours; drawn vs real clip_probe {cp:.3f} dino_probe "
              f"{dp:.3f}; real vs real ({h} a side) clip_probe {cr:.3f} dino_probe {dr:.3f}", flush=True)


if __name__ == "__main__":
    main()
