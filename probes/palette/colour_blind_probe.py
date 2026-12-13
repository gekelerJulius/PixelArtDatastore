# How colour-blind are the critics? Region B only assigns colours, so it is judged on critics that see them.
# This recolours the 256 real bench windows (layout kept, colours changed) and reads how far each critic moves
# against the same reals: DINOv3 and CLIP FD in 32 PCs (l4_ar.Clip, the evals' construction), their linear-probe
# AUCs, and the pixel statistics' gap. A chain dump's draws are the scale: what the critics read on today's errors.
# usage: colour_blind_probe.py draws_*.pkl   (CPU; the dump's 'real' are the bench windows)
import pickle
import sys

import numpy as np
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv

sys.path[:0] = [".", "scratchpad"]


def recolour(im, how, rng, other=None):
    """map each distinct colour of the window to a new one, so every region keeps its shape"""
    flat = im.reshape(-1, 3)
    u, inv = np.unique(flat, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    f = u.astype(np.float64) / 255
    if how == "perm":  # swap colours between regions: B's worst case, a right palette on the wrong regions
        new = f[rng.permutation(len(u))]
    elif how == "lumrank":  # another window's palette, matched by luminance rank: right values, wrong hues
        lum = lambda c: c @ [0.299, 0.587, 0.114]
        o = np.unique(other.reshape(-1, 3), axis=0).astype(np.float64) / 255
        o = o[np.argsort(lum(o))]
        rank = np.argsort(np.argsort(lum(f))) / max(len(u) - 1, 1)
        new = o[np.round(rank * (len(o) - 1)).astype(int)]
    elif how in ("hue", "jitter"):  # hue turned by 60-300 degrees, or a light jitter like the SSL augmentations
        h = rgb_to_hsv(f)
        if how == "hue":
            h[:, 0] = (h[:, 0] + rng.uniform(1 / 6, 5 / 6)) % 1
        else:
            h[:, 0] = (h[:, 0] + rng.uniform(-0.05, 0.05)) % 1
            h[:, 1] = np.clip(h[:, 1] * rng.uniform(0.7, 1.3), 0, 1)
            h[:, 2] = np.clip(h[:, 2] * rng.uniform(0.85, 1.15), 0, 1)
        new = hsv_to_rgb(h)
    elif how == "grey":
        new = np.repeat(f @ [[0.299], [0.587], [0.114]], 3, 1)
    return (new[inv] * 255).round().astype(np.uint8).reshape(im.shape)


def main():
    import l4_ar as L4
    from pad.gen.evaluate import Reference
    d = pickle.load(open(sys.argv[1], "rb"))
    reals = [np.asarray(x)[..., :3] for x in d["real"]]
    clip, ref = L4.Clip("cpu", reals), Reference(reals)
    from scipy import linalg

    def dfd(ims):  # dino_fd32 as Clip.fd builds CLIP's: the reals' 32 PCs of CLS + mean patch
        from sklearn.decomposition import PCA
        p = PCA(32, random_state=0).fit(clip.RD)
        Z, R = p.transform(clip.feats(ims, dino=True)), p.transform(clip.RD)
        c1, c2 = np.cov(Z, rowvar=False), np.cov(R, rowvar=False)
        return float(((Z.mean(0) - R.mean(0)) ** 2).sum() + np.trace(c1 + c2 - 2 * linalg.sqrtm(c1 @ c2).real))

    arms = [("chain draws (scale)", [np.asarray(x)[..., :3] for x in d["draw"]])]
    for how in ("jitter", "hue", "lumrank", "perm", "grey"):
        rng = np.random.default_rng(0)
        arms.append((how, [recolour(x, how, rng, reals[(j + 1) % len(reals)]) for j, x in enumerate(reals)]))
    print(f"{'arm':22}{'DINO FD':>9}{'CLIP FD':>9}{'DINO probe':>11}{'CLIP probe':>11}{'stat_gap':>9}  worst stats")
    for name, ims in arms:
        g = ref.gap(ims)
        cp, dp = clip.probe(ims)
        worst = ", ".join(f"{k} {v:+.2f}" for k, v in sorted(g.items(), key=lambda kv: -abs(kv[1]))[:3])
        print(f"{name:22}{dfd(ims):>9.2f}{clip.fd(ims):>9.2f}{dp:>11.3f}{cp:>11.3f}{max(abs(v) for v in g.values()):>9.2f}  {worst}",
              flush=True)


if __name__ == "__main__":
    main()
