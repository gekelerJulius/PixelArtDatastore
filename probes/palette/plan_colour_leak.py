"""How much colour the DINO plan codes carry (8-any-vs-raster/05): on the 128 bench scenes, each 16 px patch's code
(scratchpad/plan_k1024.npy, as l4_ar.codes) is checked two ways.
- stability: the share of patches that keep their code when the whole image is hue-rotated or greyed;
- R^2 of the patch's mean L, a, b from its code, with code means fitted on one half of the scenes, read on the other.
A colour-free plan keeps its codes under hue changes and predicts a/b barely better than the mean.
Run: taskset -c 8-19 env CUDA_VISIBLE_DEVICES= PYTHONPATH=scratchpad .venv/bin/python probes/palette/plan_colour_leak.py"""
import pickle
import numpy as np


def main():
    import torch
    from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
    from skimage.color import rgb2lab
    import g10e_flow as F
    torch.set_num_threads(12)
    data = [r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))]
    KC = torch.nn.functional.normalize(torch.from_numpy(np.load("scratchpad/plan_k1024.npy")).float(), dim=-1)
    dino = F.Dino("cpu")

    def canvas(im):  # the scene's centre window on a grey 256 canvas, as the bench crops it; inside mask per 16 px patch
        H, W = im.shape[:2]
        h, w = min(H, 256), min(W, 256)
        im = im[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w]
        c, m = np.full((256, 256, 3), 0.5, np.float32), np.zeros((256, 256), np.float32)
        y, x = (256 - h) // 2, (256 - w) // 2
        c[y:y + h, x:x + w], m[y:y + h, x:x + w] = im[..., :3] / 255, 1
        return c, m.reshape(16, 16, 16, 16).mean((1, 3)).ravel() > 0.5

    def hue(c, d):
        hsv = rgb_to_hsv(c)
        hsv[..., 0] = (hsv[..., 0] + d) % 1
        return hsv_to_rgb(hsv)

    variants = {"none": lambda c: c, "hue 60": lambda c: hue(c, 1 / 6), "hue 180": lambda c: hue(c, 0.5),
                "grey": lambda c: np.repeat(c.mean(-1, keepdims=True), 3, -1)}
    cv = [canvas(im) for im in data]
    codes = {}
    for k, f in variants.items():
        out = []
        for i in range(0, len(cv), 16):
            x = torch.from_numpy(np.stack([f(c) for c, _ in cv[i:i + 16]])).permute(0, 3, 1, 2)
            out.append((torch.nn.functional.normalize(dino(x), dim=-1) @ KC.T).argmax(-1).numpy())
        codes[k] = np.concatenate(out)
    ins = np.stack([m for _, m in cv])
    lab = np.stack([rgb2lab(c).reshape(16, 16, 16, 16, 3).mean((1, 3)).reshape(256, 3) for c, _ in cv])
    base = codes["none"][ins]
    p = np.bincount(base, minlength=1024) / len(base)
    print(f"{ins.sum()} inside patches, {len(set(base))} codes used; chance two random patches share a code {p @ p:.3f}")
    for k in variants:
        if k != "none":
            print(f"stability under {k}: {(codes[k][ins] == base).mean():.3f}")

    half = np.arange(len(cv)) < len(cv) // 2
    for k in ("none", "grey"):  # code -> colour, fitted on the first half, read on the second
        c_ = codes[k]
        for j, name in enumerate("Lab"):
            y = lab[..., j]
            fit, tst = ins & half[:, None], ins & ~half[:, None]
            s = np.bincount(c_[fit], y[fit], 1024)
            n = np.bincount(c_[fit], minlength=1024)
            mu = np.where(n > 0, s / np.maximum(n, 1), y[fit].mean())
            r2 = 1 - ((y[tst] - mu[c_[tst]]) ** 2).sum() / ((y[tst] - y[fit].mean()) ** 2).sum()
            print(f"codes from {k:4} -> {name}: held-out R^2 {r2:.3f}")


if __name__ == "__main__":
    main()
