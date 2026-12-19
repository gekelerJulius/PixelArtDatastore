"""Does excluding edge-transition pixels recover a crisper palette from a blurred image?
Real held-out images, blurred sigma 0.9 in Oklab (the generator's softness stand-in);
fit 16 colours from all pixels vs from low-gradient interiors; score against the true palette."""
import pickle

import numpy as np
import torch

import probes.iris_palsample as ip
from probes.pix_render import blur

with open("scratchpad/iris_caption/data.pkl", "rb") as fh:
    d = pickle.load(fh)[::20][:200]
res = {k: [] for k in ("all", "interior", "int+resid", "medoid")}
for _, a, _ in d:
    rgb = torch.from_numpy(a[..., :3].astype(np.float32) / 127.5 - 1)
    lab = ip.oklab(rgb)                                       # (h, w, 3)
    true = torch.unique(lab.reshape(-1, 3), dim=0)
    if len(true) < 4 or len(true) > 64:
        continue
    soft = blur(lab.permute(2, 0, 1)[None], [0.9])[0].permute(1, 2, 0)
    gy, gx = torch.zeros_like(soft[..., 0]), torch.zeros_like(soft[..., 0])
    gy[1:-1] = (soft[2:] - soft[:-2]).norm(dim=-1); gx[:, 1:-1] = (soft[:, 2:] - soft[:, :-2]).norm(dim=-1)
    g = (gx ** 2 + gy ** 2).sqrt().flatten()
    x = soft.reshape(-1, 3)
    keep = g <= g.quantile(0.5)
    n = min(16, len(true))
    fits = {"all": ip.kmeans(x[None], n)[0], "interior": ip.kmeans(x[keep][None], n)[0]}
    ci = ip.kmeans(x[keep][None], max(n - 4, 1))[0]
    for _ in range(n - len(ci)):  # add the edge colour furthest from what interiors already explain
        ci = torch.cat([ci, x[torch.cdist(x, ci).min(1).values.argmax()][None]])
    fits["int+resid"] = ip.lloyd(x[keep][None], ci[None])[0]
    c = fits["all"]; a = torch.cdist(x, c).argmin(1)
    fits["medoid"] = torch.stack([x[a == j].median(0).values if (a == j).any() else c[j] for j in range(n)])
    for k, c in fits.items():
        rec = torch.cdist(true, c).min(1).values.mean().item()      # true colour -> nearest fit
        spur = torch.cdist(c, true).min(1).values.mean().item()     # fit -> nearest true (invented colours)
        spread = c[:, 0].std().item() / true[:, 0].std().item()     # lightness contrast kept
        res[k].append((rec, spur, spread))
for k, v in res.items():
    v = np.array(v)
    print(f"{k:11s} n={len(v)} recover {v[:,0].mean():.4f}  invented {v[:,1].mean():.4f}  L-spread {v[:,2].mean():.3f}")
from pad import util

A, B = np.array(res["all"]), np.array(res["int+resid"])
for j, name in enumerate(("recover", "invented", "L-spread")):
    dlt = B[:, j] - A[:, j]
    lo, hi = util.boot(np.mean, dlt)
    print(f"int+resid - all {name}: {dlt.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
