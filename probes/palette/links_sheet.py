# Qualitative sheet of stage A + B on held-out windows (CPU): per window, real image | real regions | drawn regions (A, real
# count) | colours B draws on them | the same with the plan-ridge count. Regions are random colours per link component.
#   CKPT=scratchpad/links2c/at120.pt OUT=scratchpad/sheet N=16 scratchpad/sheet.sh
import os, sys
import numpy as np
import torch
from PIL import Image

sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm_diag, links_mdm3 as LM, mdm
from mdm import OUTT, used
from links_diag import draw_c, regions
from pad.gen.colour import from_oklab

N, S = int(os.environ.get("N", "16")), 4
A = LM.LinkNet().eval()
A.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["CKPT"], map_location="cpu")["ema"].items() if k.startswith("module.")})
B = mdm.Net().eval()
B.load_state_dict({k[7:]: v for k, v in torch.load("scratchpad/mdm4/stageB_30.pt", map_location="cpu")["ema"].items() if k.startswith("module.")})
z = np.load("scratchpad/plan_density_feats.npz")  # the ridge of links_count_prior.py: pooled plan features -> colour count
KC = np.load(os.environ["PLAN_K"]).astype(np.float32)
mu, sd = z["Xa"].mean(0), z["Xa"].std(0) + 1e-6
cy = z["Ba"][:, 1]
Z = (z["Xa"] - mu) / sd
w = np.linalg.solve(Z.T @ Z + 3000 * np.eye(Z.shape[1]), Z.T @ (cy - cy.mean()))


def plan_count(pl):
    out = []
    for p in pl:
        c = p.flatten().numpy(); c = c[c != mdm.PK]; v = KC[c]
        out.append(float(((np.concatenate([v.mean(0), v.std(0)]) - mu) / sd) @ w + cy.mean()))
    return torch.tensor(out).round().clamp(1, 64).long()


real_ncol = LM.ncol


def rgb(m, pv):
    lab = pv[torch.arange(len(m))[:, None, None], m.clamp(max=OUTT - 1)]
    im = ((from_oklab(lab) + 1) / 2).clamp(0, 1)
    return torch.where((m != OUTT)[..., None], im, torch.full_like(im, 0.5)).numpy()


def reg(lk, m):
    rng = np.random.default_rng(0)
    out = []
    for lab, ins in zip(regions(lk, m != OUTT, labels=True), (m != OUTT).numpy()):
        col = rng.random((lab.max() + 1, 3)); out.append(np.where(ins[..., None], col[lab], 0.5))
    return np.stack(out)


rows, n = [], 0
for m, pv, pl in mdm_diag.data()[0]:
    m, pv, pl = m.cpu()[:N - n], pv.cpu()[:N - n], pl.cpu()[:N - n]
    ins, al = m != OUTT, used(m)
    real = LM.alinks(m)
    cols = [rgb(m, pv), reg(real, m)]
    for c in (LM.ncol(m), plan_count(pl)):
        LM.ncol = lambda _m, c=c: c
        lk = LM.draw(A, m, pl, seed=3)
        if len(cols) == 2: cols.append(reg(lk, m))
        d = draw_c(B, pv, ins, al, pl, seed=3, lk=lk)
        cols.append(rgb(d, pv))
        print("count", c.tolist(), "regions", [len(r) for r in regions(lk, ins)], "real", [len(r) for r in regions(real, ins)], flush=True)
        LM.ncol = real_ncol
    rows.append(np.concatenate(cols, 2)); n += len(m)
    if n >= N: break
im = np.concatenate(rows).reshape(-1, rows[0].shape[1], rows[0].shape[2], 3)
im = np.concatenate(list(im), 0)
os.makedirs(os.environ["OUT"], exist_ok=True)
Image.fromarray((im * 255).astype(np.uint8)).resize((im.shape[1] * S, im.shape[0] * S), Image.NEAREST).save(f"{os.environ['OUT']}/sheet.png")
