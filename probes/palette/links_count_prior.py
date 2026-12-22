# Deploy gap of the colour-count scalar (docs .../8-any-vs-raster/12-model-state-and-options.md): stage A (links_mdm3, CNT=1)
# draws the held-out windows' links with the count from a real / plan-ridge / mean / dropped (0) source; each arm is dumped
# as links_<arm>.npz for links_by_density.py (tracking, regions drawn/real). CPU, via scratchpad/count_prior.sh:
#   CKPT=scratchpad/links2c/last.pt OUT=scratchpad/count_prior N=96 DSTEPS=64 CNT=1 NL=4 SELF=1
import os, sys
import numpy as np
import torch

sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm_diag, links_mdm3 as LM
from mdm import PK

z = np.load("scratchpad/plan_density_feats.npz")  # train windows' pooled plan vectors and (log size, colours)
KC = np.load(os.environ["PLAN_K"]).astype(np.float32)
mu, sd = z["Xa"].mean(0), z["Xa"].std(0) + 1e-6
A = (z["Xa"] - mu) / sd
cy = z["Ba"][:, 1]
w = np.linalg.solve(A.T @ A + 3000 * np.eye(A.shape[1]), A.T @ (cy - cy.mean()))


def plan_count(pl):
    out = []
    for p in pl.cpu():
        c = p.flatten().numpy(); c = c[c != PK]; v = KC[c]
        out.append(float(((np.concatenate([v.mean(0), v.std(0)]) - mu) / sd) @ w + cy.mean()))
    return torch.tensor(out).round().clamp(1, 64).long()


held, _, _ = mdm_diag.data()
net = LM.LinkNet().eval()
ck = torch.load(os.environ["CKPT"], map_location="cpu")
net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
real_ncol, N = LM.ncol, int(os.environ.get("N", "96"))
arms = {"real": lambda m, pl: real_ncol(m), "plan": lambda m, pl: plan_count(pl),
        "mean": lambda m, pl: torch.full((len(m),), int(round(cy.mean()))), "dropped": lambda m, pl: torch.zeros(len(m), dtype=torch.long)}
os.makedirs(os.environ["OUT"], exist_ok=True)
for name, fn in arms.items():
    D, R, V, n = [], [], [], 0
    for m, pv, pl in held:
        if n >= N:
            break
        m, pl = m[:N - n].cpu(), pl[:N - n].cpu()
        c = fn(m, pl)
        LM.ncol = lambda _m, c=c: c  # draw() asks for the batch's count
        D.append(LM.draw(net, m, pl, seed=3).bool()); R.append(LM.alinks(m).bool()); V.append(LM.valid(m)); n += len(m)
    np.savez_compressed(f"{os.environ['OUT']}/links_{name}.npz", drawn=torch.cat(D).numpy(), real=torch.cat(R).numpy(), valid=torch.cat(V).numpy())
    print("arm", name, "done", flush=True)
