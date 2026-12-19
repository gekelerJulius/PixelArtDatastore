# Cache every window's plan (16x16 DINO k-means codes, PK = outside) and colour count, so the plan prior (plan_prior.py) trains
# without DINO. Order: the held-out split first (same perm as the trainers), then train windows in perm order; parts of 1024, resumable,
# a part is written atomically. CPU: DEV=cpu NMAX=40000 PLAN_OUT=scratchpad/plan_prior/cache scratchpad/plan_cache.sh
import os, sys
import numpy as np
import torch
from torch import nn

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import l4_ar as L4, g10e_flow as F
from mdm import OUTT, PK, G
from links_mdm3 import ncol
from pad.gen.colour import from_oklab

DEV, OUT, PART = os.environ.get("DEV", "cpu"), os.environ["PLAN_OUT"], 1024
NMAX = int(os.environ.get("NMAX", "40000"))
# MODE: v1 (default, held split first), v1b (the same train windows again under other random crops, SEED differs: the plan prior
# overfit one crop per window), v2 (the v2 pool's windows, never the held ones). The held windows are only ever in v1.
MODE, SEED = os.environ.get("MODE", "v1"), int(os.environ.get("SEED", "0"))


def main():
    os.makedirs(OUT, exist_ok=True)
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(DEV)
    perm = np.random.default_rng(0).permutation(n1)
    nev = max(n1 // 100, 64)
    order = np.concatenate([perm[:nev], perm[nev:][:NMAX]])  # the first nev are the held-out windows, as links_mdm3's `ev`
    if MODE == "v1b":
        order = np.random.default_rng(SEED).permutation(perm[nev:])[:NMAX]
    elif MODE == "v2":
        order = np.random.default_rng(SEED).permutation(tr2)[:NMAX]
    nev = nev if MODE == "v1" else 0
    dino = F.Dino(DEV)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(DEV), dim=-1)
    for p in range(-(-len(order) // PART)):
        path = f"{OUT}/part_{p:04d}.npz"
        if os.path.exists(path) or os.path.exists(f"{OUT}/stop"):
            continue
        idx = order[p * PART:(p + 1) * PART]
        plans, cnts = [], []
        rng = np.random.default_rng(p + 1000003 * SEED)
        for i in range(0, len(idx), 16):
            ix = idx[i:i + 16]
            tk, ins, _, _ = L4.canvas([maps[j] for j in ix], rng, True)
            tk, ins = torch.from_numpy(tk).to(DEV), torch.from_numpy(ins).to(DEV)
            pv = PV[ix][..., 1:].float()
            lab = pv[torch.arange(len(tk), device=DEV)[:, None, None], tk.clamp(max=OUTT - 1)]
            im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
            c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
            plans.append(torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK).short().cpu().numpy())
            cnts.append(ncol(torch.where(ins, tk, OUTT)).cpu().numpy())
        np.savez(path + ".tmp.npz", idx=idx, plan=np.concatenate(plans), cnt=np.concatenate(cnts), held=np.arange(p * PART, p * PART + len(idx)) < nev)
        os.replace(path + ".tmp.npz", path)
        print(f"part {p} done ({len(idx)} windows)", flush=True)


if __name__ == "__main__":
    main()
