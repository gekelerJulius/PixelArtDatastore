# The plan prior's cheap fixes, on the CPU (owner 2026-11-20): its drawn plans were too busy (50-53 distinct codes per
# window against 32 real, neighbour agreement 0.41 against 0.50). Inpaint the held plans (real outside cells and count, as
# links_mdm6's PLAN_PRIOR does) at a few temperatures and schedules, and compare their statistics with the held reals.
#   CUDA_VISIBLE_DEVICES= taskset -c 8-19 .venv/bin/python probes/palette/plan_prior_sweep.py
import os, sys
import numpy as np
import torch

sys.path[:0] = [".", "scratchpad", "probes/palette"]
import plan_prior as PP
from plan_prior import PK

ARMS = [(t, s) for s in ("linear", "sq") for t in (1.0, 0.9, 0.8, 0.7)]


def tv(a, b):
    """total variation between the inside-cell code histograms of two plan sets"""
    ha, hb = (np.bincount(x[x != PK].numpy(), minlength=PK) for x in (a, b))
    return 0.5 * float(np.abs(ha / ha.sum() - hb / hb.sum()).sum())


def row(name, c, ref, pool):
    out, dist, nbr = PP.plan_stats(c.flatten(1))
    nn = float(PP.nn_agree(c.flatten(1), pool)[0].mean())
    print(f"{name:18s} distinct {dist:6.2f}  nbr_eq {nbr:.3f}  code_tv {tv(c.flatten(), ref.flatten()):.3f}  nn {nn:.3f}", flush=True)


def main():
    torch.set_num_threads(12)
    (hp, hc), (tp, tc) = (tuple(torch.from_numpy(a) for a in ab) for ab in PP.load_cache(os.environ.get("PLAN_OUT", "scratchpad/plan_prior/cache")))
    P = PP.PlanNet().eval()
    ck = os.environ.get("PRIOR", "scratchpad/plan_prior/run2/best.pt")
    P.load_state_dict({k[7:]: v for k, v in torch.load(ck, map_location="cpu")["ema"].items() if k.startswith("module.")})
    pool, real = tp[:4096], hp.view(-1, 16, 16)
    print(f"{ck}: {len(hp)} held plans, pool {len(pool)}", flush=True)
    row("held real", real, hp, pool)
    row("train real (floor)", tp[-len(hp):].view(-1, 16, 16), hp, pool)
    for t, s in ARMS:
        c = torch.cat([PP.inpaint(P, real[i:i + 128], hc[i:i + 128] + 1, t, seed=i, sched=s) for i in range(0, len(real), 128)])
        assert (c[real == PK] == PK).all() and (c[real != PK] != PK).all()
        row(f"T {t} {s}", c, hp, pool)


if __name__ == "__main__":
    main()
