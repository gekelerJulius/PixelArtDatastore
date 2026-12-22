# Redraw ladder for stage A's links (docs .../8-any-vs-raster/17-the-link-ladder.md): a share KEEP of each bench
# window's real links is given, A draws the rest from where its linear 512-step schedule would be, region B colours.
# Where FD falls along KEEP says whether A's over-joining is made early (much hidden), late (little hidden) or all along.
# Env as for scratchpad/queue_abreg.sh (SWEEP=512:1.0 runs one eval and exits) plus KEEP; ORACLE unset.
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LINKS", "1")
import links_diag as D  # noqa: E402
import links_mdm3 as L3  # noqa: E402
import b_region as BR  # noqa: E402

KEEP = float(os.environ["KEEP"])
SCHED = os.environ.get("SCHED", "linear")  # a draw_order_probe schedule; ramp is part 15's (owner 2026-11-20: FD read)
_net = {}


def draw_reg(net, pv, ins, allow, pl, lk, steps=None, seed=0):
    """ab_region.draw_reg; ponytail: a copy, since ab_region runs links_mdm6 on import"""
    if "b" not in _net:
        n = BR.Net().to(ins.device).eval()
        ck = torch.load(os.environ["REG_B"], map_location=ins.device)["ema"]
        n.load_state_dict({k[7:]: v for k, v in ck.items() if k.startswith("module.")})
        _net["b"] = n
    return BR.draw(_net["b"], pv, ins, allow, pl, seed=seed, lk=lk.float())


@torch.no_grad()
def draw_kept(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0):
    """links_mdm3.draw with the first KEEP of the random order preset to the real links (ins_m holds the real tokens);
    ponytail: a copy of its loop, merge a `start` argument into it once no running job imports links_mdm3"""
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v = L3.valid(ins_m)
    real = L3.alinks(ins_m)
    soft = None
    cnt = L3.ncol(ins_m) if L3.CNT else None
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)[:, None, None, None]
    st0 = round(KEEP * steps)
    if SCHED == "linear":
        cum = n.view(-1, 1) * torch.arange(steps + 1, device=dev) // steps
    else:  # ponytail: the KEEP start reads the linear position; run other schedules at KEEP 0 only
        from draw_order_probe import schedule
        cum = torch.tensor([[0, *schedule(int(k), steps, SCHED)] for k in n.flatten().tolist()], device=dev)
    kn = (v & (rank < cum[:, st0, None, None, None])).float()
    lk = real * kn
    for st in range(st0, steps):
        sel = v & (rank >= cum[:, st, None, None, None]) & (rank < cum[:, st + 1, None, None, None])
        at = (v & (kn == 0)).any(-1).nonzero() if L3.SELF else sel.any(-1).nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins_m != L3.OUTT, pl, at, soft, cnt).float()
        if L3.SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        b = (torch.rand(lo.shape, generator=g, device=dev) < ((lo + bias) / temp).sigmoid()).float()
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, lk[at[:, 0], at[:, 1], at[:, 2]])
        kn = kn + sel.float()
    return lk


if __name__ == "__main__":
    D.draw_c = draw_reg
    L3.draw = draw_kept
    if os.environ.get("FIX"):  # the plan read (owner 2026-11-20): PLAN_PRIOR's plans from plan_prior.Fixed (retrieval, or a scheduled prior)
        import plan_prior
        plan_prior.PlanNet = plan_prior.Fixed
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
