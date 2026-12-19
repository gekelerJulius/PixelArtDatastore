# Does A lose its layout to early decisions it can never take back (2026-11-22, part 21)? A's held BCE at 90% hidden
# is 5x the 50% one, the tell is layout (part 19), and a committed link is final. This draw rewinds: when the committed
# share reaches AT, it re-hides a SHARE of the committed links and the clock steps back to where that many were
# committed, so they are redrawn among the rest with everything kept as context (ReMDM-like, no training).
# REVISE=mode:at:share[,at:share...]  mode rand (uniform among committed) or conf (lowest log p of their own value, from
# two passes that each hide a random half of the committed links). Unset: link_ladder.draw_kept (KEEP 0 only).
# Env and outputs as probes/palette/link_ladder.py (KEEP=0 SCHED=sq, SWEEP=512:1.0) plus REVISE.
#   python probes/palette/revise_read.py check     share 0 draws exactly draw_kept; every link ends committed
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_ladder as LL  # noqa: E402

L3 = LL.L3


def parse(s):
    if not s:
        return None, []
    mode, *rest = s.split(":", 1)[0], s.split(":", 1)[1]
    return mode, [tuple(float(x) for x in r.split(":")) for r in rest[0].split(",")]


def _rank(score, v):
    return score.masked_fill(~v, 9).flatten(1).argsort(1).argsort(1).view(v.shape)


def draw(net, ins_m, pl, steps=L3.STEPS, temp=1.0, seed=0, bias=0.0, revise=None):
    mode, rounds = parse(os.environ.get("REVISE", "") if revise is None else revise)
    dev = ins_m.device
    g = torch.Generator(dev).manual_seed(seed)
    v = L3.valid(ins_m)
    ins = ins_m != L3.OUTT
    soft = None
    cnt = L3.ncol(ins_m) if L3.CNT else None
    rank = torch.rand(v.shape, generator=g, device=dev).masked_fill(~v, 2).flatten(1).argsort(1).argsort(1).view(v.shape)
    n = v.flatten(1).sum(1)[:, None, None, None]
    if LL.SCHED == "linear":
        cum = n.view(-1, 1) * torch.arange(steps + 1, device=dev) // steps
    else:
        from draw_order_probe import schedule
        cum = torch.tensor([[0, *schedule(int(k), steps, LL.SCHED)] for k in n.flatten().tolist()], device=dev)
    frac = (cum.float() / n.view(-1, 1)).mean(0)  # committed share after each step, mean over windows
    lk, kn = torch.zeros(v.shape, device=dev), torch.zeros(v.shape, device=dev)
    st, todo, passes = 0, list(rounds), 0
    while st < steps:
        if todo and frac[st] >= todo[0][0] and todo[0][1] > 0:
            at_, share = todo.pop(0)
            back = int(torch.searchsorted(frac, frac[st] * (1 - share)))
            m = (cum[:, st] - cum[:, back])[:, None, None, None]  # links to re-hide a window
            K = (kn > 0.5) & v
            if mode == "conf":
                score = torch.zeros(v.shape, device=dev)
                half = K & (torch.rand(v.shape, generator=g, device=dev) < 0.5)
                for H in (half, K & ~half):
                    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                        lo = net(lk, kn * ~H, ins, pl, None, None, cnt).float()
                    lp = torch.where(lk > 0.5, torch.nn.functional.logsigmoid(lo), torch.nn.functional.logsigmoid(-lo))
                    score = torch.where(H, lp, score)
                    passes += 1
            else:
                score = torch.rand(v.shape, generator=g, device=dev)
            R = K & (_rank(score, K) < m)  # the m lowest-scored committed links
            kept = K & ~R
            new = torch.where(kept, torch.rand(v.shape, generator=g, device=dev), 1 + torch.rand(v.shape, generator=g, device=dev))
            rank = _rank(new, v)  # kept first, re-hidden and uncommitted interleaved after
            kn, lk = kept.float(), lk * kept
            if soft is not None:
                soft = soft * (1 - kn)
            st = back
            continue
        sel = v & (rank >= cum[:, st, None, None, None]) & (rank < cum[:, st + 1, None, None, None])
        at = (v & (kn == 0)).any(-1).nonzero() if L3.SELF else sel.any(-1).nonzero()
        st += 1
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, ins, pl, at, soft, cnt).float()
        passes += 1
        if L3.SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        b = (torch.rand(lo.shape, generator=g, device=dev) < ((lo + bias) / temp).sigmoid()).float()
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, lk[at[:, 0], at[:, 1], at[:, 2]])
        kn = kn + sel.float()
    draw.passes = passes
    return lk


def check():
    """share 0 is draw_kept bit for bit; a rewind leaves every link committed once, values in {0, 1}"""
    from mdm import OUTT, PK, G
    torch.manual_seed(0)
    net = L3.LinkNet().eval()
    m = torch.randint(0, 8, (2, G, G)); m[1, 40:] = OUTT
    pl = torch.randint(0, PK, (2, 16, 16))
    LL.KEEP = 0
    a = LL.draw_kept(net, m, pl, steps=16, seed=3)
    b = draw(net, m, pl, steps=16, seed=3, revise="rand:0.5:0")
    assert torch.equal(a, b), "share 0 must be the deploy draw"
    for mode in ("rand", "conf"):
        d = draw(net, m, pl, steps=16, seed=3, revise=f"{mode}:0.4:0.5,0.9:0.3")
        v = L3.valid(m)
        assert (d[~v] == 0).all() and set(d.unique().tolist()) <= {0.0, 1.0} and draw.passes > 16, (mode, draw.passes)
    print(f"check ok: rewinds redraw ({draw.passes} passes for 16 steps)")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
        sys.exit()
    print(f"revise: {os.environ.get('REVISE') or 'deploy'}", flush=True)
    if os.environ.get("FORBID", "1") == "1":  # B's touching-regions rule, the deploy default since soft2
        import b_forbid_read as BF
        BF.BR.draw = BF.draw
    LL.D.draw_c = LL.draw_reg
    LL.L3.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
