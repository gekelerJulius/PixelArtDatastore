# Does stage A behave on plans the plan prior drew? Link statistics of A drawn (a) on real held windows, (b) on a real plan with a
# synthetic canvas of the same shape and count (control), (c) on a prior-drawn plan, outside mask and count. Real links as reference.
# CPU: DEV=cpu N=32 ASTEPS=128 CKPT_A=scratchpad/cpu_an/A480.pt PRIOR=scratchpad/plan_prior/run1/best.pt scratchpad/plan_gap.sh
import json, os, sys
import numpy as np
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm, mdm_diag, links_mdm3 as L3, plan_prior as PP
from mdm import OUTT, PK
from links_mismatch import lstats, load


def canvas(plan, cnt):
    """prior plan (b, 256) ids + counts (b,) -> (b, 64, 64) tokens: OUTT outside, random ids below the count inside (A reads only
    the inside flag and the distinct-colour count of this canvas)"""
    ins = (plan.view(-1, 16, 16) != PK).repeat_interleave(4, 1).repeat_interleave(4, 2)
    tok = (torch.rand(ins.shape) * cnt[:, None, None]).long()
    return torch.where(ins, tok, OUTT)


def main():
    A = load(L3.LinkNet(), os.environ["CKPT_A"])
    P = PP.PlanNet()
    P.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["PRIOR"], map_location="cpu")["ema"].items() if k.startswith("module.")})
    P.eval()
    held, _, _ = mdm_diag.data()
    n, steps = int(os.environ.get("N", "32")), int(os.environ.get("ASTEPS", "128"))
    ms, pls = torch.cat([h[0] for h in held])[:n], torch.cat([h[2] for h in held])[:n]
    with torch.no_grad():
        cs, cn = PP.draw(P, n, temp=float(os.environ.get("TEMP", "1.0")), seed=5)
        cn = cn + 1
        res = {"real links": lstats(L3.alinks(ms), ms)}
        res["A|real plan, real canvas"] = lstats(L3.draw(A, ms, pls, steps=steps, seed=3), ms)
        syn = canvas(pls.flatten(1), L3.ncol(ms))
        res["A|real plan, synthetic canvas"] = lstats(L3.draw(A, syn, pls, steps=steps, seed=3), syn)
        syn2 = canvas(cs, cn)
        res["A|drawn plan, drawn canvas"] = lstats(L3.draw(A, syn2, cs.view(-1, 16, 16), steps=steps, seed=3), syn2)
    for k, v in res.items():
        print(f"{k:32s}", "  ".join(f"{a} {b:.4f}" for a, b in v.items()), flush=True)
    d = os.environ.get("DIAG_OUT", "scratchpad/cpu_an"); os.makedirs(d, exist_ok=True)
    json.dump(res, open(f"{d}/plan_gap.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
