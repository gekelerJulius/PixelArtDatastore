# LR cooldown for any trainer that builds torch.optim.AdamW (owner's end order: constant LR while iterating, one cooldown
# on the settled recipe; docs .../8-any-vs-raster/22-a-drifts-on-its-own-draws.md).
#   COOL_FROM=<opt step at the cooldown's start> COOL_STEPS=<n> .venv/bin/python probes/palette/lr_cool.py <script.py> [args]
# Each step's LR is base * (1 - sqrt(p)), p = (step - COOL_FROM) / COOL_STEPS clipped to [0, 1]: the 1-sqrt shape beat
# linear in Hagele et al. 2024 (2405.18392). base is the LR the trainer constructs AdamW with, never the checkpoint's (a
# save made mid-cooldown holds a cooled LR). p comes from AdamW's own per-parameter step count, which the checkpoint
# carries, so a stop and resume lands on the same LR. Steps past the end run at COOL_MIN (default 0), which lets the
# EMA settle onto the final weights.
import math
import os
import runpy
import sys

import torch


def frac(n, c0, cn, lmin=0.0):
    return max(lmin, 1 - math.sqrt(min(max((n - c0) / cn, 0.0), 1.0)))


class Cooled(torch.optim.AdamW):
    C0 = CN = 0
    LMIN = 0.0

    def __init__(self, params, lr=1e-3, **kw):
        super().__init__(params, lr, **kw)
        self.base = lr

    def step(self, closure=None):
        st = next((self.state[p]["step"] for g in self.param_groups for p in g["params"] if p in self.state), None)
        n = (int(st) if st is not None else 0) + 1  # the step about to be taken
        for g in self.param_groups:
            g["lr"] = self.base * frac(n, self.C0, self.CN, self.LMIN)
        return super().step(closure)


def check():
    """stop and resume mid-cooldown: the resumed optimiser takes the same LR as an unbroken one"""
    Cooled.C0, Cooled.CN = 2, 8
    w = torch.nn.Parameter(torch.zeros(1))
    o = Cooled([w], 3e-4)
    lrs = []
    for _ in range(6):
        w.grad = torch.ones(1); o.step(); lrs.append(o.param_groups[0]["lr"])
    import copy
    sd = copy.deepcopy(o.state_dict())  # as torch.save + load: the resumed optimiser owns its state
    w2 = torch.nn.Parameter(w.detach().clone())
    o2 = Cooled([w2], 3e-4); o2.load_state_dict(sd)
    w.grad = torch.ones(1); w2.grad = torch.ones(1); o2.step(); o.step()
    assert lrs[:2] == [3e-4, 3e-4] and abs(lrs[5] - 3e-4 * (1 - math.sqrt(4 / 8))) < 1e-12, lrs
    assert o2.param_groups[0]["lr"] == o.param_groups[0]["lr"] == 3e-4 * (1 - math.sqrt(5 / 8))
    print("lr_cool check ok:", [f"{x:.2e}" for x in lrs])


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check(); sys.exit()
    Cooled.C0, Cooled.CN = int(os.environ["COOL_FROM"]), int(os.environ["COOL_STEPS"])
    Cooled.LMIN = float(os.environ.get("COOL_MIN", "0"))
    torch.optim.AdamW = Cooled
    print(f"lr_cool: 1-sqrt from opt step {Cooled.C0} over {Cooled.CN} steps, floor {Cooled.LMIN}", flush=True)
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
