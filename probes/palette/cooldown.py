# The LR cooldown (owner 2026-11-20: constant LR while iterating, a cooldown last, on every model: A, the scene
# prior, region B). The trainers hard-code AdamW(lr 3e-4) and are not edited, so this swaps torch.optim.AdamW for
# one that decays its lr as 1 - sqrt over COOL_STEPS optimiser steps (Hägele et al. 2024: 1-sqrt beats linear for
# a WSD cooldown), then touches COOL_STOP, so the trainer saves, evals and exits. The start step lives in the
# param group, which the optimiser's state_dict keeps, so a resume from last.pt carries on the same decay.
# usage: env COOL_STEPS=N COOL_STOP=<out>/stop [INIT_FULL=best.pt ...] cooldown.py <trainer.py> [args]
import math
import os
import runpy
import sys

import torch

N, STOP = int(os.environ["COOL_STEPS"]), os.environ["COOL_STOP"]


def frac(done):
    return 1 - math.sqrt(min(done / N, 1.0))


class Cool(torch.optim.AdamW):
    def step(self, closure=None):
        for g in self.param_groups:
            g.setdefault("base_lr", g["lr"])
            g.setdefault("cool_done", 0)
            g["lr"] = g["base_lr"] * frac(g["cool_done"])
            g["cool_done"] += 1
        if self.param_groups[0]["cool_done"] >= N and not os.path.exists(STOP):
            open(STOP, "w").close()
        return super().step(closure)


torch.optim.AdamW = Cool

if __name__ == "__main__":
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
    runpy.run_path(sys.argv[0], run_name="__main__")
