# ab_region with links_mdm7's drawn-context loss: region-B evals, drawn-context training. ab_region runs links_mdm6 by
# runpy, a fresh namespace links_mdm7's patch never reaches (and importing ab_region would start that run), so this
# repeats its draw_reg and calls the patched module's train. Env as for scratchpad/queue_rf2.sh, plus DRAWN etc.
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LINKS", "1")
import links_diag as D  # noqa: E402
import b_region as BR  # noqa: E402
import links_mdm7  # noqa: E402,F401  (patches links_mdm6.loss)
import links_mdm6 as L6  # noqa: E402

_net = {}


def draw_reg(net, pv, ins, allow, pl, lk, steps=None, seed=0):
    """draw_c's signature; the pixel B passed in is ignored for the region B"""
    if "b" not in _net:
        n = BR.Net().to(ins.device).eval()
        ck = torch.load(os.environ["REG_B"], map_location=ins.device)["ema"]
        n.load_state_dict({k[7:]: v for k, v in ck.items() if k.startswith("module.")})
        _net["b"] = n
    return BR.draw(_net["b"], pv, ins, allow, pl, seed=seed, lk=lk.float())


D.draw_c = draw_reg
assert L6.loss is links_mdm7.loss
L6.train()
