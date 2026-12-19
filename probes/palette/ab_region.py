# A+B with the region-native B (docs .../8-any-vs-raster/16-region-b-and-dither.md): links_mdm6's eval with draw_c
# swapped for b_region's draw, so stage A's drawn links are coloured region by region by REG_B (b_region checkpoint).
# Env as for scratchpad/queue_rfeval.sh (SWEEP=512:1.0 runs one eval and exits), plus REG_B and DSTEPS=16.
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LINKS", "1")
import links_diag as D  # noqa: E402
import b_region as BR  # noqa: E402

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
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
runpy.run_path(sys.argv[0], run_name="__main__")
