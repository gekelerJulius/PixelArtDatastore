# B's draw steps on fixed links (2026-11-21, deploy_gap_read.py): region B commits a 1/DSTEPS share of a window's
# ~149 regions a step, each drawn alone, so two touching regions drawn in one step can take one colour; B merged 1.5% of
# A's cuts (real palettes) where real images merge none. A's links come from LINKS_NPZ (a links_<x>.npz dumped at the same
# SEED), so arms differ only in B. Env as probes/palette/link_ladder.py (KEEP=0, SWEEP=512:1.0) plus LINKS_NPZ, DSTEPS.
import os
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_ladder as LL  # noqa: E402

Z = torch.from_numpy(np.load(os.environ["LINKS_NPZ"])["drawn"])
SEED = int(os.environ.get("SEED", "0"))


def draw(net, ins_m, pl, steps=None, temp=1.0, seed=0, bias=0.0):
    i = seed - SEED  # links_mdm6 draws per 64 windows at seed i + SEED
    return Z[i:i + len(ins_m)].to(ins_m.device).float()


if __name__ == "__main__":
    print(f"fixed links {os.environ['LINKS_NPZ']}, B {os.environ.get('DSTEPS')} steps", flush=True)
    LL.D.draw_c = LL.draw_reg
    LL.L3.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
