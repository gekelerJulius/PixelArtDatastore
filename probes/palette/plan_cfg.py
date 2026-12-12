# Guidance on the plan for A (2026-11-21). The image tell is A's region layout (part 19): with the real plan, A's
# region maps in random colours read dino_probe 0.80, and A+B pixelated to the plan's own 4 px cells still read 0.69
# (null 0.47), so A does not fully draw what its plan says. A trained with the plan dropped 10% (PK + 1), so classifier-free
# guidance on the plan costs no training: logits = uncond + PCFG * (cond - uncond), the count kept in both (count
# guidance is out, owner 2026-11-21). PCFG 1 is the plain draw. Env as cold_start.py; runs it.
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import links_mdm3 as L3  # noqa: E402
from mdm import PK  # noqa: E402

W = float(os.environ.get("PCFG", "1"))
_fwd = L3.LinkNet.forward


def forward(s, lk, kn, ins, pl, at, soft=None, cnt=None):
    c = _fwd(s, lk, kn, ins, pl, at, soft, cnt)
    if W == 1:
        return c
    if not forward.seen:
        print(f"plan guidance {W} on {type(s).__name__}", flush=True)  # proves the patch reached A
        forward.seen = True
    u = _fwd(s, lk, kn, ins, pl * 0 + PK + 1, at, soft, cnt)  # every cell dropped, as in training
    return u + W * (c - u)


forward.seen = False

if __name__ == "__main__":
    L3.LinkNet.forward = forward
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cold_start.py"), run_name="__main__")
