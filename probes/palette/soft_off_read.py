# Is self-conditioning why the draw schedule moves A's L corners? (2026-11-21) A's draw order is random under every
# schedule and A has no time input, so each link sees nearly the same committed context under linear and sq; part 15
# found same-step commits harmless. The one thing a schedule changes is how many passes the SELF soft map (A's own
# guesses for uncommitted links, carried from step to step) gets per committed link. Training shows A that map from one
# soft-free pass at the same mask, half the time; the sampler uses it as a 512-step recurrent state.
# SOFT=off: every pass sees soft = None (the other half of training). SOFT=fresh: each step runs a soft-free pass, then
# a pass on that fresh soft, exactly as trained (2x draw time). Unset: the deploy sampler. If the corner gap between
# schedules shrinks under off/fresh, the carried soft state is the cause.
# Env and outputs as probes/palette/link_ladder.py (KEEP=0 SCHED=..., SWEEP=512:1.0) plus SOFT.
import os
import runpy
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import link_ladder as LL  # noqa: E402

MODE = os.environ.get("SOFT", "")


def wrap(net):
    """SOFT=hybrid:Q: the deploy soft state for the first Q of the steps (layout), fresh after (shape); one call a step"""
    q = float(MODE.split(":")[1]) * int(os.environ.get("ASTEPS", 512)) if MODE.startswith("hybrid") else 0
    calls = [0]

    def f(lk, kn, ins, pl, at, soft, cnt):
        calls[0] += 1
        if MODE == "off":
            return net(lk, kn, ins, pl, at, None, cnt)
        if calls[0] <= q:
            return net(lk, kn, ins, pl, at, soft, cnt)
        lo = net(lk, kn, ins, pl, at, None, cnt).float()
        s = torch.zeros_like(lk)
        s[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        return net(lk, kn, ins, pl, at, s, cnt)
    return f if MODE in ("off", "fresh") or MODE.startswith("hybrid") else net


def draw(net, *a, **k):
    return LL.draw_kept(wrap(net), *a, **k)


if __name__ == "__main__":
    print(f"soft mode: {MODE or 'deploy'}", flush=True)
    LL.D.draw_c = LL.draw_reg
    LL.L3.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
