# Variants of A's carried soft map, zero-train (owner 2026-11-22, docs .../8-any-vs-raster/20-train-deploy-audit.md).
# soft1: the soft map carried step to step is worth DINO FD 15.0 -> 6.5, a re-guess at the same mask only 18.6 -> 15.0,
# and sq beats linear by 3.9 with the map but 1.2 without, so the gain is memory, and letting it form before commits pays.
# SCHED=warm:W:base: W passes that commit nothing (the map forms on the empty mask), then base over the remaining steps;
#   set ASTEPS and SWEEP to 512 + W so the commit steps stay 512. SCHED=settle:k:base: each commit step is followed by k
#   passes that commit nothing, so the map takes in a step's commits before the next ones (steps 512 * (k + 1)).
# SOFTX (joined by +): off (the net never sees the map), stale (map x (1 - known): the links just committed read 0, as
#   in training), reset:P (the map is zeroed every P passes), ema:a (map = a * last fed map + (1 - a) * new, x (1 - known)), sharp:t (logit / t).
# The first 64 windows print, at a few steps, the fed map's entropy over hidden links and the share of hidden links whose
# leaning (p > 0.5) matches the value finally committed: how much of the layout is decided before it is drawn.
# Env and outputs as probes/palette/link_ladder.py (KEEP=0, SWEEP=steps:temp).
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draw_order_probe as DOP  # noqa: E402
import link_ladder as LL  # noqa: E402

X = [x for x in os.environ.get("SOFTX", "").split("+") if x]
SEED = int(os.environ.get("SEED", "0"))
CK = {1, 8, 16, 32, 64, 128, 256, 384, 448, 500}
_sched = DOP.schedule


def schedule(n, T, name):
    if name.startswith("warm:"):
        _, w, base = name.split(":", 2)
        return np.r_[np.zeros(int(w), int), _sched(n, T - int(w), base)]
    if name.startswith("settle:"):  # base over T / (k + 1) commit steps, each followed by k passes that commit nothing
        _, k, base = name.split(":", 2)
        return np.repeat(_sched(n, T // (int(k) + 1), base), int(k) + 1)
    return _sched(n, T, name)


def wrap(net, snaps):
    st = {"t": 0, "ema": None}

    def f(lk, kn, ins, pl, at, soft, cnt):
        if soft is not None:
            for x in X:
                if x in ("stale",) or x.startswith("ema:"):
                    soft = soft * (1 - kn)
                if x.startswith("ema:"):
                    a = float(x[4:])
                    soft = soft if st["ema"] is None else (a * st["ema"] + (1 - a) * soft) * (1 - kn)
                    st["ema"] = soft
                if x.startswith("sharp:"):
                    soft = (soft.clamp(1e-4, 1 - 1e-4).logit() / float(x[6:])).sigmoid() * (soft > 0)
            if snaps is not None and st["t"] in CK:
                snaps.append((st["t"], soft.clone(), kn.clone()))
            if any(x.startswith("reset:") and st["t"] % int(x[6:]) == 0 for x in X):
                soft = None  # reset:P - the chain is never deeper than P passes: the depth a trained unroll needs
        st["t"] += 1
        return net(lk, kn, ins, pl, at, None if "off" in X else soft, cnt)
    return f


def draw(net, ins_m, pl, *a, **k):
    snaps = [] if k.get("seed", 0) == SEED else None
    lk = LL.draw_kept(wrap(net, snaps), ins_m, pl, *a, **k)
    v = LL.L3.valid(ins_m)
    for t, p, kn in snaps or []:
        h = v & (kn == 0)
        q = p[h].clamp(1e-6, 1 - 1e-6)
        ent = float(-(q * q.log2() + (1 - q) * (1 - q).log2()).mean())
        agree = float(((p[h] > 0.5).float() == lk[h]).float().mean())
        print(f"diag step {t}: hidden {float(h.sum() / v.sum()):.3f}  entropy {ent:.3f} bits  leaning = final {agree:.3f}",
              flush=True)
    return lk


if __name__ == "__main__":
    print(f"sched {os.environ.get('SCHED')} softx {X or 'deploy'}", flush=True)
    DOP.schedule = schedule
    LL.D.draw_c = LL.draw_reg
    LL.L3.draw = draw
    sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "links_mdm6.py"), "train"]
    runpy.run_path(sys.argv[0], run_name="__main__")
