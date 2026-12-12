# Does the A+B tell survive at the plan's own resolution? (2026-11-21) The scene plan is 16x16 codes over the 64 px
# canvas (4 px cells), and the bench draws use the real plan. Both drawn and real A+B images are pixelated to c px
# cells (each cell its most common colour, upscaled back NEAREST), and the suite's probes (l4_ar.Clip) read drawn
# against real, beside a real-vs-real null. A tell that survives at 4 px is layout the plan already pins: A/B do not
# follow their plan, and plan-following levers (guidance on the plan, best-of-k on plan agreement) are next. A tell
# that dies at 4 px is detail below the plan, A's own invention: the levers are A's detail prior, not the plan.
# usage: taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD:$PWD/scratchpad CUDA_VISIBLE_DEVICES= .venv/bin/python \
#        probes/palette/plan_res_probe.py scratchpad/linksrp3/draws_45852_sq.pkl [...]   (CELLS=1,4,8)
import os
import pickle
import sys

import numpy as np

CELLS = [int(c) for c in os.environ.get("CELLS", "1,4,8").split(",")]


def pixelate(im, c):
    if c == 1:
        return im
    out = im.copy()
    for y in range(0, im.shape[0], c):
        for x in range(0, im.shape[1], c):
            b = im[y:y + c, x:x + c].reshape(-1, 3)
            u, n = np.unique(b, axis=0, return_counts=True)
            out[y:y + c, x:x + c] = u[n.argmax()]
    return out


def main():
    sys.path[:0] = ["scratchpad"]  # the 64 px l4_ar, not probes/palette's old 128 px one
    import torch
    from l4_ar import Clip
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    for path in sys.argv[1:]:
        if path.endswith(".npz"):  # A's links alone, regions in random colours (region_map_probe): no B in the read
            sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
            from region_map_probe import inside, maps
            z = np.load(path)
            v = torch.from_numpy(z["valid"])
            ins, pal = inside(v), np.random.default_rng(0).integers(0, 256, (64 * 64, 3), dtype=np.uint8)
            d = {k: maps(torch.from_numpy(z[r]) & v, ins, pal) for k, r in (("real", "real"), ("draw", "drawn"))}
            sys.path[:0] = ["scratchpad"]
        else:
            d = pickle.load(open(path, "rb"))
        for c in CELLS:
            R = [pixelate(np.asarray(a)[..., :3], c) for a in d["real"]]
            D = [pixelate(np.asarray(a)[..., :3], c) for a in d["draw"]]
            h = len(R) // 2
            cr, dr = Clip("cpu", R[:h]).probe(R[h:])
            cp, dp = Clip("cpu", R).probe(D)
            print(f"{path} cell {c} px: drawn vs real clip_probe {cp:.3f} dino_probe {dp:.3f}; "
                  f"real vs real ({h} a side) clip_probe {cr:.3f} dino_probe {dr:.3f}", flush=True)


if __name__ == "__main__":
    main()
