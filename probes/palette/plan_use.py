# How much does an A lean on the plan (part 31)? Its held loss on the bench's held batches with the real plan and with
# the plan dropped (code pk + 1, as plan_drop trains it): an AR A's NLL a token, a masked A's BCE at 50 % hidden (one
# generator, the same masks both ways). A small drop: the layout the judges read is not coming from the plan.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD .venv/bin/python probes/palette/plan_use.py A.pt [...]
import sys

import torch

from pad.gen.edgecol import arlink as R
from pad.gen.edgecol import nets as N
from pad.gen.edgecol.eval import load_bench, load_net

torch.set_num_threads(12)
b = load_bench("cpu")
with torch.no_grad():
    for path in sys.argv[1:]:
        A, _ = load_net(path, "cpu")
        out = []
        for drop in (False, True):
            ls = []
            for (m, pl), (_, _, pv) in zip(b["held"], b["held_raw"]):
                m, pl = m[:32], pl[:32]
                pl = torch.full_like(pl, A.arch.pk + 1) if drop else pl
                ls.append(float(R.loss(A, m, pl)) if hasattr(A, "draw") else
                          float(N.a_loss(A, m, pl, torch.Generator().manual_seed(1), 0.5, pv=pv[:32])))
            out.append(sum(ls) / len(ls))
        print(f"{path}: with plan {out[0]:.4f}, dropped {out[1]:.4f}, drop costs {100 * (out[1] / out[0] - 1):.1f}%", flush=True)
