# Is arl1's train loss below its held NLL from overfitting or from the pool's mix (part 31)? The EMA's mean CE a token
# on 4 x 16 windows each of the pool's v1 rows, its v2 rows and the held split (v1 only), on the CPU.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 PYTHONPATH=$PWD .venv/bin/python \
#        probes/palette/arlink_train_held_gap.py
import numpy as np, torch
from pad.gen.edgecol import arlink as R
from pad.gen.edgecol.eval import load_net
from pad.gen.edgecol.data import Data
torch.set_num_threads(12)
A, st = load_net("scratchpad/arl1/last.pt", "cpu")
D = Data("scratchpad/s64b", "scratchpad/plan_k1024_s64.npy", "cpu")
n1 = int(np.load("scratchpad/s64b/n_v1.npy"))
rng = np.random.default_rng(6)
pv1, pv2 = D.pool[D.pool < n1], D.pool[D.pool >= n1]
print("pool v1 share", len(pv1) / len(D.pool))
with torch.no_grad():
    for name, src in (("train v1", pv1), ("train v2", pv2), ("held (v1)", D.held)):
        ls = [float(R.loss(A, *D.batch(rng.choice(src, 16), rng)[::2])) for _ in range(4)]
        print(f"{name}: {np.mean(ls):.3f} ± {np.std(ls) / 2:.3f}", flush=True)
