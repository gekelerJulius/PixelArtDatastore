# todo/213: activation memory and time of a plain against a deep-map step (deep_k 8, deep_grad 2) on zcool1's A, at the
# golden batch repeated to 4; any argument turns on --grad-ckpt.
#   PYTHONPATH=. .venv/bin/python probes/palette/deep_map_mem.py [ckpt]
import sys
import time

import torch
from pad.gen.edgecol import nets as N, eval as E
GOLD = torch.load("tests/data/edgecol_golden.pt", weights_only=False)
dev = "cuda"
A = E.load_net("scratchpad/zcool1/last.pt", dev)[0].train()
m, pl = GOLD["m"].to(dev), GOLD["pl"].to(dev)
print("gold batch", m.shape)
reps = 4 // len(m) + 1
m, pl = m.repeat(reps, 1, 1)[:4], pl.repeat(reps, 1, 1)[:4]
z = torch.randn(len(m), 32, device=dev)
A.grad_ckpt = len(sys.argv) > 1
for k in (0, 8):
    torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t = time.time()
    for _ in range(3):
        l = N.a_loss(A, m, pl, z=z, deep_k=k); l.backward(); A.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"deep_k {k}: loss {l.item():.4f} peak +{(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB, {(time.time() - t) / 3 * 1000:.0f} ms/step")
