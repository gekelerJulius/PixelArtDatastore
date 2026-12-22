# Option 6's cost on the card (part 31): pad.gen.edgecol.arlink at hold1's width and depth (d 384, 8 blocks), a train
# step's peak memory and time at a few batch sizes (bf16 autocast, with and without --grad-ckpt), and the KV-cached
# draw's time for 64 bench windows. Random weights and the bench's windows: cost only, no quality.
# usage: ./gpu-job.sh arlink-cost env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/palette/arlink_cost.py
import time

import torch

from pad.gen.edgecol import arlink as R
from pad.gen.edgecol import nets as N
from pad.gen.edgecol.eval import load_bench

dev = "cuda"
A = N.Arch(d=384, depth=8, w=0, pk=1024, nl=4, self_cond=False, cnt=True, det=False, regf=False, cover=False)
net = R.ARLink(A).to(dev)
print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params", flush=True)
b = load_bench(dev)
m, pl = b["btk"], b["bpl"]
opt = torch.optim.AdamW(net.parameters(), 1e-4)
for ck in (False, True):
    net.grad_ckpt = ck
    for bs in (8, 16, 32):
        torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
        try:
            for i in range(6):
                if i == 2:
                    torch.cuda.synchronize(); t0 = time.time()
                mm, pp = m[(i * bs) % 256:][:bs], pl[(i * bs) % 256:][:bs]
                with torch.autocast(dev, torch.bfloat16):
                    loss = R.loss(net.train(), mm, pp)
                opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 4
            print(f"grad_ckpt {ck} batch {bs}: {dt * 1000:.0f} ms a step, {bs / dt:.0f} windows/s, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        except torch.OutOfMemoryError:
            print(f"grad_ckpt {ck} batch {bs}: OOM", flush=True)
            opt.zero_grad(set_to_none=True)
net.eval()
torch.cuda.synchronize(); t0 = time.time()
lk = net.draw(m[:64], pl[:64], seed=0)
torch.cuda.synchronize()
print(f"draw 64 windows: {time.time() - t0:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
