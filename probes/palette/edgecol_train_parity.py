# pad.gen.edgecol.data against the old training data path, bit for bit, on the card (the plan's DINOv3 runs in bf16, so
# a CPU read would differ by rounding): L4.load's split and maps, L4.canvas's windows on the trainer's per-step rngs,
# links_mdm6's plan() on those batches, and the frozen bench's held plans (freeze_bench.py) from their raw windows.
# usage (queue_breg2.sh's env): python probes/palette/edgecol_train_parity.py
import os
import sys

import numpy as np
import torch

sys.path[:0] = [".", "scratchpad", os.path.dirname(os.path.abspath(__file__))]
import l4_ar as L4  # noqa: E402
import g10e_flow as F  # noqa: E402
from pad.gen.colour import from_oklab  # noqa: E402
from pad.gen.edgecol import data as Dn  # noqa: E402
from pad.gen.edgecol import nets as N  # noqa: E402
from pad.gen.edgecol.eval import load_bench  # noqa: E402

dev = "cuda"
torch.set_float32_matmul_precision("high")
maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
perm = np.random.default_rng(0).permutation(n1)
ev, tr = perm[:max(n1 // 100, 64)], perm[max(n1 // 100, 64):]
pool = np.concatenate([tr, tr2])
D = Dn.Data(os.environ["DATA2"], os.environ["PLAN_K"], dev)
ok = {"held ids": np.array_equal(ev, D.held), "pool": np.array_equal(pool, D.pool),
      "maps": all(np.array_equal(maps[i], D.maps[i]) for i in np.r_[ev[:50], pool[::50000]])}
dino = F.Dino(dev)
KC = torch.nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(dev), dim=-1)


def plan(tk, ins, pv):  # links_mdm6.train's
    lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=N.OUTT - 1)]
    im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
    c = (torch.nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
    return torch.where(torch.nn.functional.avg_pool2d(ins[:, None].float(), N.G // 16)[:, 0] > 0.5, c, 1024)


def old_batch(idx, r):
    tk, ins, _, _ = L4.canvas([maps[i] for i in idx], r, True)
    tk, ins = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
    pv = PV[idx][..., 1:].float()
    return torch.where(ins, tk, N.OUTT), pv, plan(tk, ins, pv)


for i in (0, 1, 45852, 10 ** 6):
    r1, r2 = np.random.default_rng(1000003 * i + 7), np.random.default_rng(1000003 * i + 7)
    a, b = old_batch(r1.choice(pool, 32), r1), D.batch(r2.choice(D.pool, 32), r2)
    ok[f"batch {i}"] = all(torch.equal(x, y) for x, y in zip(a, b)) and r1.integers(1 << 30) == r2.integers(1 << 30)
bench = load_bench(dev)
ok["held plans"] = all(torch.equal(D.plan(tk.to(dev), ins.to(dev), pv.to(dev)), pl)
                       for (tk, ins, pv), (_, pl) in zip(bench["held_raw"], bench["held"]))
for k, v in ok.items():
    print(f"{k:12s} {'OK' if v else 'DIFF'}")
print("PARITY OK" if all(ok.values()) else "PARITY FAILED", flush=True)
