# Golden outputs of the old scene prior (probes/palette/scene_prior.py) at tiny dims on the CPU, which
# tests/test_gen_scene.py holds pad/gen/scene to, bit for bit. Weights are set by name (edgecol_golden.weights).
#   .venv/bin/python probes/palette/scene_golden.py tests/data/scene_golden.pt
import os
import sys

os.environ.update({"D": "32", "L": "2", "NK": "12", "PK": "16", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "."]

import torch  # noqa: E402

import scene_prior as SP  # noqa: E402
from edgecol_golden import weights  # noqa: E402
from plan_prior import plan_stats  # noqa: E402


def inputs():
    g = torch.Generator().manual_seed(3)
    pal = torch.where(torch.rand(3, 64, generator=g) < 0.6, torch.randint(0, 12, (3, 64), generator=g), 12)
    cells = torch.randint(0, 16, (3, 256), generator=g)
    cells[2, 200:] = 16
    geo, c = torch.rand(3, 4, generator=g), torch.randn(3, 1152, generator=g)
    keep = torch.tensor([True, False, True])
    return pal, cells, geo, c, keep


if __name__ == "__main__":
    torch.set_num_threads(1)
    net = weights(SP.SceneNet()).train()
    pal, cells, geo, c, keep = inputs()
    out = {}
    for i, (rate, cc) in enumerate(((None, c), (0.5, c), (1.0, None))):
        net.zero_grad()
        lp, lc = SP.loss(net, pal, cells, geo, cc, keep, g=torch.Generator().manual_seed(20 + i), rate=rate)
        (lp + lc).backward()
        out[f"loss{i}"] = (lp.detach(), lc.detach(), net.pos.grad.clone(), net.opal.weight.grad.clone())
    net.eval()
    for i, (cc, sched) in enumerate(((c, "pow:2"), (None, "sq"))):
        out[f"draw{i}"] = SP.draw(net, cells, geo, cc, keep, temp=0.9, seed=4, steps=8, sched=sched)
    out["plan_stats"] = plan_stats(cells)
    out["kmeans"] = SP.kmeans(torch.randn(200, 3, generator=torch.Generator().manual_seed(9)), 12)
    torch.save(out, sys.argv[1])
    print("saved", sys.argv[1], list(out))
