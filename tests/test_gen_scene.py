"""pad/gen/scene against probes/palette/scene_prior.py, bit for bit on the CPU (tests/data/scene_golden.pt, from
probes/palette/scene_golden.py)."""
from pathlib import Path

import pytest
import torch

from pad.gen import config
from pad.gen.scene import nets as N
from pad.gen.scene import train as TR
from test_gen_edgecol import eq, weights

GOLD = torch.load(Path(__file__).parent / "data" / "scene_golden.pt", weights_only=False)
ARCH = N.Arch(d=32, layers=2, nk=12, pk=16)


@pytest.fixture(autouse=True)
def one_thread():  # as test_gen_edgecol: the goldens were made on one thread
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def inputs():  # scene_golden.inputs
    g = torch.Generator().manual_seed(3)
    pal = torch.where(torch.rand(3, 64, generator=g) < 0.6, torch.randint(0, 12, (3, 64), generator=g), 12)
    cells = torch.randint(0, 16, (3, 256), generator=g)
    cells[2, 200:] = 16
    geo, c = torch.rand(3, 4, generator=g), torch.randn(3, 1152, generator=g)
    return pal, cells, geo, c, torch.tensor([True, False, True])


def test_loss_grads_and_draws():
    net = weights(N.SceneNet(ARCH)).train()
    assert N.Arch.of(net.state_dict()) == ARCH
    pal, cells, geo, c, keep = inputs()
    for i, (rate, cc) in enumerate(((None, c), (0.5, c), (1.0, None))):
        net.zero_grad()
        lp, lc = N.loss(net, pal, cells, geo, cc, keep, g=torch.Generator().manual_seed(20 + i), rate=rate)
        (lp + lc).backward()
        for x, y in zip((lp.detach(), lc.detach(), net.pos.grad, net.opal.weight.grad), GOLD[f"loss{i}"]):
            eq(x, y)
    net.eval()
    for i, (cc, sched) in enumerate(((c, "pow:2"), (None, "sq"))):
        for x, y in zip(N.draw(net, cells, geo, cc, keep, temp=0.9, seed=4, steps=8, sched=sched), GOLD[f"draw{i}"]):
            eq(x, y)
    assert N.plan_stats(cells, 16) == GOLD["plan_stats"]
    eq(N.kmeans(torch.randn(200, 3, generator=torch.Generator().manual_seed(9)), 12), GOLD["kmeans"])


def test_recipe_loads():
    r = config.load("pad/gen/recipes/scene_prior.toml", TR.Train)
    assert r.arch == N.Arch(d=256, layers=6, nk=1024, pk=1024) and len(r.sets) == 4 and r.cond == "cap"
