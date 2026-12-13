"""pad.gen.edgecol.train's recipes and fork (the data path's parity against l4_ar is probes/palette/edgecol_train_parity.py,
on the card)."""
import dataclasses

import numpy as np
import pytest
import torch

from pad.gen import config
from pad.gen.edgecol import data as Dn
from pad.gen.edgecol import nets as N
from pad.gen.edgecol import train as TR

SMALL = dict(d=48, depth=1, w=16, pk=16, nl=4, self_cond=True, cnt=True, det=False, cover=False)


@pytest.mark.parametrize("name", ["a", "b"])
def test_recipes_load(name):
    r = config.load(f"pad/gen/recipes/edgecol_{name}.toml", TR.Train)
    assert r.model == name and isinstance(r.arch, N.Arch) and r.betas == (0.9, 0.95)
    with pytest.raises(ValueError, match="no such key"):
        config.load(f"pad/gen/recipes/edgecol_{name}.toml", TR.Train, ["train.arch.nope=1"])


def test_fork_pads_the_stem(tmp_path):
    torch.manual_seed(0)
    old = N.LinkNet(N.Arch(**SMALL, regf=False))
    ema = torch.optim.swa_utils.AveragedModel(old)
    torch.save({"net": old.state_dict(), "ema": ema.state_dict(), "step": 5, "t": 60.0}, tmp_path / "ck.pt")
    new = N.LinkNet(N.Arch(**SMALL, regf=True))
    TR.fork(new, torch.optim.swa_utils.AveragedModel(new), str(tmp_path / "ck.pt"))
    w, w0 = new.stem.weight, old.stem.weight
    assert torch.equal(w[:, :w0.shape[1]], w0) and not w[:, w0.shape[1]:].any()
    assert all(torch.equal(p, old.state_dict()[k]) for k, p in new.state_dict().items() if k != "stem.weight")


def test_canvas_windows():
    maps = [np.arange(70 * 90, dtype=np.uint8).reshape(70, 90) % 61, np.ones((9, 30), np.uint8)]
    tk, ins, _ = Dn.canvas(maps, np.random.default_rng(3))
    assert ins[0].all() and ins[1, :8, :30].all() and ins[1].sum() == 8 * 30  # odd sides cut to even
    assert (tk[1][ins[1]] == 1).all() and not tk[1][~ins[1]].any()
    assert dataclasses.is_dataclass(TR.Train)
