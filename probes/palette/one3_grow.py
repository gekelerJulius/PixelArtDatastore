"""Grow a one3 checkpoint into a recipe whose net has more tensors (one3_add_soft, generalised): every weight the old
net has carries over, the new ones keep their init (a module made last and zero at its output, such as arch.detail's
dout, so the grown net reads exactly as its parent until they learn), and the optimiser's moments follow their
parameters by name (the new tensors start without moments; one3 groups the coarse heads apart, so a new parameter
would shift every later index).

    .venv/bin/python probes/palette/one3_grow.py OLD.pt NEW.pt --old pad/gen/recipes/one3_pyr11.toml \
        --recipe pad/gen/recipes/one3_pyr12.toml
"""
import argparse
import sys

import torch

sys.path[:0] = ["."]
from pad.gen import config
from pad.gen import one3 as O


def groups(net, head_lr):
    """-> [[name]] in one3.main's optimiser groups' order"""
    heads = {n for n, _ in net.named_parameters() if n.startswith("pyrhead.")} if head_lr else set()
    g = [[n for n, _ in net.named_parameters() if n not in heads]]
    return g + ([[n for n, _ in net.named_parameters() if n in heads]] if heads else [])


def grow(ck, old_r, new_r):
    """-> CK (a one3 checkpoint under OLD_R) with NEW_R's net: added tensors at their init, moments remapped"""
    torch.manual_seed(0)
    old_net, new_net = O.Net(old_r.arch), O.Net(new_r.arch)
    sd = new_net.state_dict()
    assert set(ck["net"]) <= set(sd), f"the old net has tensors the new one lacks: {set(ck['net']) - set(sd)}"
    sd.update(ck["net"])
    ck["net"] = sd
    esd = {f"module.{k}": v for k, v in new_net.state_dict().items()}
    esd.update(ck["ema"])
    ck["ema"] = esd
    old_names = [n for g in groups(old_net, old_r.head_lr) for n in g]
    new_groups = groups(new_net, new_r.head_lr)
    new_ix = {n: i for i, n in enumerate(n for g in new_groups for n in g)}
    ck["opt"]["state"] = {new_ix[old_names[int(j)]]: st for j, st in ck["opt"]["state"].items()}
    start = 0
    for pg, g in zip(ck["opt"]["param_groups"], new_groups):
        pg["params"] = list(range(start, start + len(g)))
        start += len(g)
    added = [n for n in new_ix if n not in set(old_names)]
    return ck, added, sum(new_net.get_parameter(n).numel() for n in added)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--old-recipe", "--old", dest="old_recipe", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--set", action="append", default=[], help="as one3's, applied to both recipes")
    a = ap.parse_args()
    ck = torch.load(a.old, map_location="cpu", weights_only=False)
    ck, added, n = grow(ck, config.load(a.old_recipe, O.Train, a.set), config.load(a.recipe, O.Train, a.set))
    print(f"added {len(added)} tensors, {n / 1e6:.2f}M params: {', '.join(added)}")
    torch.save(ck, a.new)


if __name__ == "__main__":
    main()
