"""Warm-start a one3 checkpoint with arch.soft (self-conditioning): every weight carries over, the soft inputs are
made at zero (the forked net reads exactly as its parent until they learn), and the optimiser's moments follow
their parameters by name (the new tensors start without moments; one3 groups the coarse heads apart, so a new
parameter would shift every later index).

    .venv/bin/python probes/palette/one3_add_soft.py OLD.pt NEW.pt --recipe pad/gen/recipes/one3_pyr6.toml
"""
import argparse
import dataclasses
import sys

import torch

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402


def groups(net, head_lr):
    """-> [[name]] in one3.main's optimiser groups' order"""
    heads = {n for n, _ in net.named_parameters() if n.startswith("pyrhead.")} if head_lr else set()
    g = [[n for n, _ in net.named_parameters() if n not in heads]]
    return g + ([[n for n, _ in net.named_parameters() if n in heads]] if heads else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--recipe", required=True)
    a = ap.parse_args()
    r = config.load(a.recipe, O.Train, [])
    old_net, new_net = O.Net(dataclasses.replace(r.arch, soft=False)), O.Net(dataclasses.replace(r.arch, soft=True))
    ck = torch.load(a.old, map_location="cpu", weights_only=False)
    sd = new_net.state_dict()
    sd.update(ck["net"])
    ck["net"] = sd
    esd = {f"module.{k}": v for k, v in new_net.state_dict().items()}
    esd.update(ck["ema"])
    ck["ema"] = esd
    old_names = [n for g in groups(old_net, r.head_lr) for n in g]
    new_groups = groups(new_net, r.head_lr)
    new_ix = {n: i for i, n in enumerate(n for g in new_groups for n in g)}
    ck["opt"]["state"] = {new_ix[old_names[int(j)]]: st for j, st in ck["opt"]["state"].items()}
    start = 0
    for pg, g in zip(ck["opt"]["param_groups"], new_groups):
        pg["params"] = list(range(start, start + len(g)))
        start += len(g)
    added = [n for n in new_ix if n not in set(old_names)]
    print(f"added {len(added)} zero tensors: {', '.join(added)}")
    torch.save(ck, a.new)


if __name__ == "__main__":
    main()
