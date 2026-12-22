"""Grow a one3 checkpoint into a recipe whose net has more tensors (one3_add_soft, generalised): every weight the old
net has carries over, the new ones keep their init (a module made last and zero at its output, such as arch.detail's
dout, so the grown net reads exactly as its parent until they learn), and the optimiser's moments follow their
parameters by name (the new tensors start without moments; one3 groups the coarse heads apart, so a new parameter
would shift every later index). A deeper trunk (arch.depth a multiple of the old one) interleaves new blocks that start
as the identity (deepen()), function-preserving as Net2Net's deeper nets (Chen et al. 2016, arXiv 1511.05641).

    .venv/bin/python probes/palette/one3_grow.py OLD.pt NEW.pt --old pad/gen/recipes/one3_pyr11.toml \
        --recipe pad/gen/recipes/one3_pyr12.toml
"""
import argparse
import dataclasses as dc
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


def deepen(ck, old_r, depth):
    """-> (CK with its trunk DEPTH blocks deep, the old recipe at that depth): old block i becomes block i * k (k =
    DEPTH / the old depth) and the blocks between are new, with their attention and MLP output layers zero, so each is
    the identity on the residual stream and the deeper net reads exactly as its parent (as adaLN-Zero and arch.detail's
    dout start). The per-block tables follow their blocks: a new block's word bias copies the old block before it (it
    opens the words as its neighbour does once its output learns), its adaLN row starts at zero. The optimiser's moments
    follow their parameters; the new rows and tensors start without any"""
    old_d = old_r.arch.depth
    assert depth % old_d == 0, f"depth {depth} is not a multiple of the old {old_d}"
    k = depth // old_d
    deep_r = dc.replace(old_r, arch=dc.replace(old_r.arch, depth=depth))
    torch.manual_seed(0)
    old_net, new_net = O.Net(old_r.arch), O.Net(deep_r.arch)
    ren = lambda n: f"blocks.{int(n.split('.')[1]) * k}.{n.split('.', 2)[2]}" if n.startswith("blocks.") else n
    rows = torch.arange(old_d) * k  # the old blocks' rows in the per-block tables

    def table(name, new, old):
        if name == "wbias":
            return old.repeat_interleave(k, 0)
        if name == "ada_blk":
            out = torch.zeros_like(new)
            out[rows] = old
            return out
        return None

    def carry(src, prefix=""):
        sd = {f"{prefix}{n}": v.clone() for n, v in new_net.state_dict().items()}
        for j in range(depth):
            if j % k:
                for t in ("o.weight", "o.bias", "mlp.2.weight", "mlp.2.bias"):
                    sd[f"{prefix}blocks.{j}.{t}"].zero_()
        for n, v in src.items():
            b = n.removeprefix(prefix)
            if n == "n_averaged" or not n.startswith(prefix):
                sd[n] = v
                continue
            t = table(b, sd[n], v)
            sd[f"{prefix}{ren(b)}"] = v if t is None else t
        return sd

    ck["net"], ck["ema"] = carry(ck["net"]), carry(ck["ema"], "module.")
    old_names = [n for g in groups(old_net, old_r.head_lr) for n in g]
    new_groups = groups(new_net, deep_r.head_lr)
    new_ix = {n: i for i, n in enumerate(n for g in new_groups for n in g)}
    state = {}
    for j, st in ck["opt"]["state"].items():
        n = old_names[int(j)]
        if n in ("wbias", "ada_blk"):
            shape = new_net.get_parameter(n).shape
            st = {key: v if not torch.is_tensor(v) or v.dim() == 0 else
                  torch.zeros(shape, dtype=v.dtype).index_copy(0, rows, v) for key, v in st.items()}
        state[new_ix[ren(n)]] = st
    ck["opt"]["state"] = state
    start = 0
    for pg, g in zip(ck["opt"]["param_groups"], new_groups):
        pg["params"] = list(range(start, start + len(g)))
        start += len(g)
    return ck, deep_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--old-recipe", "--old", dest="old_recipe", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--set", action="append", default=[], help="as one3's, applied to both recipes")
    a = ap.parse_args()
    ck = torch.load(a.old, map_location="cpu", weights_only=False)
    old_r, new_r = config.load(a.old_recipe, O.Train, a.set), config.load(a.recipe, O.Train, a.set)
    if new_r.arch.depth != old_r.arch.depth:  # the deeper trunk first, then any other added tensors as before
        ck, old_r = deepen(ck, old_r, new_r.arch.depth)
        print(f"deepened the trunk to {new_r.arch.depth} blocks, every new one the identity at its start")
    ck, added, n = grow(ck, old_r, new_r)
    print(f"added {len(added)} tensors, {n / 1e6:.2f}M params: {', '.join(added)}")
    torch.save(ck, a.new)


if __name__ == "__main__":
    main()
