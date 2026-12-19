"""Warm-start a tapered pyramid from a one3 checkpoint with 1024 codes a level. The trunk, palette, pixel and 16 x 16
plan weights carry over; each coarse level's new embedding and head rows come from the old codes they cover (an old
code goes to the new centre nearest its own centre): the embedding is the members' mean, the head row the members'
mean with the members' log-sum-exp as bias, so a new code starts at the old head's grouped probability. CLEAR, OUT
and hidden rows carry over. The changed tensors lose their Adam moments (re-initialised at the first step).

    .venv/bin/python probes/palette/one3_retaper.py OLD.pt NEW.pt --data scratchpad/v3 --pyr 32 64 256 512
"""
import argparse

import numpy as np
import torch
from torch.nn import functional as F


def retaper(sd, lv_old, lv_new, pre=""):
    """sd: a net (or EMA, PRE 'module.') state dict, changed in place; lv_*: per level (K, D) unit centres"""
    for i, (a, b) in enumerate(zip(lv_old, lv_new)):
        ka, kb = len(a), len(b)
        if ka == kb:
            continue
        grp = (a @ b.T).argmax(1)                                 # old code -> new code
        e, w, bias = sd[f"{pre}pyr.{i}.weight"], sd[f"{pre}pyrhead.{i}.weight"], sd[f"{pre}pyrhead.{i}.bias"]
        ne, nw, nb = e.new_zeros(kb + 3, e.shape[1]), w.new_zeros(kb + 1, w.shape[1]), bias.new_full((kb + 1,), -30.0)
        for j in range(kb):
            m = grp == j
            if m.any():
                ne[j], nw[j], nb[j] = e[:ka][m].mean(0), w[:ka][m].mean(0), bias[:ka][m].logsumexp(0)
            else:  # no old centre is nearest: a small random row, never chosen at the start
                ne[j] = e[:ka].std() * torch.randn_like(ne[j])
        ne[kb:], nw[kb], nb[kb] = e[ka:], w[ka], bias[ka]       # CLEAR, OUT, hidden; the head's CLEAR
        sd[f"{pre}pyr.{i}.weight"], sd[f"{pre}pyrhead.{i}.weight"], sd[f"{pre}pyrhead.{i}.bias"] = ne, nw, nb
        print(f"level {i}: {ka} -> {kb} codes, {int(torch.bincount(grp, minlength=kb).eq(0).sum())} new codes empty")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--data", default="scratchpad/v3")
    ap.add_argument("--pyr", type=int, nargs="+", required=True)
    a = ap.parse_args()
    ck = torch.load(a.old, map_location="cpu", weights_only=False)
    old = ck["recipe"]["arch"]["pyr"]
    ld = lambda k, s: F.normalize(torch.from_numpy(np.load(f"{a.data}/pyr_k{k}_s{s}.npy")).float(), dim=-1)  # noqa
    lo, ln = [ld(k, 2 ** i) for i, k in enumerate(old)], [ld(k, 2 ** i) for i, k in enumerate(a.pyr)]
    names = list(ck["net"])
    retaper(ck["net"], lo, ln)
    retaper(ck["ema"], lo, ln, "module.")
    # the optimiser's state is keyed by a parameter's place in its groups; one3 builds them from named_parameters()
    # order (the heads last with head_lr), so the place of a changed tensor is found the same way
    params = [n for n in names if not n.startswith("pyrhead.")] + [n for n in names if n.startswith("pyrhead.")]
    if len(ck["opt"]["param_groups"]) == 1:
        params = names
    changed = {f"pyr.{i}.weight" for i, (x, y) in enumerate(zip(old, a.pyr)) if x != y}
    changed |= {f"pyrhead.{i}.{t}" for i, (x, y) in enumerate(zip(old, a.pyr)) if x != y for t in ("weight", "bias")}
    for j, n in enumerate(params):
        if n in changed:
            ck["opt"]["state"].pop(j, None)
    ck["recipe"]["arch"]["pyr"] = list(a.pyr)
    torch.save(ck, a.new)
    print(f"{a.new}: {len(changed)} tensors re-shaped, their Adam moments dropped")


if __name__ == "__main__":
    main()
