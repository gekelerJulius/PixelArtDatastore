# Would a two-stage scene prior help: regions on the 16 x 16 plan grid first (an A for plans), then one code a region
# (a B for plans)? (owner 2026-11-23, part 24.) The oracle read: the real plan's regions (4-connected cells of one code)
# given, the current prior fills each region with one code, sampled from the mean log-prob of its cells, regions in
# random order on the pow:2 schedule, the deploy sampler's temperatures. Against the same prior's plain draw of the
# cells, both with the real palette. A region may not take a code of a committed neighbouring region: a region boundary
# is a change, as a B for plans would read its links (unconstrained, neighbours merged: 15 distinct codes, c2st 0.90). If the region fill's plan c2st sits near 0.5, a region stage is worth its build (its
# ceiling, if it draws real regions); if near the plain draw's, the tell is not the regions, and the stage is waste.
#   taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/prior_regions.py
import os
import sys

import numpy as np

sys.path[:0] = [".", "probes/palette"]


def regions(cells, PK):
    """(b, 256) codes -> (b, 256) region ids, 4-connected cells of one code, -1 outside"""
    from scipy import ndimage
    out = np.full(cells.shape, -1, np.int64)
    for k, c in enumerate(cells.reshape(-1, 16, 16)):
        lab, n = np.zeros((16, 16), np.int64), 0
        for v in np.unique(c[c != PK]):
            l, m = ndimage.label(c == v)
            lab[l > 0] = l[l > 0] + n
            n += m
        out[k] = lab.ravel() - 1
    return out


def fill(net, P, pal, cells, rid, geo, c, keep, seed=1, steps=32, cold=(0.8, 0.3)):
    """the prior's codes, one a region: each step the next regions in a random order take a code from the mean log-prob
    of their cells given everything committed so far"""
    import torch
    b = len(cells)
    g = torch.Generator().manual_seed(seed)
    nr = int(rid.max()) + 1
    rid = torch.from_numpy(rid)
    cur = torch.where(cells == P.PK, P.PK, P.CMASK)
    n = torch.tensor([int(r.max()) + 1 for r in rid])
    rank = torch.rand(b, nr, generator=g).masked_fill(torch.arange(nr)[None] >= n[:, None], 2).argsort(1).argsort(1)
    u = torch.arange(1, steps + 1) / steps
    cum = torch.cat([torch.zeros(b, 1, dtype=torch.long),
                     torch.minimum(torch.maximum((n[:, None] * u ** 2).round().long(), torch.arange(1, steps + 1)), n[:, None])], 1)
    idx = rid.clamp(min=0)
    adj = torch.zeros(b, nr, nr)  # regions sharing a 4-neighbour edge
    g2 = rid.view(b, 16, 16)
    for a_, b_ in ((g2[:, :, :-1], g2[:, :, 1:]), (g2[:, :-1], g2[:, 1:])):
        m = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
        bi = torch.arange(b)[:, None, None].expand_as(a_)[m]
        adj[bi, a_[m], b_[m]] = 1
        adj[bi, b_[m], a_[m]] = 1
    rc = torch.full((b, nr), -1)
    for k in range(steps):
        _, lc = net(pal, cur, geo, c, keep)
        t = torch.where(cum[:, k] < cold[1] * n, cold[0], 1.0)[:, None, None]
        lsm = (lc.float() / t).log_softmax(-1) * (rid >= 0)[..., None]
        s = torch.zeros(b, nr, lsm.shape[-1]).scatter_add_(1, idx[..., None].expand_as(lsm), lsm)
        cnt = torch.zeros(b, nr).scatter_add_(1, idx, (rid >= 0).float()).clamp(min=1)
        oh = torch.zeros(b, nr, s.shape[-1]).scatter_(2, rc.clamp(min=0)[..., None], (rc >= 0).float()[..., None])
        s = (s / cnt[..., None]).masked_fill(torch.bmm(adj, oh) > 0, -1e9)
        x = torch.multinomial(s.softmax(-1).flatten(0, 1), 1, generator=g).view(b, nr)
        sel = (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
        rc = torch.where(sel, x, rc)
        at = sel.gather(1, idx) & (rid >= 0)
        cur = torch.where(at, x.gather(1, idx), cur)
    return cur


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    import scene_prior as SP
    from pad.gen import prior as P
    from pad.gen.judges import c2st
    from plan_prior import plan_stats
    from prior_c2st import plan_feats
    torch.set_num_threads(12)
    torch.set_grad_enabled(False)
    S = SP.Data()
    net, KC = P.load("scratchpad/scene_prior/cap", "cpu")
    held = np.flatnonzero(S.held)[:512]
    pal, cells, geo, c, _ = S.batch(held, KC, "cpu", np.random.default_rng(5), full=True)
    on = torch.ones(len(held), dtype=torch.bool)
    rid = regions(cells.numpy(), P.PK)
    PKC = np.load("scratchpad/plan_k1024_s64.npy").astype(np.float32)
    PKC /= np.linalg.norm(PKC, axis=1, keepdims=True)
    d = PKC.shape[1]
    qr = plan_feats(cells.numpy(), PKC, SP.PK)
    sl = [slice(i, i + 128) for i in range(0, len(held), 128)]
    hide = lambda s: torch.cat([torch.zeros(len(cells[s]), P.NS, dtype=torch.bool), torch.ones(len(cells[s]), P.NCELL, dtype=torch.bool)], 1)
    arms = {"plain (real pal)": lambda s: P.redraw(net, pal[s], cells[s], hide(s), geo[s], c[s], on[s], seed=1)[1],
            "real regions": lambda s: fill(net, P, pal[s], cells[s], rid[s], geo[s], c[s], on[s]),
            "plain T1": lambda s: P.redraw(net, pal[s], cells[s], hide(s), geo[s], c[s], on[s], seed=1, cold=(1.0, 0.0))[1],
            "real regions T1": lambda s: fill(net, P, pal[s], cells[s], rid[s], geo[s], c[s], on[s], cold=(1.0, 0.0))}
    if os.environ.get("ONLY_T1"):
        arms = {k: v for k, v in arms.items() if k.endswith("T1")}
    print(f"real: distinct {plan_stats(cells)[1]:.1f}, equal neighbours {plan_stats(cells)[2]:.3f}, "
          f"regions {np.mean([r.max() + 1 for r in rid]):.1f} a window", flush=True)
    lab, grp = np.r_[np.zeros(len(held)), np.ones(len(held))], np.tile(np.arange(len(held)), 2)
    for name, f in arms.items():
        dc = torch.cat([f(s) for s in sl])
        X = np.r_[qr, plan_feats(dc.numpy(), PKC, SP.PK)]
        _, dist, eq = plan_stats(dc)
        print(f"  {name:16s} distinct {dist:.1f}  equal neighbours {eq:.3f}  " + "  ".join(
            f"c2st {g} {roc_auc_score(lab, c2st(X[:, ix], lab, grp)):.3f}" for g, ix in
            (("all", slice(None)), ("codes", slice(0, 2 * d)), ("counts", slice(2 * d, None)))), flush=True)


if __name__ == "__main__":
    main()
