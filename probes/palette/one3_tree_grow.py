"""Grow a one3 checkpoint into arch.tree (the plan levels' heads as hierarchical softmaxes over PCA trees, TreeHead):
every tensor but the flat plan heads carries over, each level's tree is built from its centres (pca_tree()), and each
TreeHead is fitted to its flat parent by distillation, so the fork starts as near its parent as the tree family allows.

A tree head cannot copy a flat head's weights (a code's log-probability is a sum of log-sigmoids down its path, not a
linear readout), and a zero head would start every level at uniform and send the trunk a large gradient it never
needed. So the parent is run on training rows at phase A states (hide() at the recipe's clock, front share and plan
drop: where the plan loss reads), each level's head input is kept at its hidden cells with the flat head's logits, and
the tree head is fitted on them by cross-entropy against the flat head's probabilities (= KL to the parent plus a
constant). The net and its EMA are each fitted to their own flat heads. On a held-out 5% of the cells it prints each
level's KL(flat || tree) and both heads' CE on the true codes: what the fork gives up at step 0.
The optimiser's moments follow their parameters by name; the tree heads start without moments (one3_grow.py's rule).

    env -u PYTHONPATH HF_HUB_OFFLINE=1 python probes/palette/one3_tree_grow.py OLD.pt NEW.pt \
        [--recipe pad/gen/recipes/one3_words.toml] [--set ...] [--rows 12000] [--cells 150000]
"""
import argparse
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402
from one3_grow import groups  # noqa: E402  (probes/palette, this script's folder)


@torch.no_grad()
def cells(net, D, r, rows, cap, seed=0, bs=16):
    """-> per level (inputs (n, d) fp16, flat logits (n, K + 1) fp16, true codes (n,)) at its hidden cells, up to CAP
    cells a level, over ROWS training rows at phase A states"""
    a, dev = net.arch, next(net.parameters()).device
    ks = [*a.pyr, a.pk]
    got = [[] for _ in ks]
    hooks = [h.register_forward_hook(lambda mod, i, o, j=j: got[j].append((i[0], o)))
             for j, (_, h, _) in enumerate(net.levels())]
    out = [[] for _ in ks]
    n = [0] * len(ks)
    rng = np.random.default_rng(seed)
    for i in range(0, len(rows), bs):
        rs = rows[i:i + bs]
        m, pal, sig, taste, geo, plan = D.batch(rs, rng)
        if D.caps is not None:
            sig = D.caption_words(rs, rng)
        sig = sig * torch.from_numpy(rng.random(len(rs)) >= r.sig_drop).to(dev).view(-1, *[1] * (sig.dim() - 1))
        x, palx, planx, use = O.hide(m, pal, rng, r.rp, r.pe, plan, r.pp, a.pk, a.pyr, a.pyr_w, a.pal_w, 1.0,
                                     r.pal_joint, r.front)
        drop = torch.from_numpy(rng.random(len(rs)) < r.plan_drop).to(dev)[:, None, None]
        planx = [torch.where(drop & (q != k + 1), k + 2, qx) for q, qx, k in zip(plan, planx, ks)]
        for g in got:
            g.clear()
        with torch.autocast(dev.type, O.amp_dtype(dev.type), enabled=dev.type == "cuda"):
            net(x, palx, sig, taste, geo, planx)
        for j, (k, q, qx) in enumerate(zip(ks, plan, planx)):
            if n[j] >= cap:
                continue
            h, lg = got[j][0]
            hid = (qx == k + 2) & use[2][:, None, None]
            out[j].append((h[hid].half(), lg[hid].half(), q[hid].clamp(max=k)))
            n[j] += int(hid.sum())
    for hk in hooks:
        hk.remove()
    return [tuple(torch.cat(v)[:cap] for v in zip(*o)) for o in out]


def fit(head, h, lg, steps=3000, bs=4096, lr=3e-3, seed=0):
    """fits HEAD (a TreeHead, its tree set) to the flat logits LG on inputs H by CE against softmax(LG); -> the held-out
    5%'s (KL(flat || tree), the flat head's CE, the tree's CE) on the true codes, which fit() gets last in LG's place"""
    g = torch.Generator(device=h.device).manual_seed(seed)
    perm = torch.randperm(len(h), generator=g, device=h.device)
    nv = max(1, len(h) // 20)
    va, tr = perm[:nv], perm[nv:]
    opt = torch.optim.Adam(head.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        b = tr[torch.randint(len(tr), (min(bs, len(tr)),), generator=g, device=h.device)]
        p = lg[b].float().softmax(-1)
        lo = -(p * head(h[b].float())).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        lo.backward()
        opt.step()
        sched.step()
    return va


@torch.no_grad()
def report(head, h, lg, y, va):
    lt, lf = head(h[va].float()), lg[va].float().log_softmax(-1)
    kl = (lf.exp() * (lf - lt)).sum(-1).mean()
    return float(kl), float(F.nll_loss(lf, y[va])), float(F.nll_loss(lt, y[va]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_words.toml")
    ap.add_argument("--set", action="append", default=[], help="as one3's, applied to both recipes")
    ap.add_argument("--rows", type=int, default=12000, help="training rows run through the parent")
    ap.add_argument("--cells", type=int, default=150000, help="hidden cells kept a level")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--data", default="", help="the v3 folder, if not the recipe's")
    ap.add_argument("--bench", action="store_true", help="the bench's held rows in place of training rows: a check on "
                    "a machine that holds only the bench's maps")
    a = ap.parse_args()
    t0 = time.time()
    old_r = config.load(a.recipe, O.Train, a.set)
    new_r = config.load(a.recipe, O.Train, [*a.set, "train.arch.tree=true"])
    assert old_r.arch.pyr and not old_r.arch.tree
    from pad.util import device
    dev = torch.device(device())
    D = O.Data(a.data or old_r.data, dev, old_r.rej, plan=True, pyr=old_r.arch.pyr, pk=old_r.arch.pk,
               text=old_r.text, pw=tuple(old_r.pw), words=old_r.words)
    if old_r.crop_text:
        D.crops()
    if D.caps is not None:
        from pad.gen.words import Encoder
        D.words_pool()
        D.enc = Encoder(dev)
        D.lean(old_r.cap_share)
    rows = O.bench(D)[:a.rows] if a.bench else D.draw(np.random.default_rng(12345), a.rows)
    ck = torch.load(a.old, map_location="cpu", weights_only=False)
    print(f"{a.old}: step {ck['step']} ({ck['t'] / 60:.0f} train-min); {len(rows)} training rows", flush=True)
    torch.manual_seed(0)
    old_net, new_net = O.Net(old_r.arch), O.Net(new_r.arch)
    new_net.set_tree([*D.lv, D.cen])
    flat = {n for n in old_net.state_dict() if n.startswith(("phead.", "pyrhead."))}
    tree = {n for n in new_net.state_dict() if n.startswith(("phead.", "pyrhead."))}
    for key, pre in (("net", ""), ("ema", "module.")):
        sd = {k.removeprefix(pre): v for k, v in ck[key].items() if k != "n_averaged"}
        old_net.load_state_dict(sd)
        old_net.eval().to(dev)
        got = cells(old_net, D, old_r, rows, a.cells)
        old_net.cpu()
        new_sd = new_net.state_dict()
        for (_, head, k), (h, lg, y), name in zip(new_net.levels(), got, [f"{s}x{s}" for s in
                                                                          [1 << i for i in range(len(got) - 1)]] + ["plan16"]):
            head.to(dev).train()
            for p in head.parameters():  # from uniform: each node's fit is a logistic regression
                torch.nn.init.zeros_(p)
            va = fit(head, h.to(dev), lg.to(dev), a.steps)
            kl, cf, ct = report(head.eval(), h.to(dev), lg.to(dev), y.to(dev), va)
            print(f"{key} {name}: {len(h)} cells, KL(flat || tree) {kl:.4f} nats; CE on the true codes, flat {cf:.4f}, "
                  f"tree {ct:.4f} ({ct - cf:+.4f})", flush=True)
            head.cpu()
        tsd = {n: v.clone() for n, v in new_net.state_dict().items() if n in tree}
        keep = {n: v for n, v in sd.items() if n not in flat}
        assert set(keep) | set(tsd) == set(new_sd), set(new_sd) ^ (set(keep) | set(tsd))
        full = keep | tsd
        ck[key] = full if key == "net" else {f"module.{n}": v for n, v in full.items()} | {
            "n_averaged": ck["ema"]["n_averaged"]}
    old_names = [n for g in groups(old_net, old_r.head_lr) for n in g]
    new_groups = groups(new_net, new_r.head_lr)
    new_ix = {n: i for i, n in enumerate(n for g in new_groups for n in g)}
    ck["opt"]["state"] = {new_ix[old_names[int(j)]]: st for j, st in ck["opt"]["state"].items()
                          if old_names[int(j)] in new_ix}
    start = 0
    for pg, g in zip(ck["opt"]["param_groups"], new_groups):
        pg["params"] = list(range(start, start + len(g)))
        start += len(g)
    torch.save(ck, a.new)
    print(f"tree grow: {len(flat)} flat head tensors out, {len(tree)} tree head tensors in; {a.new} "
          f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
