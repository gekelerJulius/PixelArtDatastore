"""Critic revision (todo/214 arm 2, owner 2026-12-08): a learned critic chooses which 16 px cells of a finished draw
A redraws. The hole test (todo/211) found hold1 fills 16 px holes indistinguishably from real given real context
(C2ST 0.502) and is caught only at layout scale, where its draws end short on regions (138 against 149, part 32).
So: draw the window (deploy draw), colour it with B, let a critic map say where it looks drawn, hide the links of the
worst cell(s), let A redraw them in its own context (draw_a's known + init, the hole test's 32-step draw), repeat.

The critic is a ConvNeXt-T on RGB (as grpo.py's), fully convolutional: its 768-channel features at stride 32 on the
2x-upsampled 64 px window are a 4 x 4 map of 16 px cells, a 1x1 conv gives each a logit and the window's logit is
their mean (trained real vs drawn on the pick7 pool, never the bench). Arms, paired on the same first draws:

* none: the plain deploy read (eval.evaluate on the same seed reads the same links);
* random: the same number of cells redrawn, chosen at random (more iteration alone);
* critic: the critic's worst cells.

critic beats random by 0.2 DINO or more on 4 seeds, with regions toward real's: the critic sees where the layout
fails, and a trained revision is worth building. critic ~ random < none: redrawing helps, the choice does not.
Neither: own context is the problem (the hole test had real context), and revision cannot fix it locally.


    python probes/palette/critic_revise.py A.pt B.pt --out DIR [--seeds 100,200,300,400] [--rounds 4] [--cells 1]
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np

sys.path[:0] = ["."]
CELL = 16  # px a critic cell: stride 32 on the 2x-upsampled window


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a"), ap.add_argument("b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="100,200,300,400")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cells", type=int, default=1, help="cells redrawn a window a round")
    ap.add_argument("--pool", default="scratchpad/pick7")
    ap.add_argument("--crit-steps", type=int, default=3000)
    ap.add_argument("--arms", default="none,random,critic")
    args = ap.parse_args()
    import timm
    import torch
    from sklearn.metrics import roc_auc_score
    from pad.gen.colour import from_oklab
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    from pad.gen.judges import Judges
    F_ = torch.nn.functional
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    bench = E.load_bench(dev)
    btk, bins, bpv, bpl = bench["btk"], bench["bins"], bench["bpv"], bench["bpl"]
    A, sa = E.load_net(args.a, dev)
    B, _ = E.load_net(args.b, dev)
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])
    G, nl = btk.shape[1], A.arch.nl
    v, allow = N.valid(btk, nl), N.colstats(btk)

    def render(tk, pv):  # grpo.render: tokens -> (b, 3, G, G) uint8 by each window's Oklab palette, 0 outside
        tk = torch.as_tensor(tk, device=dev).long()
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=N.OUTT - 1)]
        rgb = ((from_oklab(lab) + 1) / 2).clamp(0, 1) * 255
        return torch.where((tk != N.OUTT)[..., None], rgb, 0).round().byte().permute(0, 3, 1, 2)

    # the critic map: ConvNeXt-T features -> 1x1 conv -> (b, 4, 4) cell logits; trained on their mean
    torch.manual_seed(0)
    body = timm.create_model("convnext_tiny", pretrained=True, num_classes=0, global_pool="").to(dev)
    head = torch.nn.Conv2d(body.num_features, 1, 1).to(dev)
    c = body.pretrained_cfg
    mean, std = (torch.tensor(x, device=dev)[:, None, None] for x in (c["mean"], c["std"]))

    def cmap(x):
        x = (x.float().repeat_interleave(2, 2).repeat_interleave(2, 3) / 255 - mean) / std
        return head(body(x))[:, 0]

    def score(x):
        body.eval()
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            return torch.cat([cmap(x[j:j + 128]).float() for j in range(0, len(x), 128)])

    cpath = f"{args.out}/critic.pt"
    P = np.load(f"{args.pool}/draws.npz")
    ppv = torch.as_tensor(P["tpv"], device=dev)
    Xr, Xf = render(P["tm"], ppv).cpu(), render(P["fm"], ppv).cpu()
    ntr = len(Xr) - 256
    if os.path.exists(cpath):
        sd = torch.load(cpath, map_location=dev)
        body.load_state_dict(sd["body"]), head.load_state_dict(sd["head"])
        print(f"critic from {cpath}: held AUC {sd['auc']:.3f}", flush=True)
    else:
        opt = torch.optim.AdamW(list(body.parameters()) + list(head.parameters()), 1e-4, weight_decay=0.05)
        g = torch.Generator().manual_seed(0)
        best, bsd = -1.0, None
        for s in range(1, args.crit_steps + 1):
            body.train()
            i = torch.randint(ntr, (16,), generator=g)
            x = torch.cat([Xf[i], Xr[torch.randint(ntr, (16,), generator=g)]]).to(dev)
            x = torch.rot90(x, int(torch.randint(4, (1,), generator=g)), (2, 3))
            x = x.flip(3) if torch.rand(1, generator=g) < 0.5 else x
            y = torch.cat([torch.ones(16), torch.zeros(16)]).to(dev)
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                loss = F_.binary_cross_entropy_with_logits(cmap(x).float().mean((1, 2)), y)
            opt.zero_grad(), loss.backward(), opt.step()
            if s % 250 == 0:
                sf, sr = (score(X[ntr:].to(dev)).mean((1, 2)).cpu().numpy() for X in (Xf, Xr))
                auc = float(roc_auc_score(np.r_[np.ones(len(sf)), np.zeros(len(sr))], np.r_[sf, sr]))
                print(f"critic step {s}: held AUC {auc:.3f}", flush=True)
                if auc > best:
                    best, bsd = auc, {"body": {k: t.clone() for k, t in body.state_dict().items()},
                                      "head": {k: t.clone() for k, t in head.state_dict().items()}}
        body.load_state_dict(bsd["body"]), head.load_state_dict(bsd["head"])
        torch.save({**bsd, "auc": best}, cpath)
        print(f"critic: best held AUC {best:.3f}", flush=True)

    def colour(lk, seed):
        return torch.cat([D.draw_b(B, bpv[i:i + 64], bins[i:i + 64], allow[i:i + 64], bpl[i:i + 64], lk[i:i + 64],
                                   D.BDraw(), seed=i + seed) for i in range(0, len(btk), 64)])

    def cells_to_hide(sc):
        """(b, 4, 4) cell scores -> (b, G, G, nl) bool: the links of the top `cells` cells (inside the window)"""
        n = G // CELL
        inside = torch.nn.functional.avg_pool2d(bins[:, None].float(), CELL)[:, 0] > 0.25
        sc = sc.masked_fill(~inside, -1e9).flatten(1)
        top = sc.topk(args.cells, 1).indices
        m = torch.zeros(len(sc), n * n, dtype=torch.bool, device=dev).scatter_(1, top, True).view(-1, n, n)
        m = m.repeat_interleave(CELL, 1).repeat_interleave(CELL, 2)
        return m[..., None] & v

    spec = E.Spec(a=D.ADraw(revise=0.3))
    redraw = D.ADraw(steps=32, sched="sq", revise=0.3)  # hole_ladder's draw for a 16 px hole
    res = {}
    for arm in args.arms.split(","):
        rows, name = [], arm
        for seed in (int(x) for x in args.seeds.split(",")):
            out = f"{args.out}/{name}_s{seed}"
            if os.path.exists(f"{out}/metrics.json"):
                rows.append(json.load(open(f"{out}/metrics.json")))
                print(f"{name} seed {seed} (cached)", flush=True)
                continue
            with torch.no_grad():
                lk = torch.cat([D.draw_a(A, btk[i:i + 64], bpl[i:i + 64], spec.a, seed=i + seed, pv=bpv[i:i + 64])
                                for i in range(0, len(btk), 64)])  # eval.evaluate's own draw
                cg = torch.Generator(dev).manual_seed(seed + 17)
                for rnd in range(args.rounds if arm != "none" else 0):
                    sc = (score(render(colour(lk, seed + 1000 * rnd), bpv)) if arm == "critic"
                          else torch.rand(len(btk), G // CELL, G // CELL, generator=cg, device=dev))
                    hid = cells_to_hide(sc)
                    lk = torch.cat([D.draw_a(A, btk[i:i + 64], bpl[i:i + 64], redraw, seed=7919 * (rnd + 1) + seed + i,
                                             pv=bpv[i:i + 64], known=(v & ~hid)[i:i + 64], init=lk[i:i + 64])
                                    for i in range(0, len(btk), 64)])
            m = E.evaluate(A, B, bench, J, dataclasses.replace(spec, seed=seed), out, links=lk).metrics
            rows.append(m)
            print(f"{name} seed {seed}: " + E.line(m), flush=True)
        res[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if not isinstance(rows[0][k], str)}
        res[name]["dino_per_seed"] = [r["dino_fd32"] for r in rows]
        print(f"mean {name}: " + E.line(res[name]), flush=True)
    json.dump({"a": [args.a, sa], "b": args.b, "rounds": args.rounds, "cells": args.cells, "arms": res},
              open(f"{args.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
