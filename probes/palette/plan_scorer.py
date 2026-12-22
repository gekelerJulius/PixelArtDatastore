# The plan scorer for best-of-k scene plans (owner end order 2026-11-21, step 3; part 18). The scene prior's draws follow
# the caption at 0.28-0.35 of the reals' gap, so draw k (palette, plan) pairs and keep the one that fits the caption best.
# "Fits" is a CLIP-style contrastive score between a window's (palette codes, plan cells, geo) and its scene caption's
# SigLIP2 text vector: InfoNCE makes it log p(caption | plan) up to a constant, the quantity best-of-k ranks by.
# Data, palette codes and caption composition are scene_prior's (Data, colour_k1024.npy), so it scores the prior's
# own tokens. Trains on the CPU beside the card's trainer: fp32, as bf16 matmuls are slow on this CPU.
# Eval: held windows with a real caption, one per scene, 512; key = held InfoNCE; R@1 / R@5 against chance 1/512.
# usage: taskset -c 8-19 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= SCORER_OUT=scratchpad/plan_scorer TRAIN_S=7200 plan_scorer.py
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault("COND", "cap")
import scene_prior as SP  # noqa: E402

D, L, E = 128, 4, 256


class Scorer(nn.Module):
    """a conv over the 16 x 16 plan cells and a set MLP over the 64 palette slots (a transformer over the 321 tokens ran
    5 s a step on the CPU, this one about 10x less)"""

    def __init__(s):
        super().__init__()
        s.pal, s.cell, s.geo = nn.Embedding(SP.NK + 2, D), nn.Embedding(SP.PK + 2, D), nn.Linear(4, D)
        s.slot = nn.Parameter(torch.randn(SP.NS, D) * 0.02)  # tok.py's lightness-band layout: a slot's place means something
        s.conv = nn.ModuleList(nn.Conv2d(D, D, 3, padding=1) for _ in range(L))
        s.pmlp = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        s.out = nn.Sequential(nn.LayerNorm(3 * D), nn.Linear(3 * D, 2 * D), nn.GELU(), nn.Linear(2 * D, E))
        s.txt = nn.Sequential(nn.Linear(1152, 512), nn.GELU(), nn.Linear(512, E))
        s.scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def plan(s, pal, cells, geo):
        """(b, E) unit vectors of (palette ids, cell ids, geo), the scene prior's token ids"""
        g = s.geo(geo)
        x = (s.cell(cells).view(-1, 16, 16, D) + g[:, None, None]).permute(0, 3, 1, 2)
        for c in s.conv:
            x = x + c(Fn.gelu(x))
        used = (pal != SP.UNUSED).float()[..., None]
        p = (s.pmlp(s.pal(pal) + s.slot) * used).sum(1) / used.sum(1).clamp(min=1)
        return Fn.normalize(s.out(torch.cat([x.mean((2, 3)), x.amax((2, 3)), p], -1)), dim=-1)

    def text(s, c):
        return Fn.normalize(s.txt(c), dim=-1)

    def score(s, pal, cells, geo, c):
        """per-pair score (b,), the logit best-of-k ranks by"""
        return s.scale.exp() * (s.plan(pal, cells, geo) * s.text(c)).sum(-1)


def nce(net, pal, cells, geo, c, rows):
    lo = net.scale.exp() * net.plan(pal, cells, geo) @ net.text(c).T
    same = torch.from_numpy(rows[:, None] == rows[None]) & ~torch.eye(len(rows), dtype=torch.bool)
    lo = lo.masked_fill(same, -1e4)  # another window of the same scene shares the caption: not a negative
    y = torch.arange(len(rows))
    return (Fn.cross_entropy(lo, y) + Fn.cross_entropy(lo.T, y)) / 2, lo


def main():
    from pad.gen import harness
    OUT, TRAIN_S, B = os.environ["SCORER_OUT"], float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "256"))
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    S = SP.Data()
    KC = torch.from_numpy(np.load(os.environ.get("KC", "scratchpad/scene_prior/cap/colour_k1024.npy")))
    tr = np.flatnonzero(~S.held)
    hv = np.flatnonzero(S.held & S.realcap)
    ev = hv[np.unique(S.row[hv], return_index=True)[1]][:512]
    rng, re = np.random.default_rng(0), np.random.default_rng(5)
    EB = S.batch(ev, KC, "cpu", re, full=True)
    net = Scorer()
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, {len(tr)} train windows, {len(ev)} held scenes", flush=True)
    PKC = Fn.normalize(torch.from_numpy(np.load(os.environ.get("PLAN_K", "scratchpad/plan_k1024_s64.npy"))).float(), dim=-1)
    lut = (PKC - PKC.mean(0)) @ torch.linalg.svd(PKC - PKC.mean(0), full_matrices=False)[2][:3].T
    lut = ((lut - lut.min(0)[0]) / (lut.max(0)[0] - lut.min(0)[0])).numpy()
    from pad.gen.colour import from_oklab

    def plan_img(c):  # as scene_prior's sheet
        c = c.view(16, 16).numpy()
        return (np.where((c != SP.PK)[..., None], lut[np.minimum(c, SP.PK - 1)], 0.5).repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def pal_img(p):
        rgb = ((from_oklab(KC[p.clamp(max=SP.NK - 1)]) + 1) / 2).clamp(0, 1).numpy()
        rgb[(p == SP.UNUSED).numpy()] = 0.5
        return (rgb.reshape(8, 8, 3).repeat(8, 0).repeat(8, 1) * 255).astype(np.uint8)

    @torch.no_grad()
    def evaluate(step, t):
        e = ema.module.eval()
        pal, cells, geo, c, _ = EB
        l, lo = nce(e, pal, cells, geo, c, S.row[ev])
        rk = (lo > lo.diag()[:, None]).sum(1)  # per plan: captions scoring above its own (lo is plan x caption)
        rk2 = (lo.T > lo.diag()[:, None]).sum(1)  # per caption: plans scoring above its own
        m = {"held_nce": float(l), "r1_plan2cap": float((rk == 0).float().mean()), "r5_plan2cap": float((rk < 5).float().mean()),
             "r1_cap2plan": float((rk2 == 0).float().mean()), "r5_cap2plan": float((rk2 < 5).float().mean()),
             "scale": float(e.scale.exp()), "chance_r1": 1 / len(ev)}
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        top = lo.argmax(0)[:harness.SHEET_ROWS]  # for each of the first captions, the held plan it scores highest
        k = range(harness.SHEET_ROWS)
        sheet = {"own plan": [plan_img(cells[i]) for i in k], "own palette": [pal_img(pal[i]) for i in k],
                 "top plan for the caption": [plan_img(cells[int(j)]) for j in top], "its palette": [pal_img(pal[int(j)]) for j in top]}
        net.train()
        return harness.Eval(m, "held_nce", sheet)

    def step(i):
        ix = rng.choice(tr, B)
        pal, cells, geo, c, _ = S.batch(ix, KC, "cpu", rng)
        l, _ = nce(net, pal, cells, geo, c, S.row[ix])
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        return l

    harness.run(OUT, TRAIN_S, {"D": str(D), "L": str(L), "BATCH": str(B)}, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    main()
