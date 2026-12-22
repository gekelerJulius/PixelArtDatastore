"""The scene prior's trainer on pad.gen.harness's clock, stall rule and checkpoints; probes/palette/scene_prior.train with
its env knobs made a recipe (pad/gen/recipes/scene_prior.toml).

    python -m pad.gen.scene.train RECIPE --out DIR [--hours 4] [--set train.cond='"vec"' ...]

Data: plan_cache.py's plans plus cond_cache.py's conditions (`sets`), the scene captions' segment vectors (`caps`)."""
import argparse
import dataclasses
import glob
import os

import numpy as np

from pad.gen import config
from pad.gen.scene import nets as N

KEEP = {0: 0.9, 1: 0.7, 2: 0.5, 3: 0.4, 4: 0.4}  # pad.gen.captions.KEEP by cond_cache.SEG_KEYS index; 5 (style) always kept


@dataclasses.dataclass(frozen=True)
class Train:
    arch: N.Arch
    cond: str          # cap: the scene caption composed per visit (the deploy input); vec: the window's own SigLIP2
                       # vector (the ceiling, never a deploy input); none
    drop_c: float      # share of windows trained on the null condition (guidance, and a draw without a caption)
    sets: tuple        # plan cache dirs, each with a <dir>_cond twin
    caps: str          # the scene captions' segments (npz: rows, vecs, seg, part, off)
    pals: str          # every row's 64-slot Oklab palette
    parts: str         # the caption parts pickle: which rows have a real caption (the rest are noun-head tags)
    plan_k: str        # the plan codes' DINOv3 centres (only for the sheet's colours)
    init: str          # "" fresh; the plan prior's checkpoint, whose cells, trunk and null slot start this net
    batch: int
    lr: float
    betas: tuple
    wd: float
    clip: float
    ema: float
    threads: int       # torch CPU threads (the prior also trains on the CPU)


class Data:
    """every cached window: plan, row, held flag, geo, used slots, own vector; palettes and caption segments by row"""

    def __init__(s, r):
        P, R, H, Gx, U, V, HV = ([] for _ in range(7))
        for d in r.sets:
            for f in sorted(glob.glob(f"{d}/part_*.npz")):
                cf = f"{d}_cond/{os.path.basename(f)}"
                if not os.path.exists(cf):
                    continue
                z, y = np.load(f), np.load(cf)
                assert (z["idx"] == y["idx"]).all(), cf
                P.append(z["plan"].reshape(len(z["plan"]), -1)); R.append(z["idx"]); H.append(z["held"])
                Gx.append(y["geo"]); U.append(y["used"]); V.append(y["vec"]); HV.append(y["has_vec"])
        s.plan, s.row, s.held, s.geo, s.used, s.vec, s.has_vec = (np.concatenate(a) for a in (P, R, H, Gx, U, V, HV))
        s.pals, s.cond, s.nk = np.load(r.pals, mmap_mode="r"), r.cond, r.arch.nk
        z = np.load(r.caps)
        s.crow, s.cvec, s.seg, s.part, s.off = z["rows"], z["vecs"], z["seg"], z["part"], z["off"]
        import pickle
        P = pickle.load(open(r.parts, "rb"))
        s.realcap = np.array([r_ < len(P) and P[r_] is not None and any(P[r_].get(k) for k in ("title", "view", "desc", "tags", "author"))
                              for r_ in s.row])
        del P
        print(f"{int(s.realcap.sum())} windows with a real caption; data: {len(s.plan)} windows ({int(s.held.sum())} held), "
              f"{int(s.has_vec.sum())} with their own vector, {len(s.crow)} captioned rows", flush=True)

    def caption(s, rows, rng, full=False):
        """(b, 1152): per row a caption composed as pad.gen.captions.compose keeps parts (full: every part), pooled as
        Text.enc pools segments (normalised sum)"""
        out = np.zeros((len(rows), 1152), np.float32)
        j = np.searchsorted(s.crow, rows).clip(max=len(s.crow) - 1)
        assert (s.crow[j] == rows).all(), "a window's scene has no caption in caps"
        for k, jj in enumerate(j):
            a, b = s.off[jj], s.off[jj + 1]
            parts = s.part[a:b]
            content = [p for p in np.unique(parts) if p < 5]
            for _ in range(100):
                kept = {p for p in content if full or rng.random() < KEEP[int(p)]}
                if kept or not content:
                    break
            m = np.isin(parts, list(kept | {5}))
            out[k] = s.cvec[s.seg[a:b][m]].astype(np.float32).sum(0)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)

    def batch(s, ix, KC, dev, rng, full=False):
        """-> pal ids (b, 64), cells (b, 256), geo (b, 4), condition (b, 1152) or None, colour Oklab (b, 64, 3)"""
        import torch
        rows = s.row[ix]
        lab = torch.from_numpy(s.pals[rows][..., 1:].astype(np.float32))
        used = torch.from_numpy(s.used[ix])
        pal = torch.where(used, torch.cdist(lab, KC[None].expand(len(ix), -1, -1)).argmin(-1), s.nk)
        c = None if s.cond == "none" else torch.from_numpy(s.vec[ix].astype(np.float32) if s.cond == "vec" else s.caption(rows, rng, full))
        return (pal.to(dev), torch.from_numpy(s.plan[ix].astype(np.int64)).to(dev), torch.from_numpy(s.geo[ix].astype(np.float32)).to(dev),
                None if c is None else c.to(dev), lab)


def warm(net, path, dev):
    """the plan prior's EMA into the scene net: cells, trunk, null slot, cell head and their positions"""
    import torch
    w = {k[7:]: v for k, v in torch.load(path, map_location=dev)["ema"].items() if k.startswith("module.")}
    sd, pk = net.state_dict(), net.arch.pk
    for k in sd:
        if k.startswith(("enc.", "norm.", "cell.")) or k == "null":
            sd[k] = w[k]
    sd["ocell.weight"], sd["ocell.bias"] = w["out.weight"][:pk], w["out.bias"][:pk]
    sd["pos"][0], sd["pos"][1 + N.NS:] = w["pos"][0], w["pos"][1:1 + N.NCELL]
    net.load_state_dict(sd)
    print(f"warm start from {path}", flush=True)


def evaluator(e, S, ev, EB, dev, ac):
    """-> the held metrics: per-token CE at hidden rates 0.1-1 for the real, shuffled and null condition, the follow
    gain on real captions only, and a 256-window draw's plan and palette stats"""
    import torch
    pk, nk = e.arch.pk, e.arch.nk
    m = {}
    pal, cells, geo, c, _ = EB
    on, off = torch.ones(len(ev), dtype=torch.bool, device=dev), torch.zeros(len(ev), dtype=torch.bool, device=dev)
    arms = {"real": (c, on)} if c is None else {"real": (c, on), "shuf": (c.roll(1, 0), on), "null": (c, off)}
    tot = []
    for r in (0.1, 0.5, 0.9, 1.0):
        for name, (cc, kk) in arms.items():
            lp, lc = [], []
            for i in range(0, len(ev), 128):
                g = torch.Generator(device=dev).manual_seed(5)  # the same hidden cells in every arm
                with ac():
                    a, b = N.loss(e, pal[i:i + 128], cells[i:i + 128], geo[i:i + 128], None if cc is None else cc[i:i + 128],
                                  kk[i:i + 128], g=g, rate=r)
                lp.append(float(a)); lc.append(float(b))
            if r in (0.5, 1.0):
                m[f"pal_r{r:g}_{name}"], m[f"cell_r{r:g}_{name}"] = float(np.mean(lp)), float(np.mean(lc))
            if name == "real":
                tot.append(np.mean(lp) + np.mean(lc))
    m["held_nll"] = float(np.mean(tot))
    if c is not None:
        for r in ("0.5", "1"):  # what the condition is worth: shuffled minus real, per token
            m[f"gain_pal_r{r}"] = m[f"pal_r{r}_shuf"] - m[f"pal_r{r}_real"]
            m[f"gain_cell_r{r}"] = m[f"cell_r{r}_shuf"] - m[f"cell_r{r}_real"]
    rc = torch.from_numpy(S.realcap[ev]).to(dev)
    if c is not None and rc.sum() >= 32:  # the follow gain on real captions only (tags off the own vector leak it)
        sub = rc.nonzero()[:, 0]
        for name, cc in (("real", c[sub]), ("shuf", c[sub].roll(1, 0))):
            g = torch.Generator(device=dev).manual_seed(5)
            with ac():
                a, b = N.loss(e, pal[sub], cells[sub], geo[sub], cc, on[sub], g=g, rate=1.0)
            m[f"rc_pal_{name}"], m[f"rc_cell_{name}"] = float(a), float(b)
        m["rc_gain_pal_r1"], m["rc_gain_cell_r1"] = m["rc_pal_shuf"] - m["rc_pal_real"], m["rc_cell_shuf"] - m["rc_cell_real"]
        m["rc_n"] = float(len(sub))
    n = 256
    with ac():
        dp, dc = N.draw(e, cells[:n], geo[:n], None if c is None else c[:n], on[:n], seed=1)
    _, m["real_distinct"], m["real_nbr_eq"] = N.plan_stats(cells[:n], pk)
    _, m["drawn_distinct"], m["drawn_nbr_eq"] = N.plan_stats(dc, pk)
    m["real_count"], m["drawn_count"] = float((pal[:n] != nk).sum(1).float().mean()), float((dp != nk).sum(1).float().mean())
    return m, dp, dc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    r = config.load(args.recipe, Train, args.set)
    assert r.cond in ("cap", "vec", "none"), r.cond
    import torch
    from torch import nn
    from torch.nn import functional as Fn
    from pad.gen import harness
    from pad.gen.colour import from_oklab
    dev, OUT = "cuda" if torch.cuda.is_available() else "cpu", args.out
    torch.set_num_threads(r.threads)
    os.makedirs(OUT, exist_ok=True)
    S = Data(r)
    tr = np.flatnonzero(~S.held & (S.has_vec if r.cond == "vec" else True))
    ev = np.flatnonzero(S.held)[:512]
    rng = np.random.default_rng(0)  # ponytail: one rng for the run (as the old trainer), so a resume is not replay-exact
    kp = f"{OUT}/colour_k{r.arch.nk}.npy"
    if not os.path.exists(kp):
        smp = rng.choice(tr, min(20000, len(tr)), replace=False)
        lab = torch.from_numpy(S.pals[S.row[smp]][..., 1:].astype(np.float32))[torch.from_numpy(S.used[smp])]
        np.save(kp, N.kmeans(lab, r.arch.nk).numpy())
    KC = torch.from_numpy(np.load(kp))
    net = N.SceneNet(r.arch).to(dev)
    if r.init and not os.path.exists(f"{OUT}/last.pt"):
        warm(net, r.init, dev)
    ac = lambda: torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda")  # noqa: E731
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(r.ema))
    opt = torch.optim.AdamW(net.parameters(), r.lr, betas=r.betas, weight_decay=r.wd)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params (scene prior), cond {r.cond}, batch {r.batch}, "
          f"{len(tr)} train windows", flush=True)
    EB = S.batch(ev, KC, dev, np.random.default_rng(5), full=True)
    PKC = Fn.normalize(torch.from_numpy(np.load(r.plan_k)).float(), dim=-1)
    lut = (PKC - PKC.mean(0)) @ torch.linalg.svd(PKC - PKC.mean(0), full_matrices=False)[2][:3].T
    lut = ((lut - lut.min(0)[0]) / (lut.max(0)[0] - lut.min(0)[0])).numpy()
    pk, nk = r.arch.pk, r.arch.nk

    def plan_img(c):
        c = c.view(16, 16).cpu().numpy()
        return (np.where((c != pk)[..., None], lut[np.minimum(c, pk - 1)], 0.5).repeat(4, 0).repeat(4, 1) * 255).astype(np.uint8)

    def pal_img(p):  # the 64 slots as an 8 x 8 grid of 8 px swatches, grey where unused
        rgb = ((from_oklab(KC[p.clamp(max=nk - 1).cpu()]) + 1) / 2).clamp(0, 1).numpy()
        rgb[(p == nk).cpu().numpy()] = 0.5
        return (rgb.reshape(8, 8, 3).repeat(8, 0).repeat(8, 1) * 255).astype(np.uint8)

    def evaluate(step, t):
        m, dp, dc = evaluator(ema.module.eval(), S, ev, EB, dev, ac)
        print("eval step", step, f"({t / 60:.0f} train-min):", "  ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
        k, (pal, cells) = harness.SHEET_ROWS, EB[:2]
        sheet = {"real plan": [plan_img(cells[i]) for i in range(k)], "real palette": [pal_img(pal[i]) for i in range(k)],
                 "drawn plan": [plan_img(dc[i]) for i in range(k)], "drawn palette": [pal_img(dp[i]) for i in range(k)]}
        net.train()
        return harness.Eval(m, "held_nll", sheet)

    def step(i):
        ix = rng.choice(tr, r.batch)
        pal, cells, geo, c, _ = S.batch(ix, KC, dev, rng)
        keep = torch.rand(r.batch, device=dev) >= r.drop_c
        with ac():
            lp, lc = N.loss(net, pal, cells, geo, c, keep)
        loss = lp + lc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), r.clip)
        opt.step()
        ema.update_parameters(net)
        return loss

    harness.run(OUT, args.hours * 3600, config.as_dict(r), net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    main()
