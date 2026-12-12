# How much of the gap is the scene prior's? (owner, 2026-11-23, part 23.) The edgecol eval (pad.gen.edgecol.eval) on all
# 256 bench windows, with A's and B's inputs from the scene prior instead of the real window, piece by piece:
#   plan     the prior's plan, the real palette and count
#   palette  the prior's palette and count (cell colours, as e2e_sheet), the real plan
#   both     the prior's palette, count and plan: the deploy chain
#   noplan, both_noplan  the plan dropped (pk + 1, as A and B train on plan_drop), with the real or the prior's palette:
#            does the prior's plan beat no plan?
#   swap     another bench window's real plan (rolled by one), the real palette: a real arrangement of the wrong content
#   nnplan   the real plan of the training window whose full caption is nearest (cosine), the closest place among that
#            scene's windows; the real palette. A plan source with no prior: retrieval. Captions within 0.999 of the
#            window's own are skipped (the bench scene itself, or a copy)
#   planb    the bench window's real plan links (which cells differ from their right and lower neighbour) with codes
#            filled by plan_b.py's model (PLANB=its run), the real palette: does the real layout carry the plan's gain?
# The real-input eval is the baseline (eval.py on the same A, B and seeds). Each arm's prior draw uses the eval seed.
# The 'real' link stats of the palette and both arms read the stand-in token map, not the real links: ignore them.
# An A with the detail token reads its detail off the stand-in map too, so read an A without it (hold1).
#   SCENE=scratchpad/scene_prior/cap .venv/bin/python probes/palette/e2e_read.py A.pt B.pt OUT [--seeds 0,100]
#       [--arms plan,palette,both,planb] [--steps 32] [--temp 1.0] [--cold 0.8:0.3]   (AR=1: prior_ar.py's prior)
# --cold is the deploy sampler (part 18): the plan cells at T 0.8 for the first 30% of commits, the palette slots at T 1.0
# throughout (a cooled palette loses colours). --cold "" draws the plain sampler at --temp.
# The deploy chain with its settings (prior guidance 2, owner 2026-12-10) is deploy_chain.sh, which calls this.
import argparse
import functools
import os
import sys

import numpy as np

sys.path[:0] = [".", "scratchpad", "probes/palette"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"), ap.add_argument("b"), ap.add_argument("out")
    ap.add_argument("--seeds", default="0,100")
    ap.add_argument("--arms", default="plan,palette,both")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--revise", type=float, default=0.3)
    ap.add_argument("--merge", action="store_true", help="B offers a touching known region's colour (a train.cut B)")
    ap.add_argument("--cold", default="0.8:0.3")
    ap.add_argument("--pcfg", type=float, default=None, help="the palette's guidance weight apart (default --cfg)")
    ap.add_argument("--cfg", type=float, default=0.0, help="AR prior caption guidance weight (prior_ar.draw)")
    ap.add_argument("--apcfg", type=float, default=1.0, help="A's plan guidance (a.pcfg, todo/218)")
    ap.add_argument("--apcfg_end", type=float, default=1.0, help="its share of A's steps (a.pcfg_end)")
    ap.add_argument("--minp", type=float, default=0.0, help="the prior's min-p after guidance (prior_ar.draw)")
    ap.add_argument("--btemp", type=float, default=1.0, help="B's draw temperature (b.temp, part 34)")
    ap.add_argument("--brevise", type=float, default=0.0, help="B's revise share (b.revise, part 34)")
    args = ap.parse_args()
    import dataclasses
    import json
    import pickle
    import torch
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    from pad.gen.judges import Judges
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    bench = E.load_bench(dev)
    os.environ.update({k: v for k, v in bench["env"].items() if v is not None})
    import g10e_flow as F  # scratchpad's (the bench's setup), before scene_read puts probes/palette first
    os.environ.update(KEEP="0", SCHED="sq")  # scene_read and cold_start import the old chain, which reads them at import
    import scene_read as SR
    import scene_prior as SP
    draw = SP.draw
    if args.cold:
        os.environ.update(COLD_P=args.cold, COLD_PAL="1:0")
        import cold_start as CS
        draw = CS.draw_p
    from probes.gen_metrics import bench_reals
    ids = bench["ids"]
    data = {r[0]: r[1] for r in pickle.load(open(f"{os.environ['BENCH']}/data.pkl", "rb"))}
    geo = []
    for i in ids:  # as e2e_sheet: the centre window's top and left as shares, the scene's h and w over 512
        h, w = data[i].shape[:2]
        ch, cw = min(h, 64) // 2 * 2, min(w, 64) // 2 * 2
        geo.append(((h - ch) / 2 / h, (w - cw) / 2 / w, h / 512, w / 512))
    del data
    geo = torch.tensor(geo, dtype=torch.float32, device=dev)
    p = F.parts(ids, bench_reals()[1])
    c = torch.cat([F.Text(dev).enc([F.full(p[j]) for j in range(i, min(i + 64, len(ids)))])[0].float()
                   for i in range(0, len(ids), 64)])
    if os.environ.get("AR"):  # the autoregressive prior (prior_ar.py): raster cells then palette at --temp, no cold phase
        import prior_ar
        net = prior_ar.load(SR.SCENE, dev)
        draw = functools.partial(prior_ar.draw, cold=tuple(map(float, args.cold.split(":"))) if args.cold else None,
                                 cfg=args.cfg or None, pcfg=args.pcfg, minp=args.minp)
    else:
        net = SP.SceneNet().to(dev).eval()
        net.load_state_dict({k[7:]: v for k, v in torch.load(f"{SR.SCENE}/best.pt", map_location=dev)["ema"].items()
                             if k.startswith("module.")})
    KC = torch.from_numpy(np.load(f"{SR.SCENE}/colour_k{SP.NK}.npy")).to(dev)
    btk, bins = bench["btk"], bench["bins"]
    cells = torch.where(torch.nn.functional.avg_pool2d(bins[:, None].float(), 4)[:, 0] > 0.5, 0, SP.PK).flatten(1)
    A, sa = E.load_net(args.a, dev)
    B, sb = E.load_net(args.b, dev)
    assert not A.arch.det, "the stand-in token map has no real detail to read"
    PF = None
    if A.arch.pf:  # A reads the AR prior's cell states (todo/209 arm 1): those of the prior's own draw
        from pad.gen import prior as P
        assert os.environ.get("AR") and set(args.arms.split(",")) <= {"plan", "both"}, "states come from an AR draw"
        PF = P.ar_load(SR.SCENE, dev)[0]
    J = Judges(bench["reals"], dev, real_f=bench["real_f"])
    ins = btk != N.OUTT
    nn = None
    if "nnplan" in args.arms:
        S = SP.Data()
        rows, first = np.unique(S.row[~S.held & np.isin(S.row, S.crow)], return_index=True)
        cap = torch.from_numpy(S.caption(rows, np.random.default_rng(0), full=True)).to(dev)
        sim = torch.cat([c[i:i + 64] @ cap.T for i in range(0, len(c), 64)])
        sim[sim > 0.999] = -2
        best = rows[sim.argmax(1).cpu().numpy()]
        win = [np.flatnonzero((S.row == r) & ~S.held) for r in best]
        g = geo.cpu().numpy()
        pick = [w[np.abs(S.geo[w] - g[j]).sum(1).argmin()] for j, w in enumerate(win)]
        nn = torch.from_numpy(S.plan[pick].astype(np.int64)).to(dev)
        # the bench window's own cells: outside is pk; an inside cell the retrieved window lacks reads as no plan
        nn = torch.where(cells == SP.PK, SP.PK, torch.where(nn == SP.PK, A.arch.pk + 1, nn)).view(-1, 16, 16)
        print(f"nnplan: caption cosine to the nearest train scene {sim.max(1).values.mean():.3f}", flush=True)
        del S, cap, sim
    if "planb" in args.arms:  # plan_b.py's filler (PLANB=its run): codes drawn into the bench's real plan links
        import plan_b
        assert A.arch.pk == SP.PK
        PB = plan_b.planb().to(dev).eval()
        PB.load_state_dict({k[7:]: v for k, v in torch.load(f"{os.environ['PLANB']}/best.pt", map_location=dev)["ema"].items()
                            if k.startswith("module.")})
        rpl = torch.where(cells == SP.PK, SP.PK, bench["bpl"].flatten(1))
    for seed in (int(s) for s in args.seeds.split(",")):
        keep = torch.ones(len(c), dtype=torch.bool, device=dev)
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            pb = torch.cat([plan_b.draw(PB, rpl[i:i + 128], geo[i:i + 128], c[i:i + 128], keep[i:i + 128], SP, seed=seed)
                            for i in range(0, len(c), 128)]).view(-1, 16, 16) if "planb" in args.arms else None
            pal, pl = (torch.cat(t) for t in zip(*[draw(net, cells[i:i + 128], geo[i:i + 128], c[i:i + 128],
                                                           keep[i:i + 128], seed=seed, steps=args.steps, temp=args.temp)
                                                   for i in range(0, len(c), 128)]))
            pf = None if PF is None else P.ar_feats(PF, pal, pl, geo, c, keep)
        u = pal != SP.UNUSED
        u[:, 0] |= ~u.any(1)
        SR.SEED = seed
        lab = SR.cell_colours(pal, KC, u, KC[pal.clamp(max=SP.NK - 1)] * u[..., None])
        own = [{t: lab[j, t].cpu().numpy() for t in u[j].nonzero()[:, 0].tolist()} for j in range(len(u))]
        # a stand-in token map: the inside cycles over the drawn used slots, so A reads the drawn count and B's allow
        # (N.used) is the drawn palette's slots
        slots = torch.argsort((~u).byte(), dim=1, stable=True)
        k = torch.arange(btk[0].numel(), device=dev).view(btk.shape[1:]) % u.sum(1)[:, None, None]
        ins_m = torch.where(ins, slots.gather(1, k.flatten(1)).view(btk.shape), N.OUTT)
        pal_in, nopl = {"bpv": lab, "own": own, "btk": ins_m}, {"bpl": torch.full_like(bench["bpl"], A.arch.pk + 1)}
        prior = {"plan": {"bpl": pl.view(-1, 16, 16), "bpf": pf}, "palette": pal_in,
                 "both": {"bpl": pl.view(-1, 16, 16), "bpf": pf, **pal_in},
                 "noplan": nopl, "both_noplan": {**pal_in, **nopl}, "swap": {"bpl": bench["bpl"].roll(1, 0)},
                 "nnplan": {"bpl": nn}, "planb": {"bpl": pb}}
        for arm in args.arms.split(","):
            out = f"{args.out}/{arm}_s{seed}"
            spec = E.Spec(a=dataclasses.replace(D.ADraw(), revise=args.revise, pcfg=args.apcfg,
                                                pcfg_end=args.apcfg_end),
                          b=D.BDraw(merge=args.merge, temp=args.btemp, revise=args.brevise), seed=seed)
            m = E.evaluate(A, B, {**bench, **prior[arm]}, J, spec, out).metrics
            with open(f"{out}/spec.json", "w") as f:
                json.dump({"arm": arm, "a": [args.a, sa], "b": [args.b, sb], "seed": seed, "scene": SR.SCENE,
                           "steps": args.steps, "temp": args.temp, "btemp": args.btemp, "cfg": args.cfg,
                           "pcfg": args.pcfg, "minp": args.minp, "apcfg": [args.apcfg, args.apcfg_end],
                           "brevise": args.brevise, "cold": args.cold}, f, indent=1)
            print(f"{arm:8s} seed {seed}: " + E.line(m), flush=True)


if __name__ == "__main__":
    main()
