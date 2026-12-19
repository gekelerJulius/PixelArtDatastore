# links_mdm5 plus REGF=1 (2026-11-20): stage A gets region features from its known links (links_reg.py: ends connected,
# regions separated by a known cut, merged size, region size/extent/id, region count). INIT_FULL forks an old A with the new
# stem channels at zero. links_mdm5's header follows (links_mdm4 plus two eval knobs):
# SEED: an offset on A's and B's draw seeds, so the same weights can be read twice (eval noise).
# PLAN_PRIOR: the bench plans' inside cells are drawn by the plan prior (plan_prior.PlanNet) instead of read from the real
# image, outside cells and the colour count stay real (inpainting), PRIOR_T its temperature. The deploy gap of the plan.
import os, sys, time
import numpy as np
import torch
from torch import nn

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm
from mdm import OUTT, PK, G, used
from links_mdm3 import alinks, valid, loss, draw, stats, warm_start, STEPS, LinkNet, NL, CNT, SELF
from mdm import RP
SEED, TAG = int(os.environ.get("SEED", "0")), os.environ.get("TAG", "")  # TAG: suffix on sheets and link dumps


@torch.no_grad()
def prior_plans(P, real, cnt, temp=1.0, seed=0, steps=32):
    """real (b, 16, 16) plans, cnt (b,) colour counts 1..64 -> (b, 16, 16): the inside cells drawn by the prior given the real
    outside cells and count, in a random order over `steps` chunks (plan_prior.draw with known cells)"""
    import plan_prior as PP
    dev = real.device
    g = torch.Generator(dev).manual_seed(seed)
    cells = torch.where(real == PK, PK, PP.MASK).flatten(1)
    free, c = cells == PP.MASK, (cnt - 1).clamp(0, PP.NC - 1)
    rank = torch.rand(cells.shape, generator=g, device=dev).argsort(1).argsort(1)
    for k in range(steps):
        lo = P(cells, c)[0].float()
        lo[..., PK] = -float("inf")  # an inside cell stays inside
        sel = free & (rank >= k * PP.NCELL // steps) & (rank < (k + 1) * PP.NCELL // steps)
        pc = torch.multinomial((lo / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(cells.shape)
        cells = torch.where(sel, pc, cells)
    return cells.view(-1, 16, 16)


def train():
    import json, pickle
    from pad.gen import harness
    from links_diag import regions
    import l4_ar as L4, l2_ar as L2
    import g10e_flow as F
    import tok as T
    from pad.gen.colour import from_oklab
    torch.set_float32_matmul_precision("high")
    dev, OUT = os.environ.get("DEV", "cuda"), os.environ["LINKS_OUT"]
    TRAIN_S, BATCH = float(os.environ.get("TRAIN_S", "7200")), int(os.environ.get("BATCH", "32"))
    os.makedirs(OUT, exist_ok=True)
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:max(n1 // 100, 64)], perm[max(n1 // 100, 64):]
    pool = np.concatenate([tr, tr2]) if tr2 is not None else tr
    dino = F.Dino(dev)
    KC = nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(dev), dim=-1)

    def plan(tk, ins, pv):
        lab = pv[torch.arange(len(tk), device=dev)[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        c = (nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        return torch.where(nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)

    def batch(idx, r):
        tk, ins, _, _ = L4.canvas([maps[i] for i in idx], r, True)
        tk, ins = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
        pv = PV[idx][..., 1:].float()
        return torch.where(ins, tk, OUTT), plan(tk, ins, pv)

    rh = np.random.default_rng(1)
    HB = [batch(ev[i:i + 64], rh) for i in range(0, 256, 64)]
    b, _ = L2.bench(dev)
    reals = [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]]
    clip = L4.Clip(dev, reals)
    data_ = {r_[0]: r_[1] for r_ in pickle.load(open(f"{F.G.BENCH}/data.pkl", "rb"))}
    btk = np.full((len(reals), G, G), OUTT, np.int64)
    for j, i in enumerate(json.load(open(F.G.BENCH_IDS))):
        h, w = data_[i].shape[:2]
        ch, cw = min(h, G) // 2 * 2, min(w, G) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        btk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data_[i][..., :3]))[0][y:y + ch, x:x + cw]
    del data_
    bins = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
    btk = torch.where(bins, torch.from_numpy(btk).to(dev), OUTT)
    bpv = b["pv"][..., 1:].float()
    bpl = torch.cat([plan(btk[i:i + 64], bins[i:i + 64], bpv[i:i + 64]) for i in range(0, len(btk), 64)])
    if os.environ.get("PLAN_PRIOR"):
        import plan_prior as PP
        from links_mdm3 import ncol
        P = PP.PlanNet().to(dev).eval()
        P.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["PLAN_PRIOR"], map_location=dev)["ema"].items() if k.startswith("module.")})
        real_pl = bpl
        bpl = prior_plans(P, bpl, ncol(btk), float(os.environ.get("PRIOR_T", "1.0")), seed=SEED)
        print(f"plan prior {os.environ['PLAN_PRIOR']} at T {os.environ.get('PRIOR_T', '1.0')}: inside cells equal to the real plan "
              f"{float((bpl == real_pl)[real_pl != PK].float().mean()):.3f}", flush=True)
        del P
    ball = used(btk)
    blk, bv = alinks(btk), valid(btk)
    netB = mdm.Net().to(dev).eval()  # stage B (LINKS=1), the trained oracle net
    netB.load_state_dict({k[7:]: v for k, v in torch.load(os.environ["STAGE_B"], map_location=dev)["ema"].items() if k.startswith("module.")})

    REGF = os.environ.get("REGF") == "1"
    from links_reg import make_net, pad_stem
    net = (make_net() if REGF else LinkNet()).to(dev)
    if os.environ.get("INIT") and not os.path.exists(f"{OUT}/last.pt"):  # warm start from a 2-link, no-SELF stage A
        warm_start(net, os.environ["INIT"], dev)
        print(f"warm start from {os.environ['INIT']} (NL {NL}, SELF {SELF})", flush=True)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    if os.environ.get("INIT_FULL") and not os.path.exists(f"{OUT}/last.pt"):  # fork: weights only, a fresh optimiser, the clock at 0
        ck0 = torch.load(os.environ["INIT_FULL"], map_location=dev)
        if REGF and ck0["net"]["stem.weight"].shape[1] != net.stem.weight.shape[1]:
            pad_stem(ck0["net"]); pad_stem(ck0["ema"], "module.")
        net.load_state_dict(ck0["net"], strict=False); ema.load_state_dict(ck0["ema"], strict=False)
        print(f"fork from {os.environ['INIT_FULL']} (step {ck0['step']}, {ck0['t'] / 60:.0f} train-min), CNT {CNT}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params (stage A), batch {BATCH}, real link share "
          f"{float(blk[bv].mean()):.3f}, real lone-pixel share {stats(blk, bv)[1]:.4f}", flush=True)

    def evaluate(step, t_train, bias=0.0, constrained=os.environ.get("CONSTRAINED", "1") == "1", steps=int(os.environ.get("ASTEPS", STEPS)), temp=1.0):  # ASTEPS: stage A draw steps (sweep, 2026-11-19: 64 31.7, 256 20.4, 512 17.5, 1024 14.9 DINO FD)
        e = ema.module.eval()
        g = torch.Generator(dev).manual_seed(1)
        with torch.no_grad():
            ce = {r_: np.mean([float(loss(e, *hb[:1], hb[1], g, r_)) for hb in HB]) for r_ in (0.1, 0.5, 0.9)}
        print(f"eval step {step} ({t_train / 60:.0f} train-min): held-out link bce at 10/50/90% hidden "
              + " / ".join(f"{v:.4f}" for v in ce.values()), flush=True)
        if CNT:
            with torch.no_grad():
                c0 = np.mean([float(loss(e, hb[0], hb[1], torch.Generator(dev).manual_seed(1), 0.5, cdrop=1.0)) for hb in HB])
            print(f"  count dropped: bce at 50% hidden {c0:.4f}", flush=True)
        t0 = time.time()
        lk = torch.cat([draw(e, btk[i:i + 64], bpl[i:i + 64], steps=steps, temp=temp, seed=i + SEED, bias=bias) for i in range(0, len(btk), 64)])
        if os.environ.get("ORACLE"):  # the real links instead: the ceiling of a perfect link generator
            lk = blk
        if os.environ.get("LEAK_CUT"):  # cut joins that are the only link between two parts of >= LEAK_CUT px (leak_cut.py)
            from leak_cut import cut_bridges
            S_ = int(os.environ["LEAK_CUT"])
            lk = torch.from_numpy(np.stack([cut_bridges(x > 0.5, S_) for x in lk.cpu().numpy()])).to(lk.device, lk.dtype)
        share, lone = stats(lk, bv)
        np.savez_compressed(f"{OUT}/links_{step}{TAG}.npz", drawn=lk.bool().cpu().numpy(), real=blk.bool().cpu().numpy(), valid=bv.cpu().numpy())  # for CPU diagnosis
        ts = time.time() - t0
        from links_diag import draw_c  # the links enforced while drawing (CPU diagnosis: 99% obeyed, real partition)
        colour = draw_c if constrained else mdm.draw
        dm = torch.cat([colour(netB, bpv[i:i + 64], bins[i:i + 64], ball[i:i + 64], bpl[i:i + 64], seed=i + SEED, lk=lk[i:i + 64, ..., :2] if not constrained else lk[i:i + 64])
                        for i in range(0, len(btk), 64)]).cpu().numpy()
        ims = [T.fill(dm[j, :r_.shape[0], :r_.shape[1]].astype(np.uint8), b["own"][j]) for j, r_ in enumerate(reals)]
        pickle.dump({"draw": [np.asarray(im) for im in ims], "real": reals}, open(f"{OUT}/draws_{step}{TAG}.pkl", "wb"))  # for CPU critic attribution
        s = b["suite"].cheap(ims)[0]
        s = {"dino_fd32": s["dino_fd32"], "clip_fd32": clip.fd(ims), "struct_auc": F.struct_auc(ims, b["real_f"]),
             "stat_gap": s["stat_gap"], "lone1": L4.lone1(ims)}
        s["clip_probe"], s["dino_probe"] = clip.probe(ims)
        print(f"suite A+B{' constrained' if constrained else ''} bias {bias} step {step}: " + "  ".join(f"{k} {v:.4f}" if k == "lone1" else f"{k} {v:.3f}" for k, v in s.items())
              + f"  (links: share {share:.3f}, lone-pixel {lone:.4f}; real {float(blk[bv].mean()):.3f} / {stats(blk, bv)[1]:.4f}; "
              f"link draw {ts:.0f} s)", flush=True)
        rng_c = np.random.default_rng(0)

        def regmap(lk_, j, h, w):  # a random colour per link component, grey outside the window
            lab = regions(lk_[j:j + 1].cpu(), bins[j:j + 1].cpu(), labels=True)[0]
            col = rng_c.random((lab.max() + 1, 3))
            return (np.where(bins[j, :h, :w].cpu().numpy()[..., None], col[lab[:h, :w]], 0.5) * 255).astype(np.uint8)

        n = min(len(reals), harness.SHEET_ROWS)
        sheet = {"real": [r_ for r_ in reals[:n]],
                 "real regions": [regmap(blk, j, *reals[j].shape[:2]) for j in range(n)],
                 "drawn regions": [regmap(lk, j, *reals[j].shape[:2]) for j in range(n)],
                 "draw": [np.asarray(im)[..., :3].astype(np.uint8) for im in ims[:n]]}
        return harness.Eval(s, "dino_fd32", sheet)

    recipe = {k: os.environ.get(k) for k in ("REGF", "NL", "SELF", "CNT", "RP", "BATCH", "WIN", "CROP", "PLAN_K", "PLAN", "PIX", "LIK", "REG", "COARSE", "CPX", "CLEAN", "CONF", "BCOND")}
    if os.environ.get("EVAL_ONLY"):  # EVAL_ONLY=bias,bias,...: each with the plain and the constrained colour draw, sheets tagged
        ck = torch.load(f"{OUT}/last.pt", map_location=dev); ema.load_state_dict(ck["ema"])
        for bias in (float(x) for x in os.environ["EVAL_ONLY"].split(",")):
            for c in (False, True):
                harness.eval_once(OUT, lambda st, t: evaluate(st, t, bias, c), ck["step"], ck["t"], f"b{bias}_{'c' if c else 'p'}")
        return

    if os.environ.get("SWEEP"):  # SWEEP=steps:temp,...: stage A's draw steps and temperature, stage B as set by DSTEPS, T 1; sheets tagged
        ck = torch.load(f"{OUT}/last.pt", map_location=dev); ema.load_state_dict(ck["ema"])
        for sp in os.environ["SWEEP"].split(","):
            n_, tp = sp.split(":")
            print(f"--- sweep: A draws {n_} steps at T {tp}", flush=True)
            harness.eval_once(OUT, lambda st, t: evaluate(st, t, 0.0, os.environ.get("CONSTRAINED", "1") == "1", int(n_), float(tp)), ck["step"], ck["t"], f"s{n_}_T{tp}{TAG}")
        return

    def step(i):
        rng = np.random.default_rng(1000003 * i + 7)  # per step, so a resume replays what it would have drawn
        m, pl = batch(rng.choice(pool, BATCH), rng)
        l = loss(net, m, torch.where(torch.rand(len(pl), 1, 1, device=dev) < 0.1, PK + 1, pl), cdrop=0.15)
        opt.zero_grad(set_to_none=True); l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); ema.update_parameters(net)
        return l

    harness.run(OUT, TRAIN_S, recipe, net, ema, opt, step=step, evaluate=evaluate)


if __name__ == "__main__":
    train()
