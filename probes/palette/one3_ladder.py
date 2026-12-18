"""Where does a draw lose its caption? The oracle ladder (todo/221, owner 2026-12-16)

Each rung draws the 256-row bench (the eval's rows, seed 0, the eval's sampler) with one more real stage given:

  L0 own caption, nothing given (the deploy draw)      L3 own caption, the real plan levels 1 x 1 to 4 x 4
  L1 the image vector, nothing given                   L4 own caption, every real plan level
  L2 own caption, the real 1 x 1 and 2 x 2 levels      L5 own caption, every real plan level and the real palette
  P  own caption, plan search: the best of --search phase A draws (Draw.nplan)

L0, L1, L4 and L5 always run. L2, L3 and P run only if L4 beats L0 materially (or with --force-all): with the whole
real plan no better than none, the levels between cannot place the loss, and no plan pick can buy what the real
plan does not.

A words recipe (train.words) draws from the composed sentence's token states and reads follow against that
sentence's SigLIP2 text vector, as one3.read() does; L1 has no path there and is skipped.

Per rung: does each draw answer its own caption (one3.follow: SigLIP2 cos, own caption's rank among the bench's
captions -> top1 / top5, and the mean reciprocal rank), the judges' FDs against the reals, the store's taste head.
At the end each rung against L0, paired by row: the top-5 and MRR differences with bootstrap 95% CIs, and whether the
difference is material (the CI excludes 0 and it closes at least 20% of the L0-to-real top-5 gap).

OUT/rungs.jsonl gets a line a rung (its per-row ranks too); a rung already there is skipped, so a cut run resumes.
OUT/sheet.png: the reals and each rung's first 16 draws. OUT/summary.json and OUT/done at the end.

Each rung also keeps two per-row reads, for comparing samplers on the same rows (--pair): own, the DINO cosine of a
draw to its own real (with the real plan and palette given, L5, how far the rendering strays from the real's), and
lone, the draw's lone-pixel share. FD on 32 rows is noise; a per-row difference against the same rows is not.

    python probes/palette/one3_ladder.py CKPT --out DIR [--recipe R] [--spec S] [--set k=v ...]
    python probes/palette/one3_ladder.py --pair DIR_A DIR_B   # B minus A per rung, paired by row, bootstrap CIs
GPU: about 12 min a rung on a T4 (P about 3x); CPU about 47 s a row and rung.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = ["."]
from pad.gen import config  # noqa: E402
from pad.gen import one3 as O  # noqa: E402

RUNGS = ("L0", "L1", "L4", "L5")  # always
MORE = ("L2", "L3", "P")  # only if L4 beats L0 materially


def ranks(V, T):
    """-> (n,) each caption row's own caption rank among the captions (0 = first), NaN for rows without one"""
    has = np.abs(T).sum(1) > 0
    S = V @ T[has].T
    out = np.full(len(V), np.nan)
    idx = np.flatnonzero(has)
    out[idx] = (S[idx] > S[idx, np.arange(len(idx))][:, None]).sum(1)
    return out


def boot(d, n=4000, seed=0):
    """-> (mean, lo, hi) of the paired differences D, a bootstrap 95% CI"""
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def compare(res, real_top5):
    """-> {rung: {d_top5, d_mrr: (mean, lo, hi), material}} each rung against L0, paired by row"""
    if "L0" not in res:
        return {}
    r0 = np.array(res["L0"]["ranks"], float)
    gap = real_top5 - res["L0"]["top5"]
    out = {}
    for k, v in res.items():
        if k == "L0":
            continue
        r = np.array(v["ranks"], float)
        no = np.isnan(r) | np.isnan(r0)  # rows without a caption stay out of both
        t5 = boot(np.where(no, np.nan, (r < 5).astype(float) - (r0 < 5)))
        mr = boot(1 / (r + 1) - 1 / (r0 + 1))
        out[k] = {"d_top5": t5, "d_mrr": mr, "material": bool(t5[1] > 0 and t5[0] >= 0.2 * gap)}
    return out


def pair(da, db):
    """print B minus A for every rung both ran, paired by row: top 5, MRR, own and lone with 95% CIs"""
    load = lambda d: {v["rung"]: v for v in map(json.loads, open(f"{d}/rungs.jsonl"))}
    A, B = load(da), load(db)
    f = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    for k in A.keys() & B.keys():
        ra, rb = (np.array(X[k]["ranks"], float) for X in (A, B))
        print(f"{k}: n {len(ra)}  {B[k].get('spec', db)} minus {A[k].get('spec', da)}")
        no = np.isnan(ra) | np.isnan(rb)  # rows without a caption stay out of both
        d5 = np.where(no, np.nan, (rb < 5).astype(float) - (ra < 5))
        print(f"  top5 {f(boot(d5))}  mrr {f(boot(1 / (rb + 1) - 1 / (ra + 1)))}")
        for m in ("own", "lone"):
            if m in A[k] and m in B[k]:
                print(f"  {m} {np.mean(A[k][m]):.4f} -> {np.mean(B[k][m]):.4f}: {f(boot(np.array(B[k][m]) - A[k][m]))}")


def main():
    ap = argparse.ArgumentParser()
    if "--pair" in sys.argv:
        i = sys.argv.index("--pair")
        return pair(sys.argv[i + 1], sys.argv[i + 2])
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", default="pad/gen/recipes/one3_pyr13.toml")
    ap.add_argument("--set", action="append", default=[], help="recipe overrides, as one3's --set")
    ap.add_argument("--spec", default="ps=2,tend=0.6,pclock=1,asteps=16,carry=0,cfg=2")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--first", type=int, default=0, help="only the first N of the bench's rows (a quick CPU read)")
    ap.add_argument("--rungs", default=",".join(RUNGS))
    ap.add_argument("--search", type=int, default=4, help="P: phase A candidates a row; 0 skips P")
    ap.add_argument("--force-all", action="store_true", help="L2, L3 and P whatever L4 reads")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    from pad.gen.judges import Heads, Judges
    os.makedirs(a.out, exist_ok=True)
    r = config.load(a.recipe, O.Train, a.set)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":  # on the CPU "high" took SigLIP's pass from 2.7 to 10 GB and ran the box out (2026-12-17)
        torch.set_float32_matmul_precision("high")
    D = O.Data(r.data, dev, r.rej, plan=True, pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw),
               words=r.words)
    if r.crop_text:
        D.crops()
    ema = torch.optim.swa_utils.AveragedModel(O.Net(r.arch).to(dev))
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    ema.load_state_dict(ck["ema"])
    net = ema.module.eval()
    print(f"{a.ckpt}: step {ck['step']}, {ck['t'] / 60:.1f} train-min; draw '{a.spec}' on {dev}", flush=True)
    step, tmin = ck["step"], ck["t"] / 60
    del ck  # its optimiser state and raw weights are a GB the CPU run needs for the judges
    rows = O.bench(D, a.rows)[:a.first or None]
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    size = torch.from_numpy(D.ix[rows][:, 2:4]).to(m.device)
    words = D.caps is not None  # a words net reads the composed sentence's token states, as read() draws it
    if words:
        from pad.gen.words import siglip_text
        cv = D.caption_words(rows, np.random.default_rng(0))
        T = siglip_text(D.caption_text(rows, np.random.default_rng(0)))
    else:
        cv = D.caption(rows, np.random.default_rng(0)).to(m.device)  # read()'s composed caption, the same draw
        T = cv.float().cpu().numpy()
    rr = [O.render(m[j].cpu().numpy(), pal[j].cpu().numpy(), *(int(v) for v in size[j])) for j in range(len(rows))]
    J, TJ = Judges([x for x, _ in rr], dev, pixel=False), Heads(dev)
    rv = ranks(TJ([y for _, y in rr])["vec"], T)
    real = {"top5": float(np.nanmean(rv < 5)), "mrr": float(np.nanmean(1 / (rv + 1)))}
    print(f"reals: top5 {real['top5']:.3f}  mrr {real['mrr']:.3f}  ({int((~np.isnan(rv)).sum())} caption rows)",
          flush=True)
    path = f"{a.out}/rungs.jsonl"
    res = {}
    if os.path.exists(path):
        for line in open(path):
            v = json.loads(line)
            res[v["rung"]] = v
    spec0 = O.parse_draw(a.spec, pe=r.pe, pp=r.pp)
    mask = torch.full_like(m, O.MASK)

    def rung(name):
        cond, given, start, phases, spec = cv, [], None, "AB", spec0
        if name == "L1":
            cond = sig
        elif name in ("L2", "L3", "L4", "L5"):
            n = {"L2": 2, "L3": 3}.get(name, len(plan))
            given = list(plan[:n]) + [None] * (len(plan) - n)
            if name == "L5":
                start, phases = (mask, pal), "B"
        elif name == "P":
            spec = O.parse_draw(a.spec + f",nplan={a.search}", pe=r.pe, pp=r.pp)
        ims, ims4, st = [], [], {}
        with torch.autocast(m.device.type, O.amp_dtype(m.device.type), enabled=m.device.type == "cuda"):
            for i in range(0, len(rows), a.batch):
                sl = slice(i, i + a.batch)
                x, p = O.draw(net, cond[sl], taste[sl], geo[sl], size[sl], spec, seed=i,
                              start=None if start is None else (start[0][sl], start[1][sl]),
                              given=[None if g is None else g[sl] for g in given], phases=phases, stats=st)
                for j in range(len(x)):
                    rgb, rgba = O.render(x[j].cpu().numpy(), p[j].cpu().numpy(), *(int(v) for v in size[i + j]))
                    ims.append(rgb)
                    ims4.append(rgba)
        nb = math.ceil(len(rows) / a.batch)
        return ims, ims4, {"passes": st.get("passes", 0) / nb, "forced": st.get("forced", 0.0) / len(rows)}

    want = [k for k in a.rungs.split(",") if k]
    sheet = {"real": [x for x, _ in rr[:16]]}
    done = []
    for name in want + list(MORE):
        if name in MORE:
            if not (a.force_all or compare(res, real["top5"]).get("L4", {}).get("material")):
                print(f"{name} skipped: the real plan does not beat the free draw materially", flush=True)
                continue
            if name == "P" and not a.search:
                continue
        done.append(name)
        if name in res:
            print(f"{name}: already in {path}", flush=True)
            continue
        if name == "L1" and words:
            print("L1 skipped: a words net has no image-vector path", flush=True)
            continue
        t0 = time.time()
        ims, ims4, ps_ = rung(name)
        passes = ps_["passes"]
        h = TJ(ims4)
        rk = ranks(h["vec"], T)
        v = {"rung": name, "n": int((~np.isnan(rk)).sum()), "secs": round(time.time() - t0), **ps_,
             "top1": float(np.nanmean(rk == 0)), "top5": float(np.nanmean(rk < 5)), "mrr": float(np.nanmean(1 / (rk + 1)))}
        v |= O.follow(h["vec"], T, "")
        v |= {k: x for k, x in J(ims).items() if isinstance(x, float)} | TJ.summary(h)
        Dn = J._dino(ims)
        own = (Dn * J.D).sum(1) / (np.linalg.norm(Dn, axis=1) * np.linalg.norm(J.D, axis=1))
        from pad.gen.judges import lone1
        v |= {"spec": a.spec, "own_mean": float(own.mean()), "own": [float(x) for x in own],
              "lone": [lone1([x]) for x in ims4]}
        v["ranks"] = [None if np.isnan(x) else int(x) for x in rk]
        res[name] = v
        with open(path, "a") as f:
            f.write(json.dumps(v) + "\n")
        print(f"{name} ({v['secs']} s, {passes:.0f} pixel passes a batch, {ps_['forced']:.1%} forced by the cap):"
              f" top5 {v['top5']:.3f}  top1 {v['top1']:.3f}"
              f"  mrr {v['mrr']:.3f}  cos {v['cos']:.4f}"
              f"  dino_fd32 {v.get('dino_fd32', float('nan')):.2f}  taste {v['taste_mean']:.2f}", flush=True)
        os.makedirs(f"{a.out}/ims", exist_ok=True)
        np.savez_compressed(f"{a.out}/ims/{name}.npz", *ims4[:64])  # the first 64 draws, for a later look
    for name in res:  # from the saved draws, so a resumed run's sheet has every rung
        z = np.load(f"{a.out}/ims/{name}.npz")
        al = [z[f"arr_{i}"][..., 3:] / 255.0 for i in range(min(16, len(z.files)))]
        sheet[name] = [(z[f"arr_{i}"][..., :3] * w + 128 * (1 - w)).astype(np.uint8) for i, w in enumerate(al)]
    if len(sheet) > 1:
        from PIL import Image

        from pad.gen import harness
        Image.fromarray(harness.tile(sheet, 16, 16)).save(f"{a.out}/sheet.png")
    cmp = compare(res, real["top5"])
    print(f"{'rung':>4} {'top5':>6} {'mrr':>6} {'d_top5 [95% CI]':>24} {'d_mrr [95% CI]':>24} material")
    for k, v in res.items():
        c = cmp.get(k)
        f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        print(f"{k:>4} {v['top5']:6.3f} {v['mrr']:6.3f} " + (f"{f(c['d_top5']):>24} {f(c['d_mrr']):>24} {c['material']}"
                                                            if c else ""))
    json.dump({"ckpt": a.ckpt, "step": step, "train_min": tmin, "spec": a.spec, "real": real,
               "rungs": {k: {x: y for x, y in v.items() if x != "ranks"} for k, v in res.items()}, "vs_L0": cmp},
              open(f"{a.out}/summary.json", "w"), indent=1)
    if all(k in res for k in done):
        open(f"{a.out}/done", "w").write("done\n")
    print("LADDER_DONE", flush=True)


if __name__ == "__main__":
    main()
