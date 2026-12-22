"""Why A's carried soft map works, and where its draw goes wrong (part 21's open question; idea-survey 09).

part 21 showed the carried map is worth ~12 DINO (off 18.6, fresh guesses 15.0, carried 6.5), and soft2's log showed
it decides the layout far ahead of the commits: with 6% of links committed, its leaning already matches 88% of the
final values. Two readings fit that:

* **better inference**: iterating A on its own map is a deeper, mean-field estimate of the same posterior, so the map
  is sharper *and* right about the real window: its entropy tracks its cross-entropy on the reals;
* **a private hypothesis**: the map breaks the tie between layouts by itself and holds a choice the commits have not
  made. It is then sharper than the evidence allows (entropy below its cross-entropy on the reals), and nothing in
  training shaped which choice it makes: training only shows A its first guess.

Three reads on the 256 bench windows, real plans, no B (links only):

* **forced**: every commit takes the real value (a.keep 1 with keep_pass, no revision), so the map's cross-entropy on
  the still-hidden real links is a clean calibration read. At recorded steps, the carried map against a fresh guess
  at the same known set (a soft-free pass, then one on its map: as trained).
* **free**: the deploy draw (sq 512, revise 0.3), the same reads, plus how often each map's leaning matches the final
  drawn value, and the region count of the layout each implies (committed links + the map's leaning elsewhere).
* **path**: 64 windows. At step t the commits switch to a new seed (draw.ADraw.branch), with the map carried or dropped
  once. Agreement between branches on the links still hidden at t says how much of the final layout is fixed by the
  commits alone (reset) and by the map as well (carried). t = 0 is the floor: independent draws in the same order.

    python -m probes.palette.map_anatomy A.pt --out DIR [--seeds 100,200]
"""
import argparse
import dataclasses
import json
import os

import numpy as np

STEPS = (1, 16, 64, 128, 256, 384, 511)
BRANCH = (64, 128, 256)


def regions(lk, v, ins):
    """(b,) regions a window"""
    from pad.gen.edgecol import nets as N
    lab = N.labels((lk > 0.5) & v, ins)
    return np.array([len(lab[j][ins[j]].unique()) for j in range(len(lab))])


def fresh(A, e, ins_m, pl, cnt, det, pal, z=None):
    """A's map as trained at the recorded state's known set: a soft-free pass, then one on its map -> (b, G, G, nl) p"""
    import torch
    from pad.gen.edgecol import nets as N
    lk, kn = e["lk"].float(), e["kn"].float()
    at = N.valid(ins_m, A.arch.nl).any(-1).nonzero()
    w, y, x = at.unbind(1)
    soft = None
    for _ in range(2):
        cuda = ins_m.device.type == "cuda"
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []), \
                torch.autocast(ins_m.device.type, torch.bfloat16, enabled=cuda):
            (torch.cuda.set_rng_state if cuda else torch.set_rng_state)(e["rng"])  # regfeat's ids, as the draw had
            lo = A(lk, kn, ins_m != N.OUTT, pl, at, soft, cnt, det, None, pal=pal, z=z).float()
        p = torch.zeros_like(lk)
        p[w, y, x] = lo.sigmoid()
        soft = p * (1 - kn)
    return p


def step_reads(e, p, real, final, v, ins):
    """one map p at a recorded state -> dict of reads over the hidden links"""
    import torch
    H = v & ~e["kn"]
    q = p[H].clamp(1e-6, 1 - 1e-6).double()
    r, f = real[H].double(), final[H].double()
    ent = -(q * q.log2() + (1 - q) * (1 - q).log2())
    xe = -(r * q.log2() + (1 - r) * (1 - q).log2())
    lean = (q > 0.5).double()
    lay = torch.where(e["kn"], e["lk"].float(), (p > 0.5).float())
    return {"hidden": float(H.sum() / v.sum()), "entropy": float(ent.mean()), "xent_real": float(xe.mean()),
            "lean_final": float((lean == f).double().mean()), "lean_real": float((lean == r).double().mean()),
            "regions": float(regions(lay, v, ins).mean())}


def run(A, bench, d, seed, steps=STEPS):
    """a recorded draw on the bench -> (final links, recorded states)"""
    import torch
    from pad.gen.edgecol import draw as D
    btk, bpl, bpv = bench["btk"], bench["bpl"], bench["bpv"]
    outs, recs = [], []
    for i in range(0, len(btk), 64):
        rec = {"steps": set(steps), "out": []}
        outs.append(D.draw_a(A, btk[i:i + 64], bpl[i:i + 64], d, seed=seed + i, pv=bpv[i:i + 64], rec=rec))
        recs.append(rec["out"])
    return torch.cat(outs), recs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="100,200")
    ap.add_argument("--branches", type=int, default=3)
    ap.add_argument("--n", type=int, default=256, help="bench windows (a smoke run takes fewer)")
    args = ap.parse_args()
    import torch
    from pad.gen.edgecol import draw as D, eval as E, nets as N
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    bench = {k: (x[:args.n] if k in ("btk", "bins", "bpl", "bpv") else x) for k, x in E.load_bench(dev).items()}
    btk, bins, bpl, bpv = bench["btk"], bench["bins"], bench["bpl"], bench["bpv"]
    A, sa = E.load_net(args.a, dev)
    a = A.arch
    assert not a.guide, "map_anatomy: an arch.guide A needs its guide stream (draw._draw_a)"
    v, real = N.valid(btk, a.nl), N.alinks(btk, a.nl)

    def ext_of(i):  # the net's count, detail and palette inputs for bench rows i:i+64, as _draw_a builds them
        m = btk[i:i + 64]
        return N.ncol(m) if a.cnt else None, N.detail(m) if a.det else None, N.pal_in(bpv[i:i + 64], m) if a.pal else None

    def zof(seed):  # an arch.zdim A's prior seed, as draw_a draws it for this chunk (ADraw.z "prior")
        return torch.randn(64, a.zdim, device=dev, generator=torch.Generator(dev).manual_seed(seed + 2)) if a.zdim else None

    res = {"a": [args.a, sa], "real_regions": float(regions(real, v, bins).mean()), "reads": {}}
    print(f"A {args.a} step {sa}; real regions a window {res['real_regions']:.1f}", flush=True)
    arms = {"forced": D.ADraw(keep=1.0, keep_pass=True), "free": D.ADraw(revise=0.3)}
    for arm, d in arms.items():
        rows = {}
        for s in (int(x) for x in args.seeds.split(",")):
            final, recs = run(A, bench, d, s)
            for k, st in enumerate(STEPS):
                acc = {"carried": [], "fresh": []}
                for c, i in enumerate(range(0, len(btk), 64)):
                    e = recs[c][k]
                    sl = slice(i, i + 64)
                    with torch.no_grad():
                        pf = fresh(A, e, btk[sl], bpl[sl], *ext_of(i), z=zof(s + i))
                    pc = e["soft"].float()
                    for name, p in (("carried", pc), ("fresh", pf)):
                        acc[name].append(step_reads(e, p, real[sl], final[sl], v[sl], bins[sl]))
                for name, lst in acc.items():
                    rows.setdefault(f"{st}:{name}", []).append({m: float(np.mean([x[m] for x in lst])) for m in lst[0]})
            rows.setdefault("final_regions", []).append(float(regions(final, v, bins).mean()))
            print(f"{arm}: seed {s} read", flush=True)
        res["reads"][arm] = {k: ({m: float(np.mean([x[m] for x in r])) for m in r[0]} if isinstance(r[0], dict)
                                 else float(np.mean(r))) for k, r in rows.items()}
        print(f"--- {arm} (final regions {res['reads'][arm]['final_regions']:.1f}, real {res['real_regions']:.1f})")
        print("step   map      hidden  entropy  xent_real  over  lean=final  lean=real  regions")
        for st in STEPS:
            for name in ("carried", "fresh"):
                r = res["reads"][arm][f"{st}:{name}"]
                print(f"{st:4d}  {name:8s} {r['hidden']:.3f}   {r['entropy']:.3f}    {r['xent_real']:.3f}   "
                      f"{r['xent_real'] - r['entropy']:+.3f}  {r['lean_final']:.3f}      {r['lean_real']:.3f}     "
                      f"{r['regions']:.1f}", flush=True)

    with open(f"{args.out}/result.json", "w") as f:  # the arms' reads survive a failure in path
        json.dump(res, f, indent=1)

    # path: how much of the final layout is fixed at step t by the commits alone, and with the map
    n, s0 = min(64, args.n), int(args.seeds.split(",")[0])
    sub = {k: x[:n] for k, x in bench.items() if k in ("btk", "bpl", "bpv")}
    d = D.ADraw(revise=0.3)
    _, recs = run(A, sub, d, s0, steps=BRANCH)
    hid_at = {t: v[:n] & ~recs[0][j]["kn"] for j, t in enumerate(BRANCH)}
    hid_at[0] = v[:n]
    path = {}
    for t, mode in [(0, "carried")] + [(t, m) for t in BRANCH for m in ("carried", "reset")]:
        fins = [run(A, sub, dataclasses.replace(d, branch=(t, 7777 * (b + 1) + t, mode == "reset")), s0, steps=())[0]
                for b in range(args.branches)]
        H = hid_at[t]
        ag = [float((fins[i][H] == fins[j][H]).float().mean()) for i in range(len(fins)) for j in range(i + 1, len(fins))]
        path[f"{t}:{mode}"] = {"hidden": float(H.sum() / v[:n].sum()), "agree": float(np.mean(ag))}
        print(f"path t {t:3d} {mode:8s} hidden {path[f'{t}:{mode}']['hidden']:.3f}  branch agreement {np.mean(ag):.4f}",
              flush=True)
    res["path"] = path
    with open(f"{args.out}/result.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
