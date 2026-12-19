# Part 8's T1 and T2 (idea-survey/08-hypotheses-and-tests.md, 2026-11-28) on the AR A (arl1), CPU.
# T1 entropy accounting: arl1's exact NLL of each bench window's real links, in bits, split into boundary tokens (at
# least one of the pixel's existing backward links is a cut) and interior tokens (all joined), with the model's own
# entropy at each; against the scene prior's bits for plan and palette, read off arp3c's last held eval.
# T2 the exposure ladder: keep each bench window's real tokens for rows < r and let arl1 draw the next SPAN rows at
# T 1, for r in RS (r 0 is the saved full draw of the same checkpoint, REF). The tells are read per row as a function of rows since the draw began (lone-pixel share, link share, the
# share of 4x4 cells whose motif never occurs in NVOC real training windows), against the real window's same rows.
# Compounding (H2) predicts near-real rows just after a real prefix that drift with distance; misspecification (H3)
# predicts the first drawn rows already as off as a full draw's.
#   taskset -c 8-19 env PAD_DEVICE=cpu .venv/bin/python probes/palette/hyp_ar.py [A.pt]   env NB (128), RS (56,48,32,16,0),
#   NVOC (20000), T1ONLY
import json
import math
import os
import sys
import time

import numpy as np

sys.path[:0] = [".", "probes/palette"]
NB = int(os.environ.get("NB", 128))
RS = [int(x) for x in os.environ.get("RS", "56,48,32,16,0").split(",")]
NVOC = int(os.environ.get("NVOC", 20000))
BS = 32
SPAN = 16  # rows drawn after each prefix; the full draw (r 0) is REF's, drawn by the same checkpoint at T 1
REF = "scratchpad/arl1/read_t/15707_e7a6e4d57f/links.npz"


def t1(net, bench, R, N, torch):
    m, pl = bench["btk"], bench["bpl"]
    out = {"bits": [], "bnd_bits": [], "int_bits": [], "bnd_n": [], "int_n": [], "bnd_H": [], "int_H": []}
    for s in range(0, len(m), 8):
        mm, pp = m[s:s + 8], pl[s:s + 8]
        v, t = R.tokens(N.valid(mm, 4)), R.tokens(N.alinks(mm, 4))
        cnt = N.ncol(mm) if net.arch.cnt else None
        lo = net(t, mm != N.OUTT, pp, cnt).float().masked_fill(~R.allowed(v), float("-inf")).log_softmax(-1)
        nll = -lo.gather(-1, t[..., None])[..., 0] / math.log(2)
        p = lo.exp()
        H = -(p * lo.nan_to_num(neginf=0)).sum(-1) / math.log(2)
        has, bnd = v > 0, (v > 0) & (t != v)
        intr = has & ~bnd
        out["bits"] += (nll * has).sum((1, 2)).tolist()
        out["bnd_bits"] += (nll * bnd).sum((1, 2)).tolist()
        out["int_bits"] += (nll * intr).sum((1, 2)).tolist()
        out["bnd_n"] += bnd.sum((1, 2)).tolist()
        out["int_n"] += intr.sum((1, 2)).tolist()
        out["bnd_H"] += (H * bnd).sum((1, 2)).tolist()
        out["int_H"] += (H * intr).sum((1, 2)).tolist()
    o = {k: np.array(x) for k, x in out.items()}
    last = [json.loads(l) for l in open("scratchpad/arp3c/metrics.jsonl")][-1]["metrics"]
    cells = float((pl != net.arch.pk).flatten(1).sum(1).float().mean())
    res = {
        "arl1_bits_window": float(o["bits"].mean()), "arl1_nats_token": float(o["bits"].sum() / (o["bnd_n"] + o["int_n"]).sum() * math.log(2)),
        "boundary_token_share": float(o["bnd_n"].sum() / (o["bnd_n"] + o["int_n"]).sum()),
        "boundary_bit_share": float(o["bnd_bits"].sum() / o["bits"].sum()),
        "boundary_bits_per_token": float(o["bnd_bits"].sum() / o["bnd_n"].sum()),
        "interior_bits_per_token": float(o["int_bits"].sum() / o["int_n"].sum()),
        "boundary_entropy_per_token": float(o["bnd_H"].sum() / o["bnd_n"].sum()),
        "interior_entropy_per_token": float(o["int_H"].sum() / o["int_n"].sum()),
        "prior_cell_nll_nats": last["cell_nll"], "prior_pal_nll_nats": last["pal_nll"], "plan_cells_inside": cells,
        "prior_plan_bits_window": last["cell_nll"] * cells / math.log(2), "prior_pal_bits_window": last["pal_nll"] * 64 / math.log(2),
    }
    r = np.random.default_rng(0)
    bs = [o["bnd_bits"][i].sum() / o["bits"][i].sum() for i in [r.integers(0, len(o["bits"]), len(o["bits"])) for _ in range(1000)]]
    res["boundary_bit_share_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["a_share_of_bits"] = res["arl1_bits_window"] / (res["arl1_bits_window"] + res["prior_plan_bits_window"] + res["prior_pal_bits_window"])
    return res


def draw_from(net, m, pl, real_t, r, R, N, torch, temp=1.0, seed=0, stop=None):
    """arlink.ARLink.draw with the first r rows' tokens given (prefilled through the cache in one pass), drawing rows
    r to stop only (the rest stay NONE, all cuts)"""
    G, GG, P = R.G, R.GG, R.P
    dev, b = m.device, len(m)
    ins, vb = m != N.OUTT, R.tokens(N.valid(m, 4))
    ok = R.allowed(vb)
    g = torch.Generator(dev).manual_seed(seed)
    hd = net.arch.d // net.blocks[0].h
    kv = [(torch.zeros(b, blk.h, P + GG, hd), torch.zeros(b, blk.h, P + GG, hd)) for blk in net.blocks]
    tp = torch.full((b, G + 1, G + 2), R.NONE, dtype=torch.long)
    tp[:, 1:r + 1, 1:-1] = real_t[:, :r]
    yx = torch.arange(r * G)
    z = net.prefix(pl, N.ncol(m))
    if r:
        z = torch.cat([z, net.pix(tp, ins, pl, yx // G, yx % G)], 1)
    for blk, c in zip(net.blocks, kv):
        z = blk(z, c, 0)
    for i in range(r * G, (stop or G) * G):
        y, x = divmod(i, G)
        z = net.pix(tp, ins, pl, torch.tensor([y]), torch.tensor([x]))
        for blk, c in zip(net.blocks, kv):
            z = blk(z, c, P + i)
        lo = (net.out(net.norm(z[:, 0])).float() / temp).masked_fill(~ok[:, y, x], float("-inf"))
        tp[:, y + 1, x + 1] = torch.multinomial(lo.softmax(-1), 1, generator=g)[:, 0]
    return R.links(tp[:, 1:, 1:-1])


def rowstats(lk, v, rank):
    """(b, G, G, 4) bool links -> per 4-row band: (lone pixels, inside pixels, joins, link vars, unseen cells, cells)"""
    import hyp_shape as HS
    b, G = lk.shape[:2]
    lk = lk & v
    l4, v4 = lk[..., :2], v[..., :2]
    pins = v.any(-1)
    for ch, (a, e) in enumerate(HS._pairs()):
        pins[(slice(None),) + e] |= v[(slice(None),) + a + (ch,)]
    p = np.pad(l4, ((0, 0), (1, 1), (1, 1), (0, 0)))
    nbl = l4[..., 0] | l4[..., 1] | p[:, 1:-1, :-2, 0] | p[:, :-2, 1:-1, 1]
    lone = pins & ~nbl
    key, full, _ = HS.motifs(lk, v)
    unseen = full & ~np.isin(key, rank)
    band = lambda a: a.reshape(b, G // 4, 4, *a.shape[2:]).sum((2,) + tuple(range(3, a.ndim + 1)))
    return dict(lone=band(lone), ins=band(pins), join=band(l4.sum(-1)), var=band(v4.sum(-1)),
                unseen=unseen.sum(-1), cells=full.sum(-1))


def main():
    import torch
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    from pad.gen.edgecol import arlink as R, nets as N
    from pad.gen.edgecol.eval import load_bench, load_net
    import hyp_shape as HS
    path = sys.argv[1] if len(sys.argv) > 1 else "scratchpad/arl1/t245.pt"
    net, step = load_net(path, "cpu")
    bench = load_bench("cpu")
    os.makedirs("scratchpad/hyp", exist_ok=True)
    res = {"a": [path, step]}
    with torch.no_grad():
        t = time.time()
        res["t1"] = t1(net, bench, R, N, torch)
        print("T1", f"{time.time() - t:.0f}s", json.dumps(res["t1"]), flush=True)
        json.dump(res, open("scratchpad/hyp/ar.json", "w"), indent=1)
        if os.environ.get("T1ONLY"):
            return
        vl, vv = HS.train_reals(NVOC, 0)
        k, f, _ = HS.motifs(vl, vv)
        rank = np.unique(k[f])
        m, pl = bench["btk"][:NB], bench["bpl"][:NB]
        real_t = R.tokens(N.alinks(m, 4))
        v = N.valid(m, 4).numpy()
        real = N.alinks(m, 4).numpy() > 0.5
        res["t2"] = {"real": {kk: x.tolist() for kk, x in rowstats(real, v, rank).items()}}
        ref = np.load(REF)
        assert np.array_equal(ref["real"][:NB], real), "the saved full draw is on another bench"
        res["t2"]["0"] = {kk: x.tolist() for kk, x in rowstats(ref["drawn"][:NB], v, rank).items()}
        drawn = {}
        for r in [x for x in RS if x]:
            t = time.time()
            stop = min(r + SPAN, 64)
            lk = torch.cat([draw_from(net, m[s:s + BS], pl[s:s + BS], real_t[s:s + BS], r, R, N, torch, seed=s, stop=stop)
                            for s in range(0, NB, BS)]).numpy() > 0.5
            drawn[r] = lk
            res["t2"][str(r)] = {kk: x.tolist() for kk, x in rowstats(lk, v, rank).items()}
            print("T2 r", r, f"{time.time() - t:.0f}s", flush=True)
            json.dump(res, open("scratchpad/hyp/ar.json", "w"))
        np.savez_compressed("scratchpad/hyp/t2_links.npz", real=real, valid=v, **{f"r{r}": x for r, x in drawn.items()})
    json.dump(res, open("scratchpad/hyp/ar.json", "w"))


def report(path="scratchpad/hyp/ar.json", n=1000):
    """T2's table: per drawn band (4 rows) after each prefix, each tell's excess over the real window's same band,
    and that excess as a share of the full draw's excess on the same band (1: as off as a full draw, H3; 0: real, H2)"""
    t2 = json.load(open(path))["t2"]
    A = {r: {k: np.array(x, float) for k, x in d.items()} for r, d in t2.items()}
    tells = {"lone": ("lone", "ins"), "share": ("join", "var"), "unseen": ("unseen", "cells")}
    rng = np.random.default_rng(0)
    nb = len(A["real"]["ins"])
    boots = [rng.integers(0, nb, nb) for _ in range(n)]
    def rate(r, t, bands, ix=slice(None)):
        a, b = tells[t]
        return A[r][a][ix][:, bands].sum() / max(A[r][b][ix][:, bands].sum(), 1)
    rows = []
    for r in sorted((k for k in A if k not in ("real", "0")), key=int, reverse=True):
        r0 = int(r) // 4
        for d in range(4):
            bd = r0 + d
            if bd >= 16 or A[r]["ins"][:, bd].sum() == 0:
                continue
            for t in tells:
                ex = lambda ix=slice(None): rate(r, t, [bd], ix) - rate("real", t, [bd], ix)
                full = lambda ix=slice(None): rate("0", t, [bd], ix) - rate("real", t, [bd], ix)
                bs = [ex(i) / full(i) for i in boots if abs(full(i)) > 1e-9]
                rows.append((int(r), d, t, rate("real", t, [bd]), rate(r, t, [bd]), rate("0", t, [bd]), ex() / full(),
                             np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    print("r  rows-in  tell    real    prefix   full    excess/full [95%]")
    for r, d, t, a, b, c, q, lo, hi in rows:
        print(f"{r:2d} {4 * d:2d}-{4 * d + 3:<2d}  {t:6s} {a:.4f}  {b:.4f}  {c:.4f}  {q:5.2f} [{lo:.2f}, {hi:.2f}]")
    return rows


def bad_cuts(lk, v, stop):
    """(b, G, G, 4) links -> (b, 16) per 4-row band: existing links cut although their two pixels are joined by the
    other links (a partition never has one; real windows read 0), and the existing links, both over rows < stop"""
    import torch
    from pad.gen.edgecol import nets as N
    lk, v = lk.copy(), v.copy()
    v[:, stop - 1:, :, 1:] = False  # a link into a row at or past stop
    v[:, stop:] = False
    lk &= v
    t = torch.from_numpy(lk)
    lab = N.labels(t, t.any(-1)).numpy()
    bad = np.zeros(lk.shape, bool)
    for ch, (a, e) in enumerate(__import__("hyp_shape")._pairs()):
        bad[(slice(None),) + a + (ch,)] = v[(slice(None),) + a + (ch,)] & ~lk[(slice(None),) + a + (ch,)] & (
            lab[(slice(None),) + a] == lab[(slice(None),) + e])
    band = lambda x: x.reshape(len(x), 16, 4, -1).sum((2, 3))
    return band(bad), band(v)


def report_cuts(n=1000):
    """T2 on bad cuts: each prefix draw's band rate against the full draw's on the same rows, both cut at the same
    stop row, and the real windows' (0)"""
    z, ref = np.load("scratchpad/hyp/t2_links.npz"), np.load(REF)
    v, nb = z["valid"], len(z["valid"])
    full = ref["drawn"][:nb]
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, nb, nb) for _ in range(n)]
    assert bad_cuts(z["real"], v, 64)[0].sum() == 0, "a real window has a cut inside a region"
    print("r  rows-in  prefix-draw   full-draw   ratio [95%]   (bad cuts per 1000 links)")
    for r in sorted((int(k[1:]) for k in z.files if k.startswith("r") and k != "real"), reverse=True):
        stop = min(r + SPAN, 64)
        bp, vp = bad_cuts(z[f"r{r}"], v, stop)
        bf, vf = bad_cuts(full, v, stop)
        for d in range((stop - r) // 4):
            bd = r // 4 + d
            q = lambda ix: (bp[ix, bd].sum() / vp[ix, bd].sum()) / max(bf[ix, bd].sum() / vf[ix, bd].sum(), 1e-9)
            qs = [q(i) for i in boots]
            print(f"{r:2d} {4 * d:2d}-{4 * d + 3:<2d}  {1000 * bp[:, bd].sum() / vp[:, bd].sum():8.2f}   "
                  f"{1000 * bf[:, bd].sum() / vf[:, bd].sum():8.2f}   {q(slice(None)):.2f} [{np.percentile(qs, 2.5):.2f}, "
                  f"{np.percentile(qs, 97.5):.2f}]")


if __name__ == "__main__":
    report_cuts() if os.environ.get("REPORT") == "cuts" else report() if os.environ.get("REPORT") else main()
