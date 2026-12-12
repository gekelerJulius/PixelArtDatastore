# Region-native stage B (owner, 2026-11-20, docs .../8-any-vs-raster/16-region-b-and-dither.md). A join means one
# colour, so B colours regions, not pixels: a region is a component of all four link kinds, B pools its pixel features
# over the region and draws one colour for it, and a known touching region's colour is never offered (on real links two
# touching regions always differ, so this is B's definition, not a correction). On the real links B with region fill
# still gives its dots a colour from nowhere nearby (stray 0.68 against 0.44 real, AUC 0.80), so B now sees what a dot
# needs, all of it known at draw time:
#   per pixel: its region's size, extent and a random id, the id and known colour of its host (the one region all
#     around it), the diagonal links;
#   per candidate colour: is it known within 2 / 4 / 8 px of the region, its density within 4 px, how often the host's
#     known dots use it, how common it is in the window (pixels and regions).
# Warm start from the pixel B (INIT=scratchpad/mdm4/stageB_30.pt): new stem channels and candidate inputs start at zero.
# BORDER=size commits regions largest first, dots last; else in a random order. Trainer, data, evals: mdm.py's.
#   ./gpu-job.sh breg scratchpad/queue_breg.sh
#   CUDA_VISIBLE_DEVICES= .venv/bin/python probes/palette/b_region.py check
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LINKS", "1")
import mdm  # noqa: E402
from links_reg import OFF, _sl, labels  # noqa: E402

G, OUTT, W, GG = mdm.G, mdm.OUTT, mdm.W, mdm.G * mdm.G
# COVER=1 (owner 2026-11-21): B left a palette colour unused in 54% of scenes (paired, on real links) and never used
# more. Every palette colour appears in the real window, so B gets per candidate "no known region uses it yet" and that
# flag scaled by the colours still owed per uncoloured region (near 1: each region left must take a new colour).
COVER = os.environ.get("COVER") == "1"
NFR, NC = 16, 8 + 2 * COVER  # region features per pixel, candidate features


def links4(m):
    """(b, G, G) tokens -> (b, G, G, 4) float: same colour as the (dy, dx) neighbour for links_reg's OFF, both inside"""
    ins, o = m != OUTT, torch.zeros(*m.shape, 4, device=m.device)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        o[..., ch][sa] = ((m[sa] == m[sb]) & ins[sa] & ins[sb]).float()
    return o


def _shift8(x, fill):
    p = nn.functional.pad(x, (1, 1, 1, 1), value=fill)
    return torch.stack([p[:, 1 + dy:1 + dy + G, 1 + dx:1 + dx + G] for dy, dx in mdm.NB8], -1)


@torch.no_grad()
def regions(lk, ins, g=None):
    """the link graph's regions, fixed for a whole draw: ids are window * GG + the region's smallest pixel index"""
    b, dev = len(ins), ins.device
    v = torch.zeros(*ins.shape, 4, dtype=torch.bool, device=dev)
    for ch, (dy, dx) in enumerate(OFF):
        sa, sb = _sl(dy, dx)
        v[..., ch][sa] = ins[sa] & ins[sb]
    gl = labels((lk > 0.5) & v, ins) + torch.arange(b, device=dev)[:, None, None] * GG
    N, flat, insf = b * GG, gl.flatten(), ins.flatten()
    size = torch.zeros(N, device=dev).index_add_(0, flat, insf.float())
    nl, nin = _shift8(gl, -1), _shift8(ins, False)
    ok = nin & (nl != gl[..., None]) & ins[..., None]
    src, nbr = gl[..., None].expand_as(nl)[ok], nl[ok]  # touching (region, other region) pairs, one per pixel side
    lo = torch.full((N,), N, device=dev).scatter_reduce(0, src, nbr, "amin")
    hi = torch.full((N,), -1, device=dev).scatter_reduce(0, src, nbr, "amax")
    host = torch.where(lo == hi, lo, -1)
    yy, xx = torch.meshgrid(torch.arange(G, device=dev), torch.arange(G, device=dev), indexing="ij")
    ext = []
    for c in (yy.expand(b, G, G).flatten().float(), xx.expand(b, G, G).flatten().float()):
        a = torch.full((N,), 1e9, device=dev).scatter_reduce(0, flat, torch.where(insf, c, 1e9), "amin")
        z = torch.full((N,), -1e9, device=dev).scatter_reduce(0, flat, torch.where(insf, c, -1e9), "amax")
        ext.append((z - a + 1).clamp(min=1).log2() / 6)
    isreg = size > 0  # an id with inside pixels; outside pixels keep their own id at size 0
    rid = torch.randn(N, 4, device=dev, generator=g)
    return {"gl": gl, "size": size, "host": host, "ext": torch.stack(ext, 1), "rid": rid, "isreg": isreg,
            "src": src, "nbr": nbr, "lk": lk}


def _state(R, m, known):
    """per region id: known, colour (OUTT unknown)"""
    flat, kf = R["gl"].flatten(), known.flatten() & (m.flatten() != OUTT)
    kreg = torch.zeros(len(R["size"]), dtype=torch.bool, device=m.device)
    kreg[flat[kf]] = True
    col = torch.full((len(R["size"]),), OUTT, dtype=torch.long, device=m.device)
    col[flat[kf]] = m.flatten()[kf]
    return kreg, col


class Net(mdm.Net):
    def __init__(s):
        super().__init__()
        s.stem = nn.Conv2d(5 + 4 + NFR, W, 3, padding=1)
        del s.cand
        s.cand2 = nn.Sequential(nn.Linear(3 + NC, W), nn.GELU(), nn.Linear(W, W))

    def load_state_dict(s, sd, *a, **k):
        if "cand.0.weight" in sd:  # the pixel B: its neighbour-equal inputs mean nothing for a region, so they start at 0
            sd = dict(sd)
            for n in ("0.weight", "0.bias", "2.weight", "2.bias"):
                sd["cand2." + n] = sd.pop("cand." + n)
            sd["cand2.0.weight"] = sd["cand2.0.weight"].clone()
            sd["cand2.0.weight"][:, 3:] = 0
        w = sd["cand2.0.weight"]
        if w.shape[1] < 3 + NC:  # a B without COVER's candidate inputs: they start at zero
            sd = dict(sd)
            sd["cand2.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], 3 + NC - w.shape[1])], 1)
        return super().load_state_dict(sd, *a, **k)

    def forward(s, m, pv, known, allow, pl, R, q):
        """m (b, G, G) tokens, pv (b, 64, 3) Oklab, known (b, G, G), allow (b, 64), pl (b, 16, 16), R regions(),
        q (n,) region ids -> logits (n, 64)"""
        b, dev, N = len(m), m.device, len(R["size"])
        ins = m != OUTT
        kn = known & ins
        kreg, col = _state(R, m, kn)
        gl, host, size = R["gl"], R["host"], R["size"]
        win = torch.arange(N, device=dev) // GG
        hk = (host >= 0) & kreg[host.clamp(min=0)]
        hcol = pv[win, col[host.clamp(min=0)].clamp(max=OUTT - 1)] * hk[:, None]
        enc = (size <= 4) & (host >= 0)
        hrid = R["rid"][host.clamp(min=0)] * (host >= 0)[:, None]
        reg = torch.cat([(size.clamp(min=1).log2() / 12)[:, None], R["ext"], R["rid"], hrid, enc[:, None].float(),
                         hcol, hk[:, None].float()], 1)  # (N, NFR)
        lab = torch.gather(pv, 1, m.clamp(max=OUTT - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*m.shape, 3)
        k = kn[..., None].float()
        x = torch.cat([lab * k, ins[..., None].float(), k, R["lk"], reg[gl] * ins[..., None]], -1)
        h = s.stem(x.permute(0, 3, 1, 2))
        for c in s.c1:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        z = s.down(h).flatten(2).transpose(1, 2) + s.pos
        z = z + s.plan(pl).repeat_interleave(2, 1).repeat_interleave(2, 2).flatten(1, 2)
        for blk in s.blocks:
            z = blk(z)
        h = h + s.up(s.norm(z).transpose(1, 2).reshape(b, mdm.D, G // 2, G // 2))
        for c in s.c2:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        flat, insf = gl.flatten(), ins.flatten()
        hp = h.permute(0, 2, 3, 1).reshape(N, -1).float()
        hr = torch.zeros(N, hp.shape[1], device=dev).index_add_(0, flat[insf], hp[insf]) / size.clamp(min=1)[:, None]
        # candidate features, from the known colours only
        oh = nn.functional.one_hot(torch.where(kn, m, OUTT), OUTT + 1)[..., :OUTT].permute(0, 3, 1, 2).float()
        cf = []
        for r in (2, 4, 8):
            d = nn.functional.max_pool2d(oh, 2 * r + 1, 1, r).permute(0, 2, 3, 1).reshape(N, OUTT)
            cf.append(torch.zeros(N, OUTT, device=dev).scatter_reduce_(0, flat[insf, None].expand(-1, OUTT), d[insf], "amax")[q])
        d = nn.functional.avg_pool2d(oh, 9, 1, 4, count_include_pad=False).permute(0, 2, 3, 1).reshape(N, OUTT)
        cf.append((torch.zeros(N, OUTT, device=dev).index_add_(0, flat[insf], d[insf]) / size.clamp(min=1)[:, None])[q])
        kd = kreg & enc  # known dots, by host
        sib = torch.zeros(N, OUTT, device=dev)
        sib.index_put_((host[kd], col[kd]), torch.ones(int(kd.sum()), device=dev), accumulate=True)
        sq = sib[host[q].clamp(min=0)] * (host[q] >= 0)[:, None]
        cf += [sq / sq.sum(1, keepdim=True).clamp(min=1), sq.log1p() / 3]
        wpx = oh.sum((2, 3))
        wreg = torch.zeros(b, OUTT + 1, device=dev).index_put_((win[kreg], col[kreg]), torch.ones(int(kreg.sum()), device=dev), accumulate=True)[:, :OUTT]
        cf += [wpx.log1p()[win[q]] / 8, wreg.log1p()[win[q]] / 5]
        if COVER:
            hid = R["isreg"] & ~kreg
            nh = torch.zeros(b, device=dev).index_add_(0, win[hid], torch.ones(int(hid.sum()), device=dev))
            un = (allow & (wreg == 0)).float()
            owed = un.sum(1) / nh.clamp(min=1)
            cf += [un[win[q]], (un * owed.clamp(max=2)[:, None] / 2)[win[q]]]
        cf = torch.stack(cf, -1)  # (n, 64, NC)
        lo = s.out(hr[q][:, None] + s.cand2(torch.cat([pv[win[q]], cf], -1)))[..., 0].float()
        # a known touching region's colour is never this region's (exact on real links); dropped if nothing is left
        tk = kreg[R["nbr"]]
        forb = torch.zeros(N, OUTT + 1, dtype=torch.bool, device=dev)
        forb[R["src"][tk], col[R["nbr"][tk]]] = True
        ok = allow[win[q]]
        f = forb[q, :OUTT] & ok
        f &= (ok & ~f).any(1, keepdim=True)
        return lo.masked_fill(~ok, -1e4).masked_fill(f, -1e4)


def loss(net, m, pv, pl, g=None, rate=None, nmax=6144):
    """CE on each hidden region's colour, one term a region (dots weigh as much as a sky); a U^(1/RP) share of each
    window's regions hidden"""
    ins = m != OUTT
    R = regions(links4(m), ins, g)
    N, dev = len(R["size"]), m.device
    win = torch.arange(N, device=dev) // GG
    r = torch.rand(len(m), device=dev, generator=g) ** (1 / mdm.RP) if rate is None else torch.full((len(m),), rate, device=dev)
    hidreg = R["isreg"] & (torch.rand(N, device=dev, generator=g) < r[win])
    q = hidreg.nonzero()[:, 0]
    if len(q) > nmax:
        q = q[torch.randperm(len(q), device=dev, generator=g)[:nmax]]
    tcol = torch.zeros(N, dtype=torch.long, device=dev)
    tcol[R["gl"][ins]] = m[ins]
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        lo = net(m, pv, ~hidreg[R["gl"]], mdm.used(m), pl, R, q)
    return nn.functional.cross_entropy(lo.float(), tcol[q])


@torch.no_grad()
def draw(net, pv, ins, allow, pl, steps=mdm.STEPS, temp=mdm.TEMP, seed=0, lk=None):
    """a share of each window's regions committed a step, one colour each, in random or size order (BORDER)"""
    dev, b = ins.device, len(ins)
    g = torch.Generator(dev).manual_seed(seed)
    R = regions(lk, ins, g)
    N = b * GG
    score = torch.rand(N, device=dev, generator=g) - (R["size"] if os.environ.get("BORDER") == "size" else 0)
    rank = score.masked_fill(~R["isreg"], float("inf")).view(b, GG).argsort(1).argsort(1).flatten()
    nreg = R["isreg"].view(b, GG).sum(1).repeat_interleave(GG)
    m, known = torch.where(ins, 0, OUTT), torch.zeros_like(ins)
    col = torch.full((N,), -1, dtype=torch.long, device=dev)
    for st in range(steps):
        q = (R["isreg"] & (rank >= nreg * st // steps) & (rank < nreg * (st + 1) // steps)).nonzero()[:, 0]
        if not len(q):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(m, pv, known, allow, pl, R, q).float()
        col[q] = torch.multinomial((lo / temp).softmax(-1), 1, generator=g)[:, 0]
        got = (col[R["gl"]] >= 0) & ins
        m, known = torch.where(got, col[R["gl"]].clamp(min=0), m), got
    return m


def _bench_hook():
    """mdm.train's suite also reads the dot statistics (dither_probe.py) and, as B assigns colours and DINO barely sees
    a hue, b_colour_read's colour critic and the colour stats' gaps on each eval's draws (owner 2026-11-21)"""
    import l2_ar as L2
    import numpy as np
    import dither_probe as DP
    from sklearn.metrics import roc_auc_score
    from pad.gen.evaluate import Reference
    path = list(sys.path)
    from b_colour_read import colour_auc
    sys.path[:] = path  # b_colour_read puts probes/palette first, whose l2_ar / g10e_flow are old
    orig = L2.bench

    def bench(dev):
        b, tx = orig(dev)
        su, reals = b["suite"], [np.asarray(v.convert("RGB") if hasattr(v, "convert") else v)[..., :3] for v in b["real"]]
        rt, ref = DP.table(reals), Reference(reals)

        class Suite:
            def cheap(s, ims):
                try:
                    dt = DP.table(ims)
                    print("  dots: " + "  ".join(
                        f"{k} {np.nanmean(dt[k]):.3f} (real {np.nanmean(rt[k]):.3f}, auc "
                        f"{roc_auc_score(np.r_[np.zeros(len(rt[k])), np.ones(len(dt[k]))], np.nan_to_num(np.r_[rt[k], dt[k]])):.3f})"
                        for k in ("regions", "coh", "stray", "dith")), flush=True)
                except Exception as e:
                    print(f"dots failed: {e!r}", flush=True)
                try:
                    g = ref.gap(ims)
                    print(f"  colour: colour_auc {colour_auc(reals, ims):.3f} (real vs real 0.564)  gaps "
                          + "  ".join(f"{k} {g[k]:+.3f}" for k in ("log_colours", "Lrange", "chroma", "pal_gap", "dither", "soft")), flush=True)
                except Exception as e:
                    print(f"colour failed: {e!r}", flush=True)
                r = su.cheap(ims)
                calls[0] += 1
                extras(su, ref, reals, clips[-1] if clips else None, ims, *r, critic=calls[0] % 2 == 1)  # plan arm first
                return r
        b["suite"] = Suite()
        return b, tx
    L2.bench = bench
    import l4_ar as L4  # the module mdm.train imports: catch its CLIP judge for the scene retrieval
    calls, clips, init = [0], [], L4.Clip.__init__

    def clip_init(s, *a, **k):
        init(s, *a, **k)
        clips.append(s)
    L4.Clip.__init__ = clip_init


def extras(su, ref, reals, clip, ims, out, S, D, critic=True, steps=300):
    """free or cheap reads beside the suite (owner 2026-11-21). Draw j is scene j redrawn on its real links:
    scene: does each draw stay nearest its own real (rank of the own real among the 256 by DINO / CLIP cosine);
    paired: per-scene stat gaps (draw - own real) / reals' IQR with a 95% CI, far less noisy than the median gaps;
    more: the suite's own keys mdm drops, plus PRDC on DINO (precision / recall / density / coverage);
    critic: the ConvNeXt-T pixel critic (gen_metrics.strong_auc, paired folds) on the plan arm only, as it costs ~2 min"""
    import time
    import numpy as np
    import prdc
    from pad.gen.evaluate import STATS, pixel_stats
    from probes.gen_metrics import _auc_ci, strong_auc
    n = len(ims)
    try:
        def ret(X, R):
            X, R = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (np.asarray(X, float), np.asarray(R, float)))
            sim = X @ R.T
            rk = (sim > sim.diagonal()[:, None]).sum(1)
            return f"r1 {np.mean(rk == 0):.3f} r10 {np.mean(rk < 10):.3f} med_rank {np.median(rk):.0f}"
        line = f"  scene (of {n}): dino {ret(D, su.D)}"
        if clip is not None:
            line += f"  clip {ret(clip.feats(ims), clip.R)}"
        d = (np.array([pixel_stats(a) for a in ims]) - ref.X) / ref.iqr
        ncol = lambda a: len(np.unique(np.asarray(a)[..., :3].reshape(-1, 3), axis=0))
        nd, nr = np.array([ncol(a) for a in ims]), np.array([ncol(a) for a in reals])
        print(line + "\n  paired: " + "  ".join(f"{k} {d[:, STATS.index(k)].mean():+.3f}±{1.96 * d[:, STATS.index(k)].std() / n ** .5:.3f}"
                                     for k in ("log_colours", "Lrange", "chroma", "pal_gap", "dither", "soft", "edge", "isolated"))
              + f"  fewer_colours {np.mean(nd < nr):.2f} more {np.mean(nd > nr):.2f}", flush=True)
        p = prdc.compute_prdc(su.D, D, nearest_k=5)
        print("  more: " + "  ".join(f"{k} {out[k]:.3f}" if isinstance(out[k], float) else f"{k} {out[k]}" for k in
                                     ("cooc_tv", "dino_margin", "worst_stat", "sig_var", "sig_spread", "sig_clusters", "sig_hit", "cap_cos", "cap_r1") if k in out)
              + "  dino_prdc " + " ".join(f"{v:.3f}" for v in p.values()), flush=True)
    except Exception as e:
        print(f"extras failed: {e!r}", flush=True)
    if not critic:
        return
    try:
        t0 = time.time()
        # strong_auc stacks one size; the bench windows vary (up to 64 px), so pad both sides to the largest. Each draw has
        # its own real's size, so the padding is no tell (`same` checks it)
        H, W = (max(a.shape[i] for a in [*ims, *reals]) for i in (0, 1))
        pad = lambda a: np.pad(np.asarray(a)[..., :3], ((0, H - a.shape[0]), (0, W - a.shape[1]), (0, 0)))  # noqa: E731
        same = np.mean([np.asarray(a).shape[:2] == np.asarray(r).shape[:2] for a, r in zip(ims, reals)])
        sc, lb = strong_auc([pad(a) for a in ims], [pad(r) for r in reals], su.groups(n, True),
                            "cuda" if torch.cuda.is_available() else "cpu", steps=steps)
        a, lo, hi = _auc_ci(lb, sc)
        print(f"  critic: pixel_auc {a:.3f} [{lo:.3f}, {hi:.3f}] ({time.time() - t0:.0f} s; sizes paired {same:.2f})", flush=True)
    except Exception as e:
        print(f"critic failed: {e!r}", flush=True)
    torch.cuda.empty_cache()


def check():
    torch.manual_seed(0)
    net = Net()
    col = nn.functional.interpolate(torch.randint(0, 6, (2, 1, 8, 8)).float(), size=G)[:, 0].long()
    col = torch.where(torch.rand(2, G, G) < 0.03, 7, col)  # dots
    col[1, 40:] = OUTT
    pv, pl = torch.randn(2, OUTT, 3), torch.randint(0, mdm.PK, (2, 16, 16))
    l = loss(net, col, pv, pl)
    l.backward()
    assert l.isfinite() and net.stem.weight.grad is not None and net.cand2[0].weight.grad is not None
    lk = links4(col)
    R = regions(lk, col != OUTT)
    flat = R["gl"].flatten()[(col != OUTT).flatten()]
    tc = col[col != OUTT]
    assert (torch.zeros(len(R["size"]), dtype=torch.long).index_reduce_(0, flat, tc, "amax", include_self=False)[flat] == tc).all(), "a region is one colour"
    assert (col.flatten()[R["src"]] != col.flatten()[R["nbr"]]).all(), "touching regions differ on real links"
    d = draw(net.eval(), pv, col != OUTT, mdm.used(col), pl, steps=4, lk=lk)
    assert ((d == OUTT) == (col == OUTT)).all() and (d[col != OUTT] < 8).all(), "draw fills the inside, from allowed colours"
    df = d.flatten()[(col != OUTT).flatten()]
    assert (torch.zeros(len(R["size"]), dtype=torch.long).index_reduce_(0, flat, df, "amax", include_self=False)[flat] == df).all(), "each region one colour"
    sd = {k: v for k, v in mdm.Net().state_dict().items()}
    sd["stem.weight"] = torch.cat([sd["stem.weight"], sd["stem.weight"].new_zeros(W, 2 + NFR, 3, 3)], 1)
    Net().load_state_dict(sd)
    print(f"check ok: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, loss {float(l):.3f}, "
          f"{int(R['isreg'].sum())} regions, {int((R['host'][R['isreg']] >= 0).sum())} with a host")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        mdm.Net, mdm.loss, mdm.draw, mdm.links = Net, loss, draw, links4
        sys.path[:0] = [".", "scratchpad"]
        _bench_hook()
        mdm.train()
