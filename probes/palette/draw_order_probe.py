# When and how do stage A's contradictions arise in a draw, and does a slow start help? A draws held-out windows (real
# plan, real count) at 512 steps under several commit schedules: the same random link order, only how many links each
# step commits differs. Each contradiction (a cut whose ends a path of joins connects: link_errors.contradictions) is
# traced to the step it arose and to whether A could have seen it:
#   seen_cut    the cut was committed while its ends were already connected in the known map (A's error with context)
#   seen_merge  a single join merged two regions a known cut already separated (the forbidden merge, visible to A)
#   same_step   the cut and the joins that close it, or a chain of joins merging the two regions, landed in one step:
#               no forward saw them together, so neither A nor a region feature could
# Schedules: linear (the eval's), ramp (owner 2026-11-20: 1 link a step, doubling every 8 steps up to the linear rate),
# cos (MaskGIT 1 - cos(pi u / 2): slow start, fast end), sig (smoothstep 3u^2 - 2u^3: slow, fast, slow), front (1 - (1-u)^2:
# fast start, slow end). Order: rand (the eval's: links committed together are a uniform random subset, free to touch), or
# ":spread" (the same random order, but a step defers a link that comes within 1 px of one it already commits, so links
# committed together never touch; the known set stays near random). A card job between runs (~1 min an arm on the 4070):
#   ./gpu-job.sh order env CKPT=<A last.pt> NW=32 <A env> .venv/bin/python probes/palette/draw_order_probe.py
import os, sys, time
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
from mdm import OUTT, PK, G
from links_mdm3 import alinks, valid, ncol, stats, LinkNet, CNT, SELF
from link_errors import summary, contradictions

OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]
KIND = ("seen_cut", "seen_merge", "same_step")


def schedule(n, T, name):
    """links committed after each step, (T,) ints ending at n; every step commits at least one while links remain"""
    u = np.arange(1, T + 1) / T
    if name == "ramp":
        cum, c = [], 0
        for t in range(T):
            c += min(2 ** (t // 8), -(-(n - c) // (T - t)))
            cum.append(c)
        return np.array(cum)
    if name.startswith("pow:"):  # pow:k - share u**k by step fraction u; sq is pow:2 (owner 2026-11-20)
        f = u ** float(name[4:])
        return np.minimum(np.maximum(np.round(n * f).astype(int), np.arange(1, T + 1)), n)
    if name.startswith("knee"):  # knee:p:q - share p committed by step fraction q, linear in between (owner 2026-11-20)
        p, q = map(float, name.split(":")[1:])
        f = np.where(u <= q, p * u / q, p + (1 - p) * (u - q) / (1 - q))
        return np.minimum(np.maximum(np.round(n * f).astype(int), np.arange(1, T + 1)), n)
    f = {"linear": u, "cos": 1 - np.cos(np.pi * u / 2), "sq": u ** 2, "sig": 3 * u ** 2 - 2 * u ** 3, "front": 1 - (1 - u) ** 2}[name]
    return np.minimum(np.maximum(np.round(n * f).astype(int), np.arange(1, T + 1)), n)


@torch.no_grad()
def draw(net, m, pl, cums, rank, seed=0):
    """links_mdm3.draw with a per-window schedule and commit order (rank, (b, G, G, 4)); -> drawn links
    ponytail: a copy, since links_mdm3 is imported by the running trainer; fold a schedule arg into it once a run ends"""
    g, dev = torch.Generator().manual_seed(seed), m.device
    v = valid(m)
    lk, kn, soft = torch.zeros(v.shape, device=dev), torch.zeros(v.shape, device=dev), None
    cnt = ncol(m) if CNT else None
    rank = torch.from_numpy(rank).to(dev)
    cum = torch.from_numpy(np.stack(cums)).to(dev)  # (b, T)
    for st in range(cum.shape[1]):
        lo_ = cum[:, st - 1] if st else torch.zeros(len(m), dtype=torch.long, device=dev)
        sel = v & (rank >= lo_[:, None, None, None]) & (rank < cum[:, st][:, None, None, None])
        at = (v & (kn == 0)).any(-1).nonzero() if SELF else sel.any(-1).nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(lk, kn, m != OUTT, pl, at, soft, cnt).float()
        if SELF:
            soft = torch.zeros_like(lk)
            soft[at[:, 0], at[:, 1], at[:, 2]] = lo.sigmoid() * (1 - kn[at[:, 0], at[:, 1], at[:, 2]])
        s = sel[at[:, 0], at[:, 1], at[:, 2]]
        b = (torch.rand(lo.shape, generator=g).to(dev) < lo.sigmoid()).float()
        lk[at[:, 0], at[:, 1], at[:, 2]] = torch.where(s, b, lk[at[:, 0], at[:, 1], at[:, 2]])
        kn = kn + sel.float()
        if st == 0:
            print(f"  first step {time.time() - t0:.1f} s", flush=True)
    return lk.bool().cpu().numpy()


def spread(v, rank, cum):
    """one window: valid (G, G, 4), a random rank, the schedule -> a rank whose steps never commit two links within 1 px:
    each step takes the earliest pending links whose ends are clear of the step's (3x3 dilated) ends, deferring the rest"""
    ys, xs, ch = np.nonzero(v)
    order = np.argsort(rank[ys, xs, ch])
    ends = [(ys[k], xs[k], ys[k] + OFF[ch[k]][0], xs[k] + OFF[ch[k]][1]) for k in order]
    pend, out, prev = list(range(len(order))), np.empty(len(order), int), 0
    for c in cum:
        used, take, skip, j = np.zeros((G + 2, G + 2), bool), [], [], 0
        while len(take) < c - prev and j < len(pend):
            i = pend[j]; j += 1
            y0, x0, y1, x1 = ends[i]
            if used[y0 + 1, x0 + 1] or used[y1 + 1, x1 + 1]:
                skip.append(i); continue
            take.append(i)
            for y, x in ((y0, x0), (y1, x1)):
                used[y:y + 3, x:x + 3] = True
        need = c - prev - len(take)  # the last links of a draw may all be crowded: commit them anyway
        take, skip = take + skip[:need], skip[need:]
        out[take] = np.arange(prev, c)
        pend, prev = skip + pend[j:], c
    r = np.full(v.shape, 2 ** 30)
    r[ys[order], xs[order], ch[order]] = out
    return r


def trace(lk, v, cstep, T):
    """one window: (G, G, 4) drawn links, valid, commit step -> list of (step arose, kind) per contradiction"""
    idx = np.arange(G * G).reshape(G, G)
    ea, eb, ej, es = [], [], [], []
    for ch, (dy, dx) in enumerate(OFF):
        ys, xs = np.nonzero(v[..., ch])
        ea.append(idx[ys, xs]); eb.append(idx[ys + dy, xs + dx]); ej.append(lk[ys, xs, ch]); es.append(cstep[ys, xs, ch])
    ea, eb, ej, es = map(np.concatenate, (ea, eb, ej, es))
    open_ = ~ej  # cuts not yet contradicted
    prev = np.arange(G * G)  # labels at the end of the previous step
    out = []
    for t in range(T):
        on = ej & (es <= t)
        if not (es == t).any():
            continue
        _, lab = connected_components(coo_matrix((np.ones(on.sum()), (ea[on], eb[on])), shape=(G * G,) * 2), directed=False)
        new = open_ & (es <= t) & (lab[ea] == lab[eb])
        if new.any():
            jt = ej & (es == t)
            pa, pb = prev[ea[jt]], prev[eb[jt]]
            direct = set(zip(np.minimum(pa, pb), np.maximum(pa, pb)))
            for k in np.nonzero(new)[0]:
                a, b = prev[ea[k]], prev[eb[k]]
                if es[k] == t:
                    out.append((t, 0 if a == b else 2))
                else:
                    out.append((t, 1 if (min(a, b), max(a, b)) in direct else 2))
            open_ &= ~new
        prev = lab
    return out


def main():
    global t0
    import l4_ar as L4
    import g10e_flow as F
    from pad.gen.colour import from_oklab
    torch.set_num_threads(int(os.environ.get("THREADS", "12")))
    dev = torch.device(os.environ.get("DEV", "cuda"))
    global SEED
    SEED = int(os.environ.get("SEED", "0"))  # rank and draw noise; the windows stay fixed, so seeds pair
    NW, T = int(os.environ.get("NW", "32")), int(os.environ.get("STEPS", "512"))
    names = os.environ.get("SCHED", "linear,ramp,cos,sig,front,linear:spread,front:spread").split(",")
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load("cpu")
    ev = np.random.default_rng(0).permutation(n1)[:NW]
    dino = F.Dino("cpu")
    KC = torch.nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float(), dim=-1)
    net = LinkNet().eval().to(dev)
    ck = torch.load(os.environ["CKPT"], map_location="cpu")
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    tk, ins, _, _ = L4.canvas([maps[k] for k in ev], np.random.default_rng(1), True)
    tk, ins = torch.from_numpy(tk), torch.from_numpy(ins)
    lab = PV[ev][..., 1:].float()[torch.arange(len(tk))[:, None, None], tk.clamp(max=OUTT - 1)]
    im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
    c = (torch.nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
    pl = torch.where(torch.nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)
    m = torch.where(ins, tk, OUTT)
    real, v = alinks(m).bool().numpy(), valid(m).numpy()
    n = v.reshape(len(m), -1).sum(1)
    print(f"{NW} windows, {n.mean():.0f} links each, {T} steps; real contradict {np.mean([contradictions(real[j], v[j]) for j in range(NW)]):.4f}")
    res = {}
    B = int(os.environ.get("BATCH", "32"))
    for name in names:
        t0 = time.time()
        sname, _, order = name.partition(":")
        cums = [schedule(int(k), T, sname) for k in n]
        at = [i for i in (0, 8, 32, 64, 256, 511) if i < T]
        print(f"{name}: links per step at {at}: {np.diff(np.concatenate([[0], cums[0]]))[at]}", flush=True)
        g = np.random.default_rng(SEED)  # the same random order for every arm
        rank = np.stack([np.where(v[j], g.random(v[j].shape), 2).ravel().argsort().argsort().reshape(v[j].shape) for j in range(NW)])
        if order == "spread":
            rank = np.stack([spread(v[j], rank[j], cums[j]) for j in range(NW)])
        dr = np.concatenate([draw(net, m[i:i + B].to(dev), pl[i:i + B].to(dev), cums[i:i + B], rank[i:i + B], seed=i + 1000 * SEED) for i in range(0, NW, B)])
        cstep = np.stack([np.searchsorted(cums[j], rank[j], side="right") for j in range(NW)])
        ev_ = [e for j in range(NW) for e in trace(dr[j], v[j], cstep[j], T)]
        s = summary(dr, real, v)
        share, lone = stats(torch.from_numpy(dr).float(), torch.from_numpy(v))
        k = np.array([e[1] for e in ev_]) if ev_ else np.zeros(0, int)
        st = np.array([e[0] for e in ev_]) if ev_ else np.zeros(0, int)
        hist = np.histogram(st, bins=[0, 16, 64, 128, 256, 384, 512])[0]
        res[name] = s
        np.savez_compressed(f"{os.environ.get('OUT', 'scratchpad/cpu_an/order')}/links_{name.replace(':', '_')}_s{SEED}.npz", drawn=dr, real=real, valid=v)
        print(f"{name} ({time.time() - t0:.0f} s): contradict {s['contradict']:.4f}  area_256+ {s['area_256-']:.3f}  "
              f"violations {s['violations_2x2']:.4f}  regions/win {s['regions_per_win']:.1f}  link share {share:.3f}  lone {lone:.4f}", flush=True)
        print(f"  {len(k)} contradictions: " + "  ".join(f"{KIND[i]} {(k == i).mean() if len(k) else 0:.2f}" for i in range(3))
              + f";  arose at steps 0-15/16-63/64-127/128-255/256-383/384-511: {hist.tolist()}", flush=True)
    rs = summary(real, real, v)
    print(f"real: area_256+ {rs['area_256-']:.3f}  regions/win {rs['regions_per_win']:.1f}")


if __name__ == "__main__":
    main()
