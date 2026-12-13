# What the drawn links still miss against the oracle (real links), card-free. On N held-out windows (plan arm):
#   real   the windows' own links
#   drawnA stage A's links (links_mdm.draw), compared with the real ones: share, lone pixels, impossible 2x2 loops,
#          region count and size
#   B|real / B|drawn   stage B's colours given each, and how far the colours obey the links they were given
# CPU: DEV=cpu N=16 CUDA_VISIBLE_DEVICES= taskset -c 8-19 scratchpad/diag.sh is for mdm_diag; this one is
#   LINKS=1 CKPT_A=scratchpad/links1/last.pt CKPT_B=scratchpad/mdm4/stageB_30.pt DEV=cpu N=16 scratchpad/linkdiag.sh
import json, os, sys
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm, mdm_diag, links_mdm as LM
from mdm import OUTT, G, links, used

DEV, N = mdm_diag.DEV, mdm_diag.N


def regions(lk, ins, labels=False):
    """per window, the sizes of the same-colour regions (components of the link graph) over the inside pixels; with
    labels, each window's (64, 64) component ids instead"""
    out = []
    for k in range(len(lk)):
        idx = np.arange(G * G).reshape(G, G)
        l = lk[k].cpu().numpy() > 0.5
        a, b = [], []
        for ch, (dy, dx) in enumerate([(0, 1), (1, 0), (1, 1), (1, -1)][:l.shape[-1]]):  # every link kind joins a pixel to its (dy, dx) neighbour
            ys, xs = np.nonzero(l[..., ch])
            a.append(idx[ys, xs]); b.append(idx[ys + dy, xs + dx])
        a, b = np.concatenate(a), np.concatenate(b)
        _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (G * G, G * G)), directed=False)
        if labels:
            out.append(lab.reshape(G, G))
            continue
        sz = np.bincount(lab[ins[k].cpu().numpy().ravel()])
        out.append(sz[sz > 0])
    return out


def lstats(lk, m):
    """link share, lone-pixel share, impossible-loop share, regions per window, area share in regions <= 4 px / >= 256 px"""
    ins, v = m != OUTT, LM.valid(m)
    sh, lone = LM.stats(lk, v)
    a, b_, c, d = lk[:, :-1, :-1, 0], lk[:, 1:, :-1, 0], lk[:, :-1, :-1, 1], lk[:, :-1, 1:, 1]  # a-b top, c-d bottom, a-c left, b-d right
    ok = v[:, :-1, :-1, 0] & v[:, 1:, :-1, 0] & v[:, :-1, :-1, 1] & v[:, :-1, 1:, 1]
    loop = ((a + b_ + c + d) == 3) & ok  # three joined sides force the fourth
    rs = regions(lk, m != OUTT)
    allsz = np.concatenate(rs)
    area = allsz.sum()
    return dict(share=sh, lone=lone, loops=float(loop.sum() / ok.sum()), regions=float(np.mean([len(r) for r in rs])),
                small4=float(allsz[allsz <= 4].sum() / area), big256=float(allsz[allsz >= 256].sum() / area),
                median_region=float(np.median(allsz)))


def adherence(m, lk):
    """share of the given links the colours obey (equal where 1, different where 0), over the links that exist"""
    got, v = links(m), LM.valid(m)
    return float((got[v] == lk[v]).float().mean()), float(((got == 1) & (lk == 0) & v).sum() / v.sum()), float(((got == 0) & (lk == 1) & v).sum() / v.sum())


OFFS = [(0, 1), (1, 0), (1, 1), (1, -1)]  # (dy, dx) a link kind joins a pixel to: right, down, down-right, down-left


def pq(dy, dx):
    """index tuples (b, y, x) of the pixels p that have a (dy, dx) neighbour q inside the grid, and of those neighbours"""
    sp = (slice(None), slice(0, G - dy) if dy else slice(None), slice(0, G - dx) if dx > 0 else slice(1, G) if dx < 0 else slice(None))
    sq = (slice(None), slice(dy, G) if dy else slice(None), slice(dx, G) if dx > 0 else slice(0, G - 1) if dx < 0 else slice(None))
    return sp, sq


@torch.no_grad()
def draw_c(net, pv, ins, allow, pl, lk, steps=mdm.STEPS, seed=0):
    """mdm.draw that obeys the links by construction: a committed pixel's colour goes to its whole joined region, and a
    cut forbids the colour of a committed neighbour (a cut inside a joined region is a contradiction and is ignored)"""
    dev = ins.device
    g = torch.Generator(dev).manual_seed(seed)
    b = len(ins)
    m, known = torch.where(ins, 0, OUTT), torch.zeros_like(ins)
    lab = torch.zeros(b, G, G, dtype=torch.long)
    for k, sz in enumerate(regions(lk, ins, labels=True)):
        lab[k] = torch.from_numpy(sz) + k * G * G
    lab = lab.to(dev)
    rank = torch.rand(ins.shape, generator=g, device=dev).masked_fill(~ins, 2).flatten(1).argsort(1).argsort(1).view(ins.shape)
    n = ins.flatten(1).sum(1)[:, None, None]
    v = torch.zeros(lk.shape, dtype=torch.bool, device=dev)
    for ch, (dy, dx) in enumerate(OFFS[:lk.shape[-1]]):
        sp, sq = pq(dy, dx)
        v[sp + (ch,)] = ins[sp] & ins[sq]
    cut = (lk == 0) & v
    for st in range(steps):
        sel = ins & ~known & (rank >= n * st // steps) & (rank < n * (st + 1) // steps)
        at = sel.nonzero()
        if not len(at):
            continue
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lo = net(m, pv, known, allow, pl, at, lk[..., :2]).float()
        w, y, x = at.unbind(1)
        # a cut between two regions: the colour of a committed side is out for the other side's whole region
        forb = torch.zeros(b * G * G, lo.shape[1] + 1, dtype=torch.bool, device=dev)
        for ch, (dy, dx) in enumerate(OFFS[:lk.shape[-1]]):  # every link kind: pixel p joins/cuts to its (dy, dx) neighbour q
            sp, sq = pq(dy, dx)
            ct = cut[sp + (ch,)]
            for P, Q in ((sp, sq), (sq, sp)):
                ok = ct & known[Q] & (lab[P] != lab[Q])
                forb[lab[P][ok], m[Q][ok].clamp(max=lo.shape[1])] = True
        lo = lo.masked_fill(forb[lab[w, y, x]][:, :lo.shape[1]], -1e9)
        c = torch.multinomial(lo.softmax(-1), 1, generator=g)[:, 0]
        col = torch.full((b * G * G,), -1, dtype=torch.long, device=dev)
        col[lab[w, y, x]] = c
        got = col[lab] >= 0
        m = torch.where(got & ins, col[lab].clamp(min=0), m)
        known = known | (got & ins)
    return m


def main():
    cka, ckb = torch.load(os.environ["CKPT_A"], map_location=DEV), torch.load(os.environ["CKPT_B"], map_location=DEV)
    A = LM.LinkNet().to(DEV).eval()
    A.load_state_dict({k[7:]: v for k, v in cka["ema"].items() if k.startswith("module.")})
    B = mdm.Net().to(DEV).eval()
    B.load_state_dict({k[7:]: v for k, v in ckb["ema"].items() if k.startswith("module.")})
    print(f"A {cka['t'] / 60:.0f} train-min, B {ckb['t'] / 60:.0f} train-min", flush=True)
    held, _, _ = mdm_diag.data()
    res = {}
    for name in ("real", "drawnA", "B|real", "B|drawn", "Bc|real", "Bc|drawn"):
        res[name] = []
    for m, pv, pl in held:
        lr = links(m)
        la = LM.draw(A, m, pl, seed=3)
        res["real"].append(lstats(lr, m)); res["drawnA"].append(lstats(la, m))
        for tag, lk in (("real", lr), ("drawn", la)):
            for pre, fn in (("B", mdm.draw), ("Bc", draw_c)):  # Bc: the links enforced while drawing
                if os.environ.get("ONLY_C") and pre == "B":
                    continue
                c = fn(B, pv, m != OUTT, used(m), pl, seed=3, lk=lk)
                s = lstats(links(c), c)
                s["obeys"], s["extra_join"], s["missed_join"] = adherence(c, lk)  # colour joins the links forbade / links the colours cut
                res[f"{pre}|{tag}" if pre == "B" else f"Bc|{tag}"].append(s)
        print(f"batch of {len(m)} done", flush=True)
    for name, rows in res.items():
        if rows:
            print(f"{name:8s}", "  ".join(f"{k} {np.mean([r[k] for r in rows]):.4f}" for k in rows[0]), flush=True)
    os.makedirs(os.path.dirname(os.environ.get("DIAG_OUT", "scratchpad/links1/diag") + "/x"), exist_ok=True)
    json.dump(res, open(os.environ.get("DIAG_OUT", "scratchpad/links1/diag") + "/links_diag.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
