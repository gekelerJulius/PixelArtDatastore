# Can stage A see connectivity? On real held-out maps (links_mdm5's HB: 256 eval windows, real plan), hide a share of the
# links and read A's join probability on hidden links whose two ends a path of KNOWN joins already connects. On a real map
# such a link is always a join (connected means same colour), so p(join) should be ~1 whatever the path length. If it
# falls with the path length, A cannot compute connectivity past its reach: the structural cause of contradictions, and of
# leaks (a join that merges two regions it cannot see as separate). Baseline: hidden links whose ends are not connected.
#   CUDA_VISIBLE_DEVICES= DEV=cpu LINKS_OUT=scratchpad/links2c_720 <links_mdm5 env> .venv/bin/python probes/palette/connect_probe.py
import os, sys
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
from mdm import OUTT, PK, G
from links_mdm3 import alinks, valid, ncol, LinkNet, CNT, SELF

OFF = [(0, 1), (1, 0), (1, 1), (1, -1)]
BINS = (2, 3, 5, 9, 17, 33, 10 ** 6)  # path length in joins: 2, 3-4, 5-8, 9-16, 17-32, 33+


def graph(j):
    """(64, 64, 4) bool joins -> sparse adjacency over the 4096 pixels"""
    idx = np.arange(G * G).reshape(G, G)
    a, b = [], []
    for ch, (dy, dx) in enumerate(OFF):
        ys, xs = np.nonzero(j[..., ch])
        a.append(idx[ys, xs]); b.append(idx[ys + dy, xs + dx])
    a, b = np.concatenate(a), np.concatenate(b)
    return coo_matrix((np.ones(len(a)), (a, b)), shape=(G * G, G * G)).tocsr()


def main():
    import l4_ar as L4
    import g10e_flow as F
    from pad.gen.colour import from_oklab
    dev = os.environ.get("DEV", "cpu")
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    ev = np.random.default_rng(0).permutation(n1)[:max(n1 // 100, 64)]
    dino = F.Dino(dev)
    KC = torch.nn.functional.normalize(torch.from_numpy(np.load(os.environ["PLAN_K"])).float().to(dev), dim=-1)
    net = LinkNet().to(dev).eval()
    ck = torch.load(f"{os.environ['LINKS_OUT']}/last.pt", map_location=dev)
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    rh, rng = np.random.default_rng(1), np.random.default_rng(2)
    rows, fm = [], []  # rate, connected, path length, p(join), true join; rate, distance to a separating cut, p, true
    for i in range(0, 256, 32):
        idx = ev[i:i + 32]
        tk, ins, _, _ = L4.canvas([maps[k] for k in idx], rh, True)
        tk, ins = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
        lab = PV[idx][..., 1:].float()[torch.arange(len(tk))[:, None, None], tk.clamp(max=OUTT - 1)]
        im = torch.where(ins[..., None], (from_oklab(lab) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        with torch.no_grad():
            c = (torch.nn.functional.normalize(dino(im).float(), dim=-1) @ KC.T).argmax(-1).view(-1, 16, 16)
        pl = torch.where(torch.nn.functional.avg_pool2d(ins[:, None].float(), G // 16)[:, 0] > 0.5, c, PK)
        m = torch.where(ins, tk, OUTT)
        lk, v = alinks(m), valid(m)
        for r in (0.5, 0.9):
            hid = v & (torch.rand(v.shape, generator=torch.Generator().manual_seed(i)) < r)
            kn = (v & ~hid).float()
            with torch.no_grad():
                soft = net(lk, kn, m != OUTT, pl, None, cnt=ncol(m) if CNT else None).float().sigmoid() * (1 - kn) if SELF else None
                p = net(lk, kn, m != OUTT, pl, None, soft, ncol(m) if CNT else None).float().sigmoid().numpy()
            L, H = lk.bool().numpy(), hid.numpy()
            for w in range(len(m)):
                A = graph(L[w] & ~H[w])
                _, comp = connected_components(A, directed=False)
                kc_pos = {}  # region pair -> positions of known cuts between them
                for ch2, (dy, dx) in enumerate(OFF):
                    cy, cx = np.nonzero(~L[w][..., ch2] & ~H[w][..., ch2] & v[w, ..., ch2].numpy())
                    for y_, x_, pa, pb in zip(cy, cx, comp[cy * G + cx], comp[(cy + dy) * G + cx + dx]):
                        kc_pos.setdefault((min(pa, pb), max(pa, pb)), []).append((y_, x_))
                kc_pos = {k_: np.array(v_) for k_, v_ in kc_pos.items()}
                for ch, (dy, dx) in enumerate(OFF):
                    ys, xs = np.nonzero(H[w][..., ch])
                    a, b = ys * G + xs, (ys + dy) * G + xs + dx
                    con = comp[a] == comp[b]
                    d = np.full(len(a), -1.0)
                    ci = np.nonzero(con)[0]
                    if len(ci) > 48:
                        ci = rng.choice(ci, 48, replace=False)
                    if len(ci):
                        d[ci] = shortest_path(A, unweighted=True, directed=False, indices=a[ci])[np.arange(len(ci)), b[ci]]
                    keep = ~con | (d >= 0)
                    rows += list(zip([r] * keep.sum(), con[keep], d[keep], p[w, ys, xs, ch][keep], L[w, ys, xs, ch][keep]))
                    # forbidden merges: ends in two regions that a KNOWN cut already separates somewhere (true join 0);
                    # distance (Chebyshev, px) from the link to the nearest such cut
                    ci = np.nonzero(~con)[0]
                    if len(ci) > 64:
                        ci = rng.choice(ci, 64, replace=False)
                    for k in ci:
                        ka, kb = sorted((comp[a[k]], comp[b[k]]))
                        hit = kc_pos.get((ka, kb))
                        dd = -1 if hit is None else np.abs(hit - (ys[k], xs[k])).max(1).min()
                        fm.append((r, dd, p[w, ys[k], xs[k], ch], L[w, ys[k], xs[k], ch]))
        print(f"{i + 32} windows", flush=True)
    f = np.array(fm, dtype=float)
    for r in (0.5, 0.9):
        s = f[f[:, 0] == r]
        u = s[s[:, 1] < 0]
        print(f"hidden {r:.0%}: unconnected ends, no known cut between their regions: {len(u)}, true join {u[:, 3].mean():.3f}, "
              f"mean p(join) {u[:, 2].mean():.3f}")
        k = s[s[:, 1] >= 0]
        print(f"  a known cut separates their regions (true join {k[:, 3].mean():.3f}): distance to it, links, mean p(join), "
              f"share p > 0.5")
        for lo_, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 99)):
            q = k[(k[:, 1] >= lo_) & (k[:, 1] < hi)]
            if len(q):
                print(f"    {lo_:>2}-{hi - 1:<3} {len(q):>7}  {q[:, 2].mean():.3f}  {(q[:, 2] > 0.5).mean():.3f}")
    a = np.array(rows, dtype=float)
    for r in (0.5, 0.9):
        s = a[a[:, 0] == r]
        u = s[s[:, 1] == 0]
        print(f"hidden {r:.0%}: not connected: {len(u)} links, true join {u[:, 4].mean():.3f}, mean p(join) {u[:, 3].mean():.3f}")
        c = s[s[:, 1] == 1]
        print(f"  connected (true join {c[:, 4].mean():.3f}): path length, links, mean p(join), share p < 0.5")
        for lo_, hi in zip(BINS[:-1], BINS[1:]):
            q = c[(c[:, 2] >= lo_) & (c[:, 2] < hi)]
            if len(q):
                print(f"    {lo_:>3}-{hi - 1:<5} {len(q):>7}  {q[:, 3].mean():.3f}  {(q[:, 3] < 0.5).mean():.3f}")


if __name__ == "__main__":
    main()
