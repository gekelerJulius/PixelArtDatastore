# Exit 3, revisable commits (08-the-head-s-view.md): an infill model p(x_i | every other pixel, palette), trained
# on real windows with 15% of the inside pixels hidden (BERT-style), then Gibbs-resamples a draw's edge pixels one
# at a time (rule 11: never in parallel within a window) among the colours the draw already uses. With the data's
# conditionals, Gibbs sweeps move a draw toward the data's distribution; the tile and stat probes put the tell at
# outlines within 16 px, which a two-sided view sees and the raster head cannot.
#   ./gpu-job.sh infill env -u PYTHONPATH .venv/bin/python probes/palette/infill.py train scratchpad/s64r9D4 [minutes]
#   ./gpu-job.sh infill env -u PYTHONPATH .venv/bin/python probes/palette/infill.py refine scratchpad/s64r9D4 <ckpt> <sweeps> <n>
import os, pickle, sys, time
import numpy as np
import torch
from torch import nn

OUTT, D_ = 64, int(os.environ.get("ID", "96"))
TEMP = float(os.environ.get("TEMP", "1"))  # the refine draws from p^(1/TEMP): below 1, it changes only what it is sure of
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def nbrs(m):
    """(b, H, W) -> (b, H, W, 8) the eight neighbours' colour index, OUTT off the map"""
    p = nn.functional.pad(m, (1, 1, 1, 1), value=OUTT)
    H, W = m.shape[1:]
    return torch.stack([p[:, 1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in NB8], -1)


class Infill(nn.Module):
    def __init__(s):
        super().__init__()
        s.inp = nn.Conv2d(5, D_, 3, padding=1)
        s.cs = nn.ModuleList([nn.Conv2d(D_, D_, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 1, 2, 4, 1)])  # ~46 px view
        s.cand = nn.Sequential(nn.Linear(3 + 8, D_), nn.GELU(), nn.Linear(D_, D_))
        s.out = nn.Sequential(nn.GELU(), nn.Linear(D_, D_), nn.GELU(), nn.Linear(D_, 1))

    def forward(s, m, pv, known, allow, at):
        """m (b, H, W) indices, pv (b, 64, 3) Oklab, known (b, H, W) bool, allow (b, 64) bool, at (n, 3) the
        (window, y, x) to score -> logits (n, 64); hidden pixels show nothing, and a hidden neighbour matches no
        candidate. The candidates are scored only where asked: over every pixel they would be 64x the trunk."""
        ins = m != OUTT
        lab = torch.gather(pv, 1, m.clamp(max=OUTT - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*m.shape, 3)
        k = (known & ins)[..., None].float()
        h = s.inp(torch.cat([lab * k, ins[..., None].float(), k], -1).permute(0, 3, 1, 2))
        for c in s.cs:
            h = h + nn.functional.gelu(c(nn.functional.gelu(h)))
        w, y, x = at.unbind(1)
        h = h.permute(0, 2, 3, 1)[w, y, x]
        nb = nbrs(torch.where(known, m, OUTT + 1))[w, y, x]  # hidden neighbours: a value no candidate has
        eq = nb[:, None, :] == torch.arange(OUTT, device=m.device)[:, None]  # (n, 64, 8)
        c = s.cand(torch.cat([pv[w], eq.float()], -1))
        return s.out(h[:, None] + c)[..., 0].masked_fill(~allow[w], -1e4)


def used(m):
    """(b, H, W) -> (b, 64) the colours a window uses"""
    u = torch.zeros(len(m), OUTT + 1, dtype=torch.bool, device=m.device)
    u.scatter_(1, m.flatten(1), True)
    return u[:, :OUTT]


def maps(path, key):
    d = pickle.load(open(path, "rb"))
    return (torch.from_numpy(np.stack(d[key]).astype(np.int64)).to(DEV),
            torch.from_numpy(np.stack(d["pv"]).astype(np.float32)).to(DEV), d)


def train(path, minutes):
    """CE on hidden inside pixels of real windows; held-out CE and accuracy each 2 min, best.pt on held-out CE"""
    torch.manual_seed(0)
    M, P, _ = maps(f"{path}/dump_train_66400.pkl", "real")
    Mh, Ph, _ = maps(f"{path}/dump_heldout_66400.pkl", "real")
    net = Infill().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    t0 = last = time.time(); step, best = 0, 9e9

    def loss(m, pv, g=None):
        ins = m != OUTT
        hid = ins & (torch.rand(m.shape, device=DEV, generator=g) < 0.15)
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
            lo = net(m, pv, ~hid, used(m), hid.nonzero()).float()
        y = m[hid]
        return nn.functional.cross_entropy(lo, y), (lo.argmax(-1) == y).float().mean()

    while time.time() - t0 < minutes * 60:
        j = torch.randint(0, len(M), (32,), device=DEV)
        m = M[j]
        m = torch.where(torch.rand(len(m), 1, 1, device=DEV) < 0.5, m.flip(2), m)  # mirror: safe for scenes
        l, _ = loss(m, P[j])
        opt.zero_grad(); l.backward(); opt.step(); step += 1
        if time.time() - last > 120 or time.time() - t0 >= minutes * 60:
            last = time.time(); net.eval()
            g = torch.Generator(DEV).manual_seed(1)
            with torch.no_grad():
                r = [loss(Mh[i:i + 64], Ph[i:i + 64], g) for i in range(0, len(Mh), 64)]
            net.train()
            ce, acc = (float(torch.stack([x[k] for x in r]).mean()) for k in (0, 1))
            torch.save(net.state_dict(), f"{path}/infill_last.pt")  # the 30-min clock is the 2-min eval here
            if ce < best:
                best = ce; torch.save(net.state_dict(), f"{path}/infill_best.pt")
            print(f"step {step} ({(time.time() - t0) / 60:.0f} min): train ce {float(l):.3f}, held-out ce {ce:.3f}, "
                  f"acc {acc:.3f}{' best' if ce == best else ''}", flush=True)


@torch.no_grad()
def refine(net, m, pv, sweeps, temp=TEMP, seed=0):
    """Gibbs over each window's edge pixels (a 4-neighbour differs), one pixel a window per step, in a random order;
    the edge set is re-read each sweep. Colours: those the window uses."""
    g = torch.Generator(DEV).manual_seed(seed)
    m, allow = m.clone(), used(m)
    ins = m != OUTT
    b = torch.arange(len(m), device=DEV)
    for sw in range(sweeps):
        nb = nbrs(m)[..., [1, 3, 4, 6]]
        edge = ins & ((nb != m[..., None]) & (nb != OUTT)).any(-1)
        order = [e.nonzero()[:, 0][torch.randperm(int(e.sum()), generator=g, device=DEV)] for e in edge.flatten(1)]
        n = max(len(o) for o in order)
        for t in range(n):
            pos = torch.stack([o[t] if t < len(o) else o.new_tensor(-1) for o in order])
            act = pos >= 0
            y, x = pos.clamp(min=0) // m.shape[2], pos.clamp(min=0) % m.shape[2]
            known = torch.ones_like(ins); known[b, y, x] = ~act
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                lo = net(m, pv, known, allow, torch.stack([b, y, x], 1)).float()
            k = torch.multinomial((lo / temp).softmax(-1), 1, generator=g)[:, 0]
            m[b[act], y[act], x[act]] = k[act]
    return m


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 30)
    else:  # refine N own draws, and their reals as the control, then save both for dump_probe (it reads own vs real)
        path, ck, sw, n = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        net = Infill().to(DEV).eval(); net.load_state_dict(torch.load(ck, map_location=DEV))
        G, P, d = maps(f"{path}/dump_train_66400.pkl", "own")  # the infill net saw reals only, so train draws are fair
        d = {k: v[:n] if isinstance(v, list) else v for k, v in d.items()}
        G, P = G[:n], P[:n]
        R = torch.from_numpy(np.stack(d["real"]).astype(np.int64)).to(DEV)
        t0 = time.time()
        Gr = torch.cat([refine(net, G[i:i + 208], P[i:i + 208], sw) for i in range(0, len(G), 208)])
        Rr = torch.cat([refine(net, R[i:i + 208], P[i:i + 208], sw, seed=1) for i in range(0, len(R), 208)])
        print(f"refined {len(G)} draws and {len(R)} reals, {sw} sweeps, {time.time() - t0:.0f} s; "
              f"pixels changed: draws {float((Gr != G).float().mean()):.4f}, reals {float((Rr != R).float().mean()):.4f}", flush=True)
        for nm, own in (("draws", Gr), ("reals", Rr)):
            out = dict(d, own=[x.cpu().numpy().astype(np.int16) for x in own])
            os.makedirs(f"{path}/refined_{nm}_{sw}_t{TEMP:g}", exist_ok=True)
            pickle.dump(out, open(f"{path}/refined_{nm}_{sw}_t{TEMP:g}/dump_train_66400.pkl", "wb"))
