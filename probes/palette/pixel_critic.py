# Exit 2's kill gate (08-the-head-s-view.md): can a causal critic on pixels tell the L4 head's own draws from reals,
# pixel by pixel? It reads only pixels drawn before i in l4_ar's block order (see Critic) and scores a
# candidate colour k for pixel i; trained to tell real (x_<i, x_i) from own, its logit is log p_data / p_model of the
# prefix with k, and since the prefix part is the same for every k, p(k | x_<i) exp(logit_i(k)) / Z is the data's
# conditional (FUDGE, 2104.05218). Reads dump_{train,heldout}_<step>.pkl from l4_ar.py DUMP.
#   ./gpu-job.sh critic .venv/bin/python probes/palette/pixel_critic.py scratchpad/s64r9D2 66400 [epochs]
import os, pickle, sys, time
import numpy as np
import torch
from torch import nn

OUTT = 64
DEV = "cuda" if torch.cuda.is_available() else "cpu"
D_, NL, LR = int(os.environ.get("CD", "64")), int(os.environ.get("CL", "5")), float(os.environ.get("LR", "1e-3"))
EP = int(sys.argv[3]) if len(sys.argv) > 3 else 6


def load(path):
    d = pickle.load(open(path, "rb"))
    n = len(d["real"])
    m = torch.from_numpy(np.stack(d["real"] + d["own"]).astype(np.int64))
    pv = torch.from_numpy(np.stack(d["pv"] + d["pv"]).astype(np.float32))
    return m.to(DEV), pv.to(DEV), torch.cat([torch.ones(n), torch.zeros(n)]).to(DEV)


class Masked(nn.Conv2d):
    def __init__(s, cin, cout, k, a):
        super().__init__(cin, cout, k, padding=k // 2)
        mk = torch.ones_like(s.weight)
        mk[:, :, k // 2, k // 2 + (0 if a else 1):] = 0
        mk[:, :, k // 2 + 1:] = 0
        s.register_buffer("mk", mk)

    def forward(s, x):
        return nn.functional.conv2d(x, s.weight * s.mk, s.bias, padding=s.padding)


def blocks(x):
    """(b, 64, 64, ...) -> (b, 16, 16, 16, ...), each 4x4 block's pixels row by row, as l4_ar.px_blocks"""
    g = x.shape[1] // 4
    return x.reshape(len(x), g, 4, g, 4, *x.shape[3:]).transpose(2, 3).reshape(len(x), g, g, 16, *x.shape[3:])


def neighbours(m):
    """left, up, up-left, up-right colour index of every pixel, OUTT where off the map or not yet drawn: the sampler
    draws 4x4 blocks in raster order, so a block's right column cannot see up-right below the block's top row"""
    pad = nn.functional.pad(m, (1, 1, 1, 0), value=OUTT)
    nb = torch.stack([pad[:, 1:, :-2], pad[:, :-1, 1:-1], pad[:, :-1, :-2], pad[:, :-1, 2:]], -1)
    r, c = torch.arange(m.shape[1], device=m.device)[:, None], torch.arange(m.shape[2], device=m.device)
    nb[..., 3] = nb[..., 3].masked_fill((c % 4 == 3) & (r % 4 != 0), OUTT)
    return nb


class Critic(nn.Module):
    """causal in l4_ar's draw order: a block sees the blocks before it (masked convs on the 16x16 grid) and its own
    pixels before k (a masked linear), then scores candidate colours for pixel k"""

    def __init__(s):
        super().__init__()
        s.c0 = Masked(64, D_, 5, True)
        s.cs = nn.ModuleList([Masked(D_, D_, 3, False) for _ in range(NL)])
        s.win = nn.Linear(64, D_)
        s.pos = nn.Parameter(torch.zeros(16, D_))
        s.register_buffer("tri", torch.ones(16, 16).tril(-1))  # pixel k sees pixels j < k of its block
        s.cand = nn.Sequential(nn.Linear(3 + 4, D_), nn.GELU(), nn.Linear(D_, D_))
        s.out = nn.Sequential(nn.GELU(), nn.Linear(D_, D_), nn.GELU(), nn.Linear(D_, 1))

    def px(s, m, pv):
        """(b, 64, 64) index map -> per-pixel features (Oklab masked to inside, inside flag)"""
        ins = m != OUTT
        lab = torch.gather(pv, 1, m.clamp(max=OUTT - 1).flatten(1)[..., None].expand(-1, -1, 3)).view(*m.shape, 3)
        return torch.cat([lab * ins[..., None], ins[..., None].float()], -1)

    def grid(s, x):
        """per-pixel features (b, 64, 64, 4) -> each block's state from the blocks before it (b, 16, 16, D)"""
        h = nn.functional.gelu(s.c0(blocks(x).flatten(3).permute(0, 3, 1, 2)))
        for c in s.cs:
            h = h + nn.functional.gelu(c(h))
        return h.permute(0, 2, 3, 1)

    def inner(s, xb):
        """a block's pixel features (..., 16, 4) -> what pixel k sees of its block (..., 16, D)"""
        return s.win((s.tri[:, :, None] * xb[..., None, :, :]).flatten(-2)) + s.pos

    def cands(s, lab, eq):
        return s.cand(torch.cat([lab, eq.float()], -1))

    def forward(s, m, pv):
        x = s.px(m, pv)
        st = s.grid(x)[..., None, :] + s.inner(blocks(x))  # (b, 16, 16, 16, D)
        c = s.cands(blocks(x[..., :3]), blocks(neighbours(m) == m[..., None]))
        return s.out(st + c)[..., 0], blocks(m != OUTT)


def run(net, M, PV, Y, train, opt=None, bs=64):
    from sklearn.metrics import roc_auc_score
    idx = torch.randperm(len(M), device=DEV) if train else torch.arange(len(M), device=DEV)
    tot, n, win, ys = 0.0, 0, [], []
    ex = {"flat": [0.0, 0], "change": [0.0, 0]}
    for i in range(0, len(M), bs):
        j = idx[i:i + bs]
        with torch.set_grad_enabled(train):
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                lg, ins = net(M[j], PV[j])
            lg = lg.float()
            y = Y[j].view(-1, *[1] * (lg.dim() - 1)).expand_as(lg)
            l = nn.functional.binary_cross_entropy_with_logits(lg[ins], y[ins])
        if train:
            opt.zero_grad(); l.backward(); opt.step()
        tot += float(l) * int(ins.sum()); n += int(ins.sum())
        if not train:
            win += ((lg * ins).flatten(1).sum(1) / ins.flatten(1).sum(1)).tolist(); ys += Y[j].tolist()
            ch = torch.zeros_like(M[j], dtype=torch.bool); ch[:, :, 1:] = M[j][:, :, 1:] != M[j][:, :, :-1]; ch = blocks(ch)
            for nm, mk in (("flat", ins & ~ch), ("change", ins & ch)):  # own pixels' mean logit by kind, minus reals'
                own, rl = mk & (y == 0), mk & (y == 1)
                ex[nm][0] += float(lg[rl].sum()) - float(lg[own].sum()) * int(rl.sum()) / max(1, int(own.sum()))
                ex[nm][1] += int(rl.sum())
    if train:
        return tot / n
    return tot / n, roc_auc_score(np.array(ys), np.array([float(w) for w in win])), {k: v[0] / max(1, v[1]) for k, v in ex.items()}


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(12)
    Mt, Pt, Yt = load(f"{sys.argv[1]}/dump_train_{sys.argv[2]}.pkl")
    Mh, Ph, Yh = load(f"{sys.argv[1]}/dump_heldout_{sys.argv[2]}.pkl")
    net = Critic().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=0.01)
    print(f"{len(Mt) // 2} train and {len(Mh) // 2} held-out window pairs, {sum(p.numel() for p in net.parameters()) / 1e3:.0f}k params", flush=True)
    for ep in range(EP):
        t0 = time.time()
        lt = run(net, Mt, Pt, Yt, True, opt)
        net.eval()
        lh, auc, ex = run(net, Mh, Ph, Yh, False)
        net.train()
        print(f"epoch {ep}: train bce {lt:.4f}, held-out bce {lh:.4f} (chance 0.6931), window auc {auc:.3f}, "
              f"real-minus-own logit flat {ex['flat']:+.3f} change {ex['change']:+.3f} ({time.time() - t0:.0f} s)", flush=True)
    torch.save(net.state_dict(), f"{sys.argv[1]}/pixel_critic_{sys.argv[2]}_d{D_}l{NL}.pt")
