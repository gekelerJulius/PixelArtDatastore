"""Option 6 for A (part 29, part 31): stage A as an autoregressive model over per-pixel link tokens, in raster order.

Each pixel's token is its four backward links, as bits: to its left (kind 0 stored there), up (kind 1), up-left (kind
2) and up-right (kind 3) neighbours, so the 4096 tokens of a window hold every link once and the model's likelihood is
exact. Why: the masked diffusion A draws off-model (learning 60) and the causal scene prior beat the masked one by 0.6
DINO in the chain once cooled (part 25). A token's bits whose link does not exist (a neighbour outside) are masked
in the loss and the draw: that is the window's shape, not a correction of the model.

Inputs at a pixel: the tokens of those four neighbours (all earlier in raster order, so nothing leaks), its inside
flag, row and column, and its plan cell; before the pixels, a prefix of the colour count and the 256 plan cells, so
every pixel sees the whole plan. Causal attention over prefix + pixels; the draw keeps a KV cache."""
import torch
from torch import nn

from pad.gen.edgecol import nets as N

G, GG, P = N.G, N.GG, 1 + 256  # P: the prefix, the count's slot then the plan cells
NT, NONE = 16, 16  # token classes; NONE fills a neighbour off the canvas


def tokens(lk):
    """(b, G, G, 4) links (or valid flags) -> (b, G, G) int: each pixel's backward links as bits 1 left, 2 up, 4 up-left,
    8 up-right"""
    lk = lk.long()
    t = torch.zeros(lk.shape[:3], dtype=torch.long, device=lk.device)
    t[:, :, 1:] += lk[:, :, :-1, 0]
    t[:, 1:, :] += 2 * lk[:, :-1, :, 1]
    t[:, 1:, 1:] += 4 * lk[:, :-1, :-1, 2]
    t[:, 1:, :-1] += 8 * lk[:, :-1, 1:, 3]
    return t


def links(t):
    """tokens() inverse -> (b, G, G, 4) float"""
    o = torch.zeros(*t.shape, 4, device=t.device)
    o[:, :, :-1, 0] = (t[:, :, 1:] & 1).float()
    o[:, :-1, :, 1] = (t[:, 1:, :] >> 1 & 1).float()
    o[:, :-1, :-1, 2] = (t[:, 1:, 1:] >> 2 & 1).float()
    o[:, :-1, 1:, 3] = (t[:, 1:, :-1] >> 3 & 1).float()
    return o


def allowed(vb):
    """(...) valid-bit tokens -> (..., 16) bool: the classes that set no bit of a missing link"""
    return (torch.arange(NT, device=vb.device) & ~vb[..., None]) == 0


class CBlock(nn.Module):
    """pre-norm causal attention + MLP; with a cache (K, V) it writes its keys at `n` and reads everything before"""

    def __init__(s, d, h=6):
        super().__init__()
        s.h, s.n1, s.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, z, kv=None, n=0):
        q, k, v = s.qkv(s.n1(z)).view(*z.shape[:2], 3, s.h, -1).permute(2, 0, 3, 1, 4)
        L = z.shape[1]
        if kv is not None:
            kv[0][:, :, n:n + L], kv[1][:, :, n:n + L] = k, v
            k, v = kv[0][:, :, :n + L], kv[1][:, :, :n + L]
        assert L == 1 or n == 0, "a cached step is one token, or the prefill from 0"
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=L > 1)
        z = z + s.o(a.transpose(1, 2).flatten(2))
        return z + s.mlp(s.n2(z))


class ARLink(nn.Module):
    """reads N.Arch's d, depth, pk and cnt; the rest of Arch is the masked A's"""

    def __init__(s, a):
        super().__init__()
        assert a.nl == 4 and not (a.self_cond or a.regf or a.det or a.pf or a.lsd or a.pal), "ARLink: d, depth, pk, cnt"
        s.arch, d = a, a.d
        s.tok = nn.ModuleList([nn.Embedding(NT + 1, d) for _ in range(4)])  # left, up, up-left, up-right
        s.ins = nn.Embedding(2, d)
        s.row, s.col = nn.Parameter(torch.randn(G, d) * 0.02), nn.Parameter(torch.randn(G, d) * 0.02)
        s.plan = nn.Embedding(a.pk + 2, d)  # pk outside, pk + 1 dropped
        s.ppos = nn.Parameter(torch.randn(P, d) * 0.02)
        s.cnt = nn.Embedding(66, d)  # 0 unknown, 1-64 colours; unused (index 0) without arch.cnt
        s.blocks = nn.ModuleList([CBlock(d) for _ in range(a.depth)])
        s.norm, s.out = nn.LayerNorm(d), nn.Linear(d, NT)

    def prefix(s, pl, cnt):
        c = cnt if s.arch.cnt and cnt is not None else torch.zeros(len(pl), dtype=torch.long, device=pl.device)
        return torch.cat([s.cnt(c)[:, None], s.plan(pl.flatten(1))], 1) + s.ppos

    def pix(s, tp, ins, pl, ys, xs):
        """tp (b, G + 1, G + 2) the tokens padded with NONE (row 0, columns 0 and G + 1); ys, xs index the pixels ->
        (b, n, d)"""
        e = s.tok[0](tp[:, ys + 1, xs]) + s.tok[1](tp[:, ys, xs + 1]) + s.tok[2](tp[:, ys, xs]) + s.tok[3](tp[:, ys, xs + 2])
        return e + s.ins(ins[:, ys, xs].long()) + s.row[ys] + s.col[xs] + s.plan(pl[:, ys // 4, xs // 4])

    def forward(s, t, ins, pl, cnt=None):
        """t (b, G, G) tokens, ins (b, G, G), pl (b, 16, 16), cnt (b,) -> (b, G, G, 16) logits, each pixel's given the
        tokens before it"""
        yx = torch.arange(GG, device=t.device)
        z = torch.cat([s.prefix(pl, cnt), s.pix(_pad(t), ins, pl, yx // G, yx % G)], 1)
        for blk in s.blocks:
            z = torch.utils.checkpoint.checkpoint(blk, z, use_reentrant=False) if s.training and getattr(s, "grad_ckpt", False) else blk(z)
        return s.out(s.norm(z[:, P:])).view(len(t), G, G, NT)

    @torch.no_grad()
    def draw(s, m, pl, temp=1.0, seed=0):
        """m (b, G, G) tokens (only the inside and the count are read), pl (b, 16, 16) -> (b, G, G, 4) drawn links"""
        dev, b = m.device, len(m)
        ins, vb = m != N.OUTT, tokens(N.valid(m, 4))
        ok = allowed(vb)
        g = torch.Generator(dev).manual_seed(seed)
        dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
        hd = s.arch.d // s.blocks[0].h
        kv = [(torch.zeros(b, blk.h, P + GG, hd, device=dev, dtype=dt), torch.zeros(b, blk.h, P + GG, hd, device=dev, dtype=dt))
              for blk in s.blocks]
        tp = torch.full((b, G + 1, G + 2), NONE, dtype=torch.long, device=dev)
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            z = s.prefix(pl, N.ncol(m))
            for blk, c in zip(s.blocks, kv):
                z = blk(z, c, 0)
            for i in range(GG):
                y, x = divmod(i, G)
                ys, xs = torch.tensor([y], device=dev), torch.tensor([x], device=dev)
                z = s.pix(tp, ins, pl, ys, xs)
                for blk, c in zip(s.blocks, kv):
                    z = blk(z, c, P + i)
                lo = (s.out(s.norm(z[:, 0])).float() / temp).masked_fill(~ok[:, y, x], float("-inf"))
                tp[:, y + 1, x + 1] = torch.multinomial(lo.softmax(-1), 1, generator=g)[:, 0]
        return links(tp[:, 1:, 1:-1])


def _pad(t):
    return nn.functional.pad(t, (1, 1, 1, 0), value=NONE)


def loss(net, m, pl, g=None, cdrop=0.0, per=False):
    """the mean CE a token, over the pixels with at least one link (per: each window's mean, (b,))"""
    v = tokens(N.valid(m, 4))
    t = tokens(N.alinks(m, 4))
    cnt = N.ncol(m).masked_fill(torch.rand(len(m), device=m.device, generator=g) < cdrop, 0) if net.arch.cnt else None
    lo = net(t, m != N.OUTT, pl, cnt).float().masked_fill(~allowed(v), float("-inf"))
    ce = nn.functional.cross_entropy(lo.permute(0, 3, 1, 2), t, reduction="none")
    w = (v > 0).float()
    return (ce * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1) if per else (ce * w).sum() / w.sum()
