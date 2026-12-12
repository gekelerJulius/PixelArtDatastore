"""The scene prior: one masked-diffusion transformer that draws a window's palette and plan together, from the scene
caption and the window's place in the scene. Ported op for op from probes/palette/scene_prior.py (its header has the why:
B coloured a drawn plan with a palette it was never drawn with), with the env knobs made an `Arch`;
tests/test_gen_scene.py holds it bit-equal to the old code. A state dict saved by the old trainer loads as is.

Tokens: a condition slot (caption projected, plus geo; the learned null when dropped), the 64 palette slots of tok.py's
lightness-band layout (a colour code of a k-means of slot Oklab, or 'unused'), the 256 plan cells (outside cells given)."""
import dataclasses

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

NS, NCELL, HEADS = 64, 256, 8  # palette slots, 16 x 16 plan cells


@dataclasses.dataclass(frozen=True)
class Arch:
    """what the weights mean: changing any of these needs a fork, not a resume"""
    d: int       # width (old D)
    layers: int  # transformer blocks (old L)
    nk: int      # palette colour codes; nk is 'unused', nk + 1 'hidden'
    pk: int      # plan codes; pk is 'outside', pk + 1 'hidden'

    @classmethod
    def of(cls, sd):
        """-> the Arch a state dict was saved with"""
        return cls(d=sd["null"].shape[0], layers=1 + max(int(k.split(".")[2]) for k in sd if k.startswith("enc.layers.")),
                   nk=sd["pal.weight"].shape[0] - 2, pk=sd["cell.weight"].shape[0] - 2)


class SceneNet(nn.Module):
    def __init__(s, a):
        super().__init__()
        s.arch, d = a, a.d
        s.pal, s.cell = nn.Embedding(a.nk + 2, d), nn.Embedding(a.pk + 2, d)
        s.cond, s.geo, s.null = nn.Linear(1152, d), nn.Linear(4, d), nn.Parameter(torch.zeros(d))
        s.pos = nn.Parameter(torch.randn(1 + NS + NCELL, d) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, HEADS, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True),
                                      a.layers)
        s.norm, s.opal, s.ocell = nn.LayerNorm(d), nn.Linear(d, a.nk + 1), nn.Linear(d, a.pk)

    def forward(s, pal, cells, geo, c=None, keep=None):
        """pal (b, 64), cells (b, 256) ids; geo (b, 4); c (b, 1152) or None, keep (b,) bools (False: the null) ->
        palette logits (b, 64, nk + 1), cell logits (b, 256, pk)"""
        b = len(pal)
        c0 = s.null.expand(b, s.arch.d) if c is None else torch.where(keep[:, None], s.cond(c), s.null)
        x = torch.cat([(c0 + s.geo(geo))[:, None], s.pal(pal), s.cell(cells)], 1) + s.pos
        h = s.norm(s.enc(x))
        return s.opal(h[:, 1:1 + NS]), s.ocell(h[:, 1 + NS:])


def loss(net, pal, cells, geo, c, keep, g=None, rate=None):
    """-> (palette CE, cell CE): each window hides its palette slots and inside cells with probability r"""
    a, b, dev = net.arch, len(pal), pal.device
    r = torch.rand(b, 1, generator=g, device=dev) if rate is None else torch.full((b, 1), float(rate), device=dev)
    hp = torch.rand(pal.shape, generator=g, device=dev) < r
    hc = (torch.rand(cells.shape, generator=g, device=dev) < r) & (cells != a.pk)
    hp[:, 0] |= ~(hp.any(1) | hc.any(1))
    lp, lc = net(pal.masked_fill(hp, a.nk + 1), cells.masked_fill(hc, a.pk + 1), geo, c, keep)
    return Fn.cross_entropy(lp[hp].float(), pal[hp]), (Fn.cross_entropy(lc[hc].float(), cells[hc]) if hc.any() else lp.sum() * 0)


@torch.no_grad()
def draw(net, cells_real, geo, c, keep, temp=1.0, seed=0, steps=32, sched="pow:2"):
    """the palette and the inside cells from all hidden, given the outside cells, geo and condition, in one random order
    over both, committed on pad.gen.edgecol.draw.schedule -> pal (b, 64), cells (b, 256)"""
    from pad.gen.edgecol.draw import schedule
    a, dev, b = net.arch, cells_real.device, len(cells_real)
    g = torch.Generator(dev).manual_seed(seed)
    pal = torch.full((b, NS), a.nk + 1, device=dev)
    cells = torch.where(cells_real == a.pk, a.pk, a.pk + 1)
    free = torch.cat([torch.ones_like(pal, dtype=torch.bool), cells == a.pk + 1], 1)
    rank = torch.rand(free.shape, generator=g, device=dev).masked_fill(~free, 2).argsort(1).argsort(1)
    cum = torch.tensor([[0, *schedule(int(k), steps, sched)] for k in free.sum(1).tolist()], device=dev)
    for k in range(steps):
        lp, lc = net(pal, cells, geo, c, keep)
        sel = free & (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
        pp = torch.multinomial((lp.float() / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NS)
        pc = torch.multinomial((lc.float() / temp).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NCELL)
        pal, cells = torch.where(sel[:, :NS], pp, pal), torch.where(sel[:, NS:], pc, cells)
    return pal, cells


def plan_stats(cells, pk):
    """outside share, distinct codes per plan, share of equal 4-neighbour cell pairs among inside pairs"""
    g = cells.view(-1, 16, 16)
    ins = g != pk
    eq = [((g[:, :, :-1] == g[:, :, 1:]) & ins[:, :, :-1] & ins[:, :, 1:]).sum(), ((g[:, :-1] == g[:, 1:]) & ins[:, :-1] & ins[:, 1:]).sum()]
    pairs = (ins[:, :, :-1] & ins[:, :, 1:]).sum() + (ins[:, :-1] & ins[:, 1:]).sum()
    distinct = float(np.mean([len(np.unique(r[r != pk])) for r in g.flatten(1).cpu().numpy()]))
    return float(1 - ins.float().mean()), distinct, float(sum(eq) / pairs.clamp(min=1))


def kmeans(x, k, it=20, seed=0):
    """the palette's colour codes: Lloyd from k random rows"""
    g = torch.Generator().manual_seed(seed)
    C = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(it):
        a = torch.cdist(x, C).argmin(1)
        n = torch.bincount(a, minlength=k).float()
        s_ = torch.zeros_like(C).index_add_(0, a, x)
        C = torch.where(n[:, None] > 0, s_ / n.clamp(min=1)[:, None], C)
    return C
