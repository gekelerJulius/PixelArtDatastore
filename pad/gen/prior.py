"""The scene prior (probes/palette/scene_prior.py's SceneNet, same weights): one masked-diffusion transformer over a
window's 64 palette slots and 256 plan cells, conditioned on the scene caption and the window's place in the scene.
Here for what pad needs of it: loading a trained prior, composing a window's caption as it trained on, and redrawing a
chosen set of a window's tokens given the rest (edgecol train's partial redraw, owner 2026-11-23: each stage trains on
inputs the stage above drew). ponytail: the net is a copy of the probe's; the probe moves onto this one when it next
changes."""
import numpy as np

D, NL, HEADS, NK, PK = 256, 6, 8, 1024, 1024
NS, NCELL = 64, 256
UNUSED, PMASK, CMASK = NK, NK + 1, PK + 1  # palette vocab: NK codes, unused, hidden; cells: PK codes, outside (PK), hidden
KEEP = {0: 0.9, 1: 0.7, 2: 0.5, 3: 0.4, 4: 0.4}  # pad.gen.captions.KEEP by caption part; 5 (style) always kept


def scene_net():
    import torch
    from torch import nn

    class SceneNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.pal, s.cell = nn.Embedding(NK + 2, D), nn.Embedding(PK + 2, D)
            s.cond, s.geo, s.null = nn.Linear(1152, D), nn.Linear(4, D), nn.Parameter(torch.zeros(D))
            s.pos = nn.Parameter(torch.randn(1 + NS + NCELL, D) * 0.02)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, HEADS, 4 * D, 0.0, "gelu", batch_first=True,
                                                                     norm_first=True), NL, enable_nested_tensor=False)
            s.norm, s.opal, s.ocell = nn.LayerNorm(D), nn.Linear(D, NK + 1), nn.Linear(D, PK)

        def forward(s, pal, cells, geo, c, keep):
            c0 = torch.where(keep[:, None], s.cond(c), s.null)
            x = torch.cat([(c0 + s.geo(geo))[:, None], s.pal(pal), s.cell(cells)], 1) + s.pos
            h = s.norm(s.enc(x))
            return s.opal(h[:, 1:1 + NS]), s.ocell(h[:, 1 + NS:])

    return SceneNet()


def load(out, dev):
    """a trained prior's EMA from OUT/best.pt -> (net, its palette colour codes KC (NK, 3) Oklab)"""
    import torch
    net = scene_net().to(dev).eval().requires_grad_(False)
    net.load_state_dict({k[7:]: v for k, v in torch.load(f"{out}/best.pt", map_location=dev)["ema"].items()
                         if k.startswith("module.")})
    return net, torch.from_numpy(np.load(f"{out}/colour_k{NK}.npy")).float().to(dev)


class Captions:
    """scene rows' caption segments (cond_cache.py's CAPS npz); compose() as scene_prior's Data.caption"""

    def __init__(s, path="scratchpad/plan_prior/caps.npz"):
        z = np.load(path)
        s.row, s.vec, s.seg, s.part, s.off = z["rows"], z["vecs"], z["seg"], z["part"], z["off"]

    def compose(s, rows, rng):
        """-> (c (b, 1152) float32, has (b,) bools): a caption per row with parts kept at KEEP, pooled as Text.enc does
        (normalised sum of segment vectors); a row with no caption gets zeros and has False (draw it on the null)"""
        out = np.zeros((len(rows), 1152), np.float32)
        j = np.searchsorted(s.row, rows).clip(max=len(s.row) - 1)
        has = s.row[j] == rows
        for k in np.flatnonzero(has):
            a, b = s.off[j[k]], s.off[j[k] + 1]
            parts = s.part[a:b]
            content = [p for p in np.unique(parts) if p < 5]
            for _ in range(100):
                kept = {p for p in content if rng.random() < KEEP[int(p)]}
                if kept or not content:
                    break
            out[k] = s.vec[s.seg[a:b][np.isin(parts, list(kept | {5}))]].astype(np.float32).sum(0)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6), has


def palette(pv, used, KC):
    """pv (b, 64, 3) Oklab, used (b, 64) bools -> the prior's palette ids (b, 64): the nearest code, UNUSED where unused"""
    import torch
    return torch.where(used, torch.cdist(pv.float(), KC[None].expand(len(pv), -1, -1)).argmin(-1), UNUSED)


def redraw(net, pal, cells, hide, geo, c, keep, seed=0, steps=32, cold=(0.8, 0.3)):
    """the hidden tokens redrawn given the rest, one random order, committed on the pow:2 schedule as scene_prior.draw;
    cells at temperature cold[0] for the first cold[1] of the commits, then 1, the palette at 1 (cold_start's deploy
    sampler). pal (b, 64), cells (b, 256), hide (b, 320) bools over [palette, cells] -> (pal, cells)"""
    import torch
    dev, b = pal.device, len(pal)
    g = torch.Generator(dev).manual_seed(seed)
    hide = hide.clone()
    hide[:, NS:] &= cells != PK
    pal, cells = pal.masked_fill(hide[:, :NS], PMASK), cells.masked_fill(hide[:, NS:], CMASK)
    n = hide.sum(1)
    rank = torch.rand(hide.shape, generator=g, device=dev).masked_fill(~hide, 2).argsort(1).argsort(1)
    u = torch.arange(1, steps + 1, device=dev) / steps
    cum = torch.minimum(torch.maximum((n[:, None] * u ** 2).round().long(), torch.arange(1, steps + 1, device=dev)), n[:, None])
    cum = torch.cat([torch.zeros_like(n)[:, None], cum], 1)
    with torch.no_grad():
        for k in range(steps):
            lp, lc = net(pal, cells, geo, c, keep)
            t = torch.where(cum[:, k] < cold[1] * n, cold[0], 1.0)[:, None, None]
            sel = hide & (rank >= cum[:, k, None]) & (rank < cum[:, k + 1, None])
            pp = torch.multinomial(lp.float().softmax(-1).flatten(0, 1), 1, generator=g).view(b, NS)
            pc = torch.multinomial((lc.float() / t).softmax(-1).flatten(0, 1), 1, generator=g).view(b, NCELL)
            pal, cells = torch.where(sel[:, :NS], pp, pal), torch.where(sel[:, NS:], pc, cells)
    return pal, cells


def ar_net(order="plan"):
    """probes/palette/prior_ar.py's causal prior, same weights: [condition, plan cells, palette] (order "plan") or
    [condition, palette, plan cells] ("pal", arp3), outside cells flagged. ponytail: a copy of the probe's net, as
    scene_net is"""
    import torch
    from torch import nn

    class ARNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.order = order
            s.pal, s.cell = nn.Embedding(NK + 1, D), nn.Embedding(PK + 1, D)
            s.cond, s.geo, s.null = nn.Linear(1152, D), nn.Linear(4, D), nn.Parameter(torch.zeros(D))
            s.outf = nn.Embedding(2, D)
            s.pos = nn.Parameter(torch.randn(1 + NCELL + NS, D) * 0.02)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, HEADS, 4 * D, 0.0, "gelu", batch_first=True,
                                                                     norm_first=True), NL, enable_nested_tensor=False)
            s.norm, s.ocell, s.opal = nn.LayerNorm(D), nn.Linear(D, PK), nn.Linear(D, NK + 1)

        def hidden(s, cells, pal, geo, c, keep, outside):
            """-> (cell states (b, 256, D), palette states (b, 64, D)): the state at slot j predicts token j"""
            b, L = len(cells), 1 + NCELL + NS
            c0 = torch.where(keep[:, None], s.cond(c), s.null)
            pf = s.order == "pal"
            seq = [s.pal(pal), s.cell(cells)] if pf else [s.cell(cells), s.pal(pal)]
            x = torch.cat([(c0 + s.geo(geo))[:, None], *seq], 1)[:, :L - 1] + s.pos[:L - 1]
            fl, z = s.outf(outside.long()), torch.zeros(b, NS, x.shape[-1], device=x.device, dtype=x.dtype)
            x = x + torch.cat([z, fl] if pf else [fl, z], 1)
            m = nn.Transformer.generate_square_subsequent_mask(L - 1, device=x.device)
            h = s.norm(s.enc(x, mask=m, is_causal=True))
            return (h[:, NS:], h[:, :NS]) if pf else (h[:, :NCELL], h[:, NCELL:])

        def forward(s, cells, pal, geo, c, keep, outside):
            hc, hp = s.hidden(cells, pal, geo, c, keep, outside)
            return s.ocell(hc), s.opal(hp)

    return ARNet()


def ar_load(out, dev):
    """a trained AR prior's EMA from OUT/best.pt -> (net, KC (NK, 3) Oklab)"""
    import torch
    ck = torch.load(f"{out}/best.pt", map_location=dev, weights_only=False)
    net = ar_net(ck.get("recipe", {}).get("ORDER", "plan")).to(dev).eval().requires_grad_(False)
    net.load_state_dict({k[7:]: v for k, v in ck["ema"].items() if k.startswith("module.")})
    return net, torch.from_numpy(np.load(f"{out}/colour_k{NK}.npy")).float().to(dev)


def ar_feats(net, pal, cells, geo, c, keep):
    """what the AR prior knew of each plan cell when it drew it (todo/209 arm 1): its state at the slot predicting the
    cell, given the condition, the palette (order "pal") and the cells before it in raster order. Run on a drawn plan
    it is the draw's own state (causal); on a real plan it is the teacher-forced one. -> (b, 16, 16, D) float"""
    import torch
    with torch.no_grad():
        h = net.hidden(cells, pal, geo, c, keep, cells == PK)[0]
    return h.float().view(len(cells), 16, 16, D)
