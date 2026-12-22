"""The one model on data v3 (part 37, todo/219): text (a SigLIP2 vector), size and taste in; a whole pixel-art image
of at most 128 x 128 out, with an exact palette of up to 64 colours and a clear (transparent) token. One masked
discrete diffusion over two groups: the palette (64 slots x R, G, B tokens of 256 values, or NONE) and the pixels
(a pointer to a slot, or CLEAR). Each training image draws one time t; pixels hide a t share, the palette t^3, so
the palette is mostly known before the pixels and the sampler draws in the order it trained on (rule 76).

    python -m pad.gen.one3 RECIPE --out DIR [--hours 6] [--set train.batch=24 ...]

The net: convs at 128 x 128 and 64 x 64, one transformer over the 32 x 32 block tokens, the 64 slot tokens and the
condition tokens (text, taste, place), back up with skips. A pixel's logits are its feature scored against the slot
outputs plus a learned CLEAR key; the slots' R, G, B come from heads on their tokens. The plan group of part 37 is
left out of this first version: the baseline is the simplest model, the plan an arm on top of it."""
import argparse
import dataclasses
import functools
import math
import os
import time
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pad.gen.one import Block
from pad.util import amp_dtype

C, K = 128, 64                 # canvas; palette slots
CLEAR, PAD, MASK = K, K + 1, K + 2   # pixel tokens past the slots
NONE, CMASK = 256, 257         # a channel token's 'no colour here' and 'hidden'
P = 16                         # plan blocks a side (8 px)
SIG = 1152
WMAX = 96                      # word tokens a caption (pad.gen.words.WMAX)


@dataclasses.dataclass(frozen=True)
class Arch:
    d: int = 512
    depth: int = 12
    heads: int = 8
    w0: int = 64      # 128 x 128 conv width
    w1: int = 128     # 64 x 64 conv width
    pk: int = 0       # the plan group's codes (probes/palette/v3_plan.py); 0 = no plan
    pyr: tuple = ()   # the plan pyramid (with pk): codes at 1, 2, 4, ... cells a side, coarsest first (pyramid())
    pyr_w: tuple = () # phases (with pyr): phase A draws the plan levels and the palette, no pixel; phase B the pixels
                      # with both whole. Each level's window [start, end] on phase A's clock, coarsest first, the 8 px
                      # plan last: a level is drawn whole before the next starts. The sampler reads them here
    pal_w: tuple = () # the palette's window on phase A's clock
    soft: bool = False  # self-conditioning: the previous pass's probabilities on the hidden tokens as an input (soft())
    detail: tuple = ()  # capacity where detail is decoded: residual convs at 128 x 128 at these dilations (one3_pyr12)
    detail_w: int = 0   # their width
    words: int = 0      # every word into the trunk (todo 222 B): the encoder's width (pad.gen.words; Qwen3-0.6B 1024),
                        # its per-token states as tokens beside the image's, the condition's 2-D vector then 3-D;
                        # 0: the pooled SigLIP2 vector in one token
    wbias: float = 0.0  # with words: the word keys' per-head logit bias at the fork (one3_words: -8, e^-8 of a
                        # token's weight), so the forked net reads as its parent's no-caption path and learns to open them
    tree: bool = False  # with pk: each plan level's head is a hierarchical softmax over a PCA tree of its centres
                        # (TreeHead, owner 2026-12-19): a code is its path of binary digits, each read given the ones
                        # before it, so near codes share their first digits' statistics; the likelihood stays exact


def pca_tree(cen):
    """(K, D) centres, K a power of 2 -> (K,) each code's leaf in a balanced binary tree, left to right: the codes are
    split at the median of their first principal component, then each half the same way (a PCA tree, Sproull 1991;
    Verma, Kpotufe & Dasgupta 2009), so a leaf's first digit is the side of the widest direction in centre space and
    each later digit the widest within what is left. Two codes sharing a long prefix are near in centre space"""
    c = np.asarray(cen, np.float64)
    assert len(c) & (len(c) - 1) == 0, "a balanced binary tree needs a power of 2 codes"
    order = []

    def split(ix):
        if len(ix) == 1:
            return order.append(int(ix[0]))
        v = c[ix] - c[ix].mean(0)
        pc = np.linalg.svd(v, full_matrices=False)[2][0]
        o = ix[np.argsort(v @ pc, kind="stable")]
        split(o[:len(o) // 2]), split(o[len(o) // 2:])

    split(np.arange(len(c)))
    leaf = np.empty(len(c), np.int64)
    leaf[order] = np.arange(len(c))
    return torch.from_numpy(leaf)


class TreeHead(nn.Module):
    """A plan level's head over K = 2^L codes and CLEAR (arch.tree) -> (..., K + 1) log-probabilities, in the flat
    head's place: the loss, soft() and the sampler read them as logits, and softmax gives them back unchanged. CLEAR is
    one gate, then a code is L binary digits down a tree (pca_tree()), each digit a logistic on the cell's state by
    its node: log p(code) = log(1 - p(CLEAR)) + sum of its path's log-sigmoids. Every node classifier learns from all
    the codes under it, so a near miss still trains the shared prefix; and the CE is the code's exact likelihood, so
    held CE reads as the flat head's (soft targets changed the optimum instead: the data smeared by their kernel)"""

    def __init__(s, d, k):
        super().__init__()
        s.depth = k.bit_length() - 1
        assert 1 << s.depth == k, "TreeHead needs a power of 2 codes"
        s.node = nn.Linear(d, k - 1)   # heap order: depth j's nodes are 2^j - 1 ... 2^(j + 1) - 2, by their prefix
        s.clear = nn.Linear(d, 1)
        s.register_buffer("leaf", torch.arange(k))  # code -> leaf (pca_tree(), Net.set_tree); saved with the net

    def forward(s, h):
        v, c = s.node(h).float(), s.clear(h).float()
        lp = v.new_zeros(*v.shape[:-1], 1)  # the log-probability of each prefix at depth j, prefixes in order
        for j in range(s.depth):
            u = v[..., (1 << j) - 1:(2 << j) - 1]
            lp = torch.stack([lp + F.logsigmoid(u), lp + F.logsigmoid(-u)], -1).flatten(-2)
        return torch.cat([lp[..., s.leaf] + F.logsigmoid(-c), F.logsigmoid(c)], -1)


def _res(w, dil):
    return nn.ModuleList([nn.Conv2d(w, w, 3, padding=d, dilation=d) for d in dil])


def _run(convs, h):
    for c in convs:
        h = h + F.gelu(c(F.gelu(h)))
    return h


def _block(blk, z, mask, mod):
    """pad.gen.one.Block with an additive attention bias (MASK) and adaLN's shift and scale on its two norms (MOD),
    on the block's own weights, so a checkpoint without words loads as it is"""
    sh1, sc1, sh2, sc2 = mod.chunk(4, -1)
    q, k, v = blk.qkv(blk.n1(z) * (1 + sc1) + sh1).view(*z.shape[:2], 3, blk.h, -1).permute(2, 0, 3, 1, 4)
    # the bias in the query's dtype: under fp16 autocast the trunk's stream is fp32 and q fp16, and SDPA takes a float
    # mask only in the query's own
    z = z + blk.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype)).transpose(1, 2).flatten(2))
    return z + blk.mlp(blk.n2(z) * (1 + sc2) + sh2)


class Net(nn.Module):
    def __init__(s, a: Arch):
        super().__init__()
        s.arch, d = a, a.d
        s.tok = nn.Embedding(MASK + 1, a.w0)          # slot rank / CLEAR / PAD / MASK
        s.col = nn.Conv2d(4, a.w0, 1)                  # the known slot's RGB, and whether it is known
        s.r0a, s.r0b = _res(a.w0, (1, 2, 1)), _res(a.w0, (1, 2, 4, 1))
        s.d0, s.u0 = nn.Conv2d(a.w0, a.w1, 2, 2), nn.ConvTranspose2d(a.w1, a.w0, 2, 2)
        s.r1a, s.r1b = _res(a.w1, (1, 2, 1)), _res(a.w1, (1, 2, 1))
        s.d1, s.u1 = nn.Conv2d(a.w1, d, 2, 2), nn.ConvTranspose2d(d, a.w1, 2, 2)
        s.pos = nn.Parameter(torch.randn(1, (C // 4) ** 2, d) * 0.02)
        s.ch = nn.ModuleList([nn.Embedding(CMASK + 1, d) for _ in range(3)])
        s.slot = nn.Parameter(torch.randn(1, K, d) * 0.02)   # slot rank: slot 0 is the commonest colour
        s.sig, s.nosig = nn.Linear(SIG, d), nn.Parameter(torch.zeros(d))
        s.taste, s.notaste = nn.Linear(1, d), nn.Parameter(torch.zeros(d))
        s.geo = nn.Linear(4, d)
        s.kind = nn.Parameter(torch.randn(3, d) * 0.02)
        s.blocks = nn.ModuleList([Block(d, a.heads) for _ in range(a.depth)])
        s.norm = nn.LayerNorm(d)
        s.q, s.k, s.clear = nn.Conv2d(a.w0, 128, 1), nn.Linear(d, 128), nn.Parameter(torch.randn(128) * 0.02)
        s.rgb = nn.Linear(d, 3 * (NONE + 1))
        head = (lambda k: TreeHead(d, k)) if a.tree else (lambda k: nn.Linear(d, k + 1))  # a code or CLEAR
        if a.pk:  # made last, so the net without a plan initialises as before
            s.plan = nn.Embedding(a.pk + 3, d)       # code, CLEAR (pk), OUT (pk + 1), hidden (pk + 2)
            s.phead = head(a.pk)
        assert not a.pyr or len(a.pyr_w) == len(a.pyr) + 1 and a.pal_w, "a pyramid draws in phases (pyr_w, pal_w)"
        if a.pyr:  # the pyramid's coarser levels, the same three extra tokens each
            s.pyr = nn.ModuleList(nn.Embedding(k + 3, d) for k in a.pyr)
            s.pyrhead = nn.ModuleList(head(k) for k in a.pyr)
        if a.soft:  # made last and zero, so a net forked from one without them starts as it was
            s.spx = nn.Conv2d(K + 1, a.w0, 1)
            s.spc = nn.ModuleList(nn.Linear(NONE + 1, d) for _ in range(3))
            s.spq = nn.ModuleList(nn.Linear(k + 1, d) for k in [*a.pyr, a.pk]) if a.pk else nn.ModuleList()
            for mod in [s.spx, *s.spc, *s.spq]:
                nn.init.zeros_(mod.weight), nn.init.zeros_(mod.bias)
        if a.detail:  # made last, dout zero: a fork reads exactly as its parent (probes/palette/one3_grow.py)
            dw = a.detail_w
            s.din, s.rdx, s.dout = nn.Conv2d(a.w0, dw, 1), _res(dw, a.detail), nn.Conv2d(dw, a.w0, 1)
            nn.init.zeros_(s.dout.weight), nn.init.zeros_(s.dout.bias)
        if a.words:  # made last; the bias near closed and adaLN at zero, so a fork reads as its parent's no-caption path
            s.wproj = nn.Sequential(nn.LayerNorm(a.words), nn.Linear(a.words, d))
            s.wkind = nn.Parameter(torch.randn(d) * 0.02)
            s.wpos = nn.Parameter(torch.randn(1, WMAX, d) * 0.02)  # the encoder's states carry order; this its slot
            s.wbias = nn.Parameter(torch.full((a.depth, a.heads), a.wbias))
            # adaLN-single (PixArt-alpha, arXiv 2310.00426): one shift and scale of each block's two norms from the
            # caption's mean word, the taste and the place, plus a per-block table; both start at zero (DiT's adaLN-Zero)
            s.ada, s.ada_blk = nn.Linear(d, 4 * d), nn.Parameter(torch.zeros(a.depth, 4 * d))
            nn.init.zeros_(s.ada.weight), nn.init.zeros_(s.ada.bias)

    def levels(s):
        """-> [(embedding, head, codes)] the plan's levels, coarsest first, the 8 px plan last"""
        a = s.arch
        return [*zip(s.pyr, s.pyrhead, a.pyr), (s.plan, s.phead, a.pk)] if a.pyr else [(s.plan, s.phead, a.pk)]

    def set_tree(s, cens):
        """arch.tree: each level's tree from its (K, D) centres, coarsest first (pca_tree()); a checkpoint's own trees,
        loaded after, take its place, so a run keeps the trees it started with"""
        for (_, h, _), c in zip(s.levels(), cens):
            h.leaf.copy_(pca_tree(c.cpu()))

    def word_tokens(s, sig, ct, cg, n0):
        """-> (word tokens (b, n', d), each block's additive attention bias (depth, b, heads, 1, n0 + n'), each block's
        adaLN shift and scale (depth, b, 1, 4d)) for SIG's per-token states after N0 trunk tokens. A word's key gets
        its block's per-head bias, a padding position -1e4; n' is padded so the sequence is a multiple of 8 (the
        memory-efficient kernel wants an aligned mask)"""
        b, n = sig.shape[:2]
        on = sig.abs().sum(-1) > 0                                       # (b, n)
        w = s.wproj(sig.to(s.wkind.dtype)) + s.wpos[:, :n] + s.wkind
        pad = -(n0 + n) % 8
        w, on = F.pad(w, (0, 0, 0, pad)), F.pad(on, (0, pad))
        keys = torch.where(on[None, :, None, None, :], s.wbias[:, None, :, None, None], -1e4)  # (depth, b, h, 1, n')
        mask = torch.cat([keys.new_zeros(*keys.shape[:-1], n0), keys], -1)
        mean = (w * on[..., None]).sum(1) / on.sum(1, keepdim=True).clamp(min=1)  # no word: zero
        mod = (s.ada(F.silu(mean + ct + cg))[None] + s.ada_blk[:, None])[:, :, None]
        return w, mask, mod

    grad_ckpt = False  # True: every block recomputes in the backward; an int n: the first n (the rest keep activations)

    def forward(s, x, pal, sig, taste, geo, plan=None, soft=None):
        """x (b, C, C) pixel tokens (slot, CLEAR, PAD or MASK), pal (b, K, 3) channel tokens (0-255, NONE or CMASK),
        sig (b, SIG) zeros for none, taste (b,) NaN for none, geo (b, 4) -> (pixel logits (b, C, C, K + 1) over the
        slots and CLEAR, channel logits (b, K, 3, NONE + 1), plan logits (b, P, P, pk + 1) or None); plan (b, P, P)
        tokens, one an 8 px block, each on the 2 x 2 block tokens it covers. With arch.pyr, plan and its logits are
        lists, one a level, coarsest first: a cell's code on every block token under it. SOFT (arch.soft): soft()'s
        maps of a previous pass, added where each group's tokens enter; None reads as all zero (a first pass)"""
        b = len(x)
        known = pal != CMASK
        rgb = torch.where(known & (pal < NONE), pal, 0).float() / 127.5 - 1
        full = known.all(-1) & (pal[..., 0] < NONE)                    # a slot whose colour is all drawn
        ix = torch.arange(b, device=x.device)[:, None, None]
        xs = x.clamp(max=K - 1)
        on = (x < K) & full[ix, xs]
        cf = torch.cat([rgb[ix, xs] * on[..., None], on[..., None].float()], -1).permute(0, 3, 1, 2)
        h0 = s.tok(x).permute(0, 3, 1, 2) + s.col(cf.to(s.col.weight.dtype))
        if soft is not None:
            h0 = h0 + s.spx(soft[0].permute(0, 3, 1, 2).to(s.spx.weight.dtype))
        h0 = _run(s.r0a, h0)
        h1 = _run(s.r1a, s.d0(h0))
        z = s.d1(h1).flatten(2).transpose(1, 2) + s.pos + s.kind[0]
        lv = _lv(plan)
        if plan is not None:
            for (e, _, _), q in zip(s.levels(), lv):
                r = (C // 4) // q.shape[1]
                z = z + e(q).repeat_interleave(r, 1).repeat_interleave(r, 2).flatten(1, 2)
            for f, sq in zip(s.spq if soft is not None else [], soft[2] if soft is not None else []):
                r = (C // 4) // sq.shape[1]
                z = z + f(sq.to(z.dtype)).repeat_interleave(r, 1).repeat_interleave(r, 2).flatten(1, 2)
        sl = sum(e(pal[..., c]) for c, e in enumerate(s.ch)) + s.slot + s.kind[1]
        if soft is not None:
            sl = sl + sum(f(soft[1][..., c, :].to(sl.dtype)) for c, f in enumerate(s.spc))
        words = sig.dim() == 3  # (b, n, width) per-token states (arch.words), zero rows no word; else (b, SIG)
        if words:  # the vector token reads as none, as the parent's no-caption path: the words carry the caption now
            cs = s.nosig.expand(b, -1)
        else:
            has = sig.abs().sum(1, keepdim=True) > 0
            cs = torch.where(has, s.sig(sig.to(z.dtype)), s.nosig)
        ok = ~taste.isnan()[:, None]
        ct = torch.where(ok, s.taste(taste.nan_to_num()[:, None].to(z.dtype)), s.notaste)
        cg = s.geo(geo.to(z.dtype))
        cond = torch.stack([cs, ct, cg], 1) + s.kind[2]
        z = torch.cat([z, sl, cond], 1)
        mask = mod = None
        if words:
            w, mask, mod = s.word_tokens(sig, ct, cg, z.shape[1])
            z = torch.cat([z, w.to(z.dtype)], 1)
        nck = len(s.blocks) if s.grad_ckpt is True else int(s.grad_ckpt)
        for j, blk in enumerate(s.blocks):
            f = blk if not words else functools.partial(_block, blk, mask=mask[j], mod=mod[j])
            z = torch.utils.checkpoint.checkpoint(f, z, use_reentrant=False) if s.training and j < nck else f(z)
        z = s.norm(z)
        n = (C // 4) ** 2
        zp, zs = z[:, :n], z[:, n:n + K]
        h1 = _run(s.r1b, h1 + s.u1(zp.transpose(1, 2).reshape(b, -1, C // 4, C // 4)))
        h0 = _run(s.r0b, h0 + s.u0(h1))
        if s.arch.detail:
            br = lambda h: s.dout(F.gelu(_run(s.rdx, s.din(h))))  # ~3 GB of activations at batch 32: recomputed
            h0 = h0 + (torch.utils.checkpoint.checkpoint(br, h0, use_reentrant=False) if s.training and s.grad_ckpt
                       else br(h0))
        keys = torch.cat([s.k(zs), s.clear.expand(b, 1, -1).to(zs.dtype)], 1)
        lg = torch.einsum("bchw,bsc->bhws", s.q(h0), keys).float() / math.sqrt(128)
        pl = None
        if plan is not None:
            pl = []
            for (_, h, _), q in zip(s.levels(), lv):
                c, r = q.shape[1], (C // 4) // q.shape[1]
                pl.append(h(zp.view(b, c, r, c, r, -1).mean((2, 4))).float())
            pl = pl if isinstance(plan, list) else pl[0]
        return lg, s.rgb(zs).float().view(b, K, 3, NONE + 1), pl


def soft(lg, cl, pl, x, palx, planx, ok, mix=0.0, temp=1.0):
    """-> self-conditioning maps (pixel probabilities (b, C, C, K + 1), channel probabilities (b, K, 3, NONE + 1), the
    plan levels' [(b, s, s, k + 1)]) on the hidden tokens, zero on the known ones: what the model believes about what
    is still open, its doubt carried rather than one guess (rule 55). OK, (b, K + 1): the slots a pixel may take.
    MIX moves each map that share of the way to uniform over its options (Draw.cmix: a stale map read less sure);
    TEMP above 1 softens the logits instead, which keeps a map's support (Draw.ctemp)"""
    lg, cl, pl = lg / temp, cl / temp, [p / temp for p in _lv(pl)] if pl is not None else None
    u = ok.float() / ok.sum(-1, keepdim=True)
    px = ((1 - mix) * lg.masked_fill(~ok[:, None, None], -1e4).softmax(-1) + mix * u[:, None, None]) \
        * (x == MASK)[..., None]
    pc = ((1 - mix) * cl.softmax(-1) + mix / cl.shape[-1]) * (palx == CMASK)[..., None]
    pq = [((1 - mix) * p.softmax(-1) + mix / p.shape[-1]) * (q == p.shape[-1] + 1)[..., None]
          for p, q in zip(_lv(pl), _lv(planx))] if pl is not None else []
    return px, pc, pq


def _hidden(t, w):
    """a plan level's hidden share at time t (a float or (b,) tensor): committed linearly over its window w on 1 - t"""
    v = (1 - t - w[0]) / (w[1] - w[0])
    return 1 - (v.clamp(0, 1) if torch.is_tensor(v) else min(1.0, max(0.0, v)))


def _lv(v):
    """a plan (one tensor) or a pyramid (a list of levels) -> a list of levels"""
    return v if isinstance(v, list) else [v]


def allowed(pal):
    """(b, K + 1) bools: a pixel may point at any slot not known to be NONE, or CLEAR"""
    return torch.cat([pal[..., 0] != NONE, torch.ones_like(pal[:, :1, 0], dtype=torch.bool)], 1)


def hide(m, pal, rng, rp, pe=3.0, plan=None, pp=2.0, pk=0, pyr=(), pyr_w=(), pal_w=(), phase_a=0.0, pal_joint=0.0,
         front=0.0, sparse=0.0, sparse_t=0.0, texp=0.0, tmix=0.0):
    """-> (x, palx, planx, use): the inputs with each image's t share of its pixels, t^pp of its plan codes (OUT never)
    and t^pe of its channel tokens hidden. With PYR_W (plan a list, coarsest first) the draw's two phases: a PHASE_A
    share of rows hides every pixel, and each plan level and the palette by its window on a uniform clock c
    (_hidden(c, w)); the rest hide the pixels at t with the plan and palette whole. A PAL_JOINT share of rows takes
    the joint path instead: the palette hidden through phase A and at t^pe with the pixels in phase B. USE, (b,) masks
    for pixels, palette and plan: the rows whose hidden tokens the loss reads, the states the draw predicts from (no
    pixels in phase A, which would be 40% of the pixel loss; no palette on phase A's joint path; the plan in phase A
    only, not from a phase B row's pixels under the plan drop). A FRONT share of rows is the draw's first state: phase A
    with everything hidden, so the 1 x 1 code (hidden in ~5% of rows by the windows alone) learns from more rows.
    A SPARSE share of rows is phase B at t uniform on [SPARSE_T, 1], the plan and palette whole: the draw's first
    pixels on a near-empty canvas, which decide it (one3_diag, part 41) and which CE otherwise weighs little.
    TEXP > 0 draws t from the density exp(TEXP t) on [0, 1] instead of U^(1/rp): P(t < 1 - d) = e^(-TEXP d), the rows
    ever emptier; a TMIX share of those rows takes t uniform on [0, 1] instead (the mid-draw and near-complete
    states), from the same draw"""
    b, dev = len(m), m.device
    u = rng.random(b)  # one draw either way, so the random stream is as before
    if texp:
        v = (u - tmix) / (1 - tmix)  # u < tmix: the uniform rows, u / tmix; the rest rescaled to [0, 1]
        tn = np.where(v < 0, u / (tmix or 1), np.log1p(np.maximum(v, 0) * np.expm1(texp)) / texp)
    else:
        tn = u ** (1 / rp)
    t = torch.from_numpy(tn).float().to(dev)
    sp = torch.zeros(b, dtype=torch.bool, device=dev)
    if sparse:
        sp = torch.from_numpy(rng.random(b) < sparse).to(dev)
        t = torch.where(sp, sparse_t + (1 - sparse_t) * torch.from_numpy(rng.random(b)).float().to(dev), t)
    tx, hpal, hq = t, t ** pe, [t ** pp]
    one = torch.ones(b, dtype=torch.bool, device=dev)
    use = (one, one, one)
    if pyr_w:
        a = torch.from_numpy(rng.random(b) < phase_a).to(dev)
        c = torch.from_numpy(rng.random(b)).float().to(dev)
        j = torch.from_numpy(rng.random(b) < pal_joint).to(dev)
        if front:
            f = torch.from_numpy(rng.random(b) < front).to(dev)
            a, c = a | f, torch.where(f, 1.0, c)
        a = a & ~sp
        tx = torch.where(a, 1.0, t)
        hpal = torch.where(a, torch.where(j, 1.0, _hidden(c, pal_w)), torch.where(j, hpal, 0.0))
        hq = [torch.where(a, _hidden(c, w), 0.0) for w in pyr_w]
        use = (~a, ~(a & j), a)
    x = torch.where((torch.rand(m.shape, device=dev) < tx[:, None, None]) & (m != PAD), MASK, m)
    palx = torch.where(torch.rand(pal.shape, device=dev) < hpal[:, None, None], CMASK, pal)
    if plan is None:
        return x, palx, None, use
    out = []
    for q, k, h in zip(_lv(plan), [*pyr, pk], hq):
        hp = (torch.rand(q.shape, device=dev) < h[:, None, None]) & (q != k + 1)
        out.append(torch.where(hp, k + 2, q))
    return x, palx, out if pyr else out[0], use


def first_state(planx, ks):
    """(b,) the rows at the draw's first state: every plan code hidden (MASK k + 2, or OUT k + 1, which is never
    hidden), on every level (KS each level's code count)"""
    return torch.stack([((q == k + 2) | (q == k + 1)).flatten(1).all(1) for q, k in zip(_lv(planx), ks)]).all(0)


def pyramid(plan, cen, lvls, pk):
    """(b, P, P) plan codes -> [(b, s, s)] coarser codes, s = 1, 2, 4, ... one per level centres in LVLS ((K_l, D)
    unit rows, coarsest first): a cell's code is the level centre nearest the mean of its blocks' plan centres (CEN,
    (pk, D)), so no DINO pass is needed; CLEAR (K_l) where none of its blocks has a code, OUT (K_l + 1) where all are
    OUT. A small sprite in a large cell still gets its code: a coarse cell says what is in it, not what fills it"""
    b, has = len(plan), plan < pk
    f = cen[plan.clamp(max=pk - 1)] * has[..., None]
    out = []
    for i, KC in enumerate(lvls):
        s, r = 2 ** i, P >> i
        v = f.view(b, s, r, s, r, -1).sum((2, 4))
        c = (F.normalize(v, dim=-1) @ KC.T).argmax(-1)
        c = torch.where(has.view(b, s, r, s, r).any(4).any(2), c, len(KC))
        out.append(torch.where((plan == pk + 1).view(b, s, r, s, r).all(4).all(2), len(KC) + 1, c))
    return out


def _ce(out, m, pal, x, palx, plan, planx, use, levels):
    """-> (gs, lvs, pa): loss()'s per-row reads of one forward OUT. GS: (row CE, row has a hidden token read) for
    the pixels, the palette by token and, with a plan, the plan group (its levels' mean); LVS the same for each level;
    PA the palette's row CE by pixel (pal_area's)"""
    lg, cl, pl = out
    up, uc, uq = (u[:, None, None] for u in use) if use is not None else (True, True, True)
    lg = lg.masked_fill(~allowed(pal)[:, None, None], -1e4)
    hp = (x == MASK) & up
    ce = F.cross_entropy(lg.permute(0, 3, 1, 2), m.clamp(max=K), reduction="none")  # CLEAR is K; PAD never hidden
    mean = lambda v, h: ((v * h).sum((1, 2)) / h.sum((1, 2)).clamp(min=1), h.flatten(1).any(1))  # (row's CE, any)
    hc = (palx == CMASK) & uc
    cc = F.cross_entropy(cl.permute(0, 3, 1, 2), pal, reduction="none")
    gs = [mean(ce, hp), mean(cc, hc)]
    n = torch.zeros(len(m), K + 2, device=m.device).scatter_add_(1, m.flatten(1).clamp(max=K + 1),
                                                                 torch.ones(len(m), m[0].numel(), device=m.device))
    w = n[:, :K, None] * hc  # a hidden channel token, by the pixels its slot colours
    pa = (cc * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1e-6)  # 0 where no used slot is hidden, as mean() reads
    lvs = []
    for lq, q, qx, (_, _, k) in zip(_lv(pl), _lv(plan), _lv(planx), levels):
        hq, lp = (qx == k + 2) & uq, lq.permute(0, 3, 1, 2).float()
        lvs.append(mean(F.cross_entropy(lp, q.clamp(max=k), reduction="none"), hq))
    if lvs:
        gs.append((sum(v for v, _ in lvs) / len(lvs), torch.stack([h for _, h in lvs]).any(0)))
    return gs, lvs, pa


def loss(net, m, pal, x, palx, sig, taste, geo, per=False, plan=None, planx=None, use=None, lvw=(), neg=None,
         sc=None, pal_area=0.0):
    """each group's mean CE over its hidden tokens, the groups weighted alike; a pyramid's levels are one group (their
    mean), each level's CE after the three for the log. The parts (and PER's rows) read only rows with a group's
    token hidden (NaN else): a row with none adds no gradient, and averaging its 0 in would read a rarely hidden
    level as learned. USE (hide's): the rows each group's loss reads. SC: soft() maps for the net.
    NEG, (rows, their negative captions, terms), each term (group, weight, margin, keep): those rows again under
    another row's caption, and for the group ("plan" or "pal") weight * relu(margin - (CE under it - CE under their
    own)) added on the rows KEEP marks (None: all): the caption must explain its own image better than another's
    (todo/219), on the states where the caption is all the model has. The palette's CE there is the training term's
    (PAL_AREA's mix), so the term pushes the colours a caption names. Each term's mean gap goes last in the parts.
    PAL_AREA (the training loss only): that share of the palette's term weights each hidden channel token by the
    pixels on its slot, the rest by token as before. By token, slot 0 (the commonest colour, often half the image) is
    3 of 192 tokens, ~0.5% of a phase A row's loss, so the dominant colour a caption names trains slowly
    (words_pal.py, todo 222); by pixel the term is the colour error the image shows. The token share keeps the
    unused slots' NONE (the colour count) and the small slots trained."""
    fw = lambda x, palx, sig, taste, geo, planx, sc: net(x, palx, sig, taste, geo, planx, *(() if sc is None else (sc,)))
    out = fw(x, palx, sig, taste, geo, planx, sc)
    levels = net.levels() if out[2] is not None else []
    gs, lvs, pa = _ce(out, m, pal, x, palx, plan, planx, use, levels)
    rows = [torch.where(h, v, float("nan")) for v, h in gs + (lvs if len(lvs) > 1 else [])]
    if per:
        return rows
    tot = gs[0][0].mean() + gs[1][0].mean()
    if pal_area:  # only the training loss, as LVW: the parts and held() read the palette by token
        tot = tot + pal_area * (pa.mean() - gs[1][0].mean())
    if lvs:  # the plan group: its levels' mean, each by LVW (the training loss only)
        ws = tuple(lvw) + (1.0,) * (len(lvs) - len(lvw))
        tot = tot + sum(w * v.mean() for w, v in zip(ws, [v for v, _ in lvs])) / len(lvs)
    if neg is not None:
        ix, sn, terms = neg
        cut = lambda v: [u[ix] for u in v] if isinstance(v, list) else v[ix]
        go, _, pao = _ce(fw(x[ix], palx[ix], sn, taste[ix], geo[ix], cut(planx),
                               None if sc is None else (sc[0][ix], sc[1][ix], [u[ix] for u in sc[2]])),
                            m[ix], pal[ix], x[ix], palx[ix], cut(plan), cut(planx),
                            [u[ix] for u in use] if use is not None else None, levels)
        grp = lambda g, p, name: g[2] if name == "plan" else (g[1][0] + pal_area * (p - g[1][0]), g[1][1])
        for name, w, mg, keep in terms:
            (vo, ho), (vs, hs) = grp(go, pao, name), grp(gs, pa, name)
            on = ho & hs[ix] & (True if keep is None else keep)
            gap = torch.where(on, vo - vs[ix], float("nan"))
            if on.any():
                tot = tot + w * F.relu(mg - gap[on]).sum() / len(m)  # a row's share of the batch, as the CE terms
            rows = rows + [gap]
    return tot, tuple(r.detach().nanmean() for r in rows)


# ---- data v3 (probes/palette/one_data.py)

KEEP = (0.9, 0.7, 0.5, 0.4, 0.4)  # pad.gen.captions.KEEP over v3_side.PARTS: title, view, desc, tags, author


class Data:
    """v3's rows; with v3_side's files beside them also each image's caption segments (s.tx), rows at reject_p >= rej
    left out, and held by copy/variant group rather than by id"""

    def __init__(s, root, dev, rej=0.5, plan=False, pyr=(), pk=1024, text="text", pw=(), words=""):
        s.ix = np.load(f"{root}/index.npy")
        s.blob = np.memmap(f"{root}/maps.bin", np.uint8, "r")
        s.pals = np.load(f"{root}/pals.npy", mmap_mode="r")
        s.npal = np.load(f"{root}/npal.npy")
        s.sig = np.load(f"{root}/sig.npy", mmap_mode="r")
        s.taste = np.load(f"{root}/taste.npy")
        s.place = np.load(f"{root}/place.npy")
        held, keep, s.tx = np.load(f"{root}/held.npy"), True, None
        if os.path.exists(f"{root}/side.npz"):
            z = np.load(f"{root}/side.npz")
            s.row_img, held, keep = z["row_img"], z["held2"], ~(z["rej"][z["row_img"]] >= rej)
            if "taste" in z:  # by source (v3_side), where one_data's taste mixed in deal orders
                s.taste = z["taste"][s.row_img]
            if not words:  # the words path composes text (Data.caption_text), not the segments' vectors: 650 MB spared
                s.tx = dict(np.load(f"{root}/{text}.npz"))  # text2: v3_text2.py's, with a weight a segment (w)
                s.tx["vecs"] = np.load(f"{root}/{text}_vecs.npy", mmap_mode="r")
        s.pw = np.asarray(pw or (1.0,) * len(KEEP), np.float32)  # a kept part's weight in the sum (Train.pw)
        s.pool, s.held, s.dev = np.flatnonzero(~held & keep), np.flatnonzero(held & keep), dev
        s.caps = s.enc = s.nW = s.hi = s.cap_hi = None
        s.cap_share, s.cap_k = 0.0, (np.zeros(0, np.int64),) * 2
        if words:  # every row its own caption, as words (pad.gen.words), each visit's text composed of its parts
            from pad.gen.words import Captions
            s.caps, s.kind = Captions(f"{root}/{words}"), np.load(f"{root}/kind.npy").astype(bool)
            s.win_share = float(s.kind[s.pool].mean())  # the parent's mix of windows and whole images, kept
        s.plan = np.load(f"{root}/plan.npy", mmap_mode="r") if plan else None
        s.pk, s.lv, s.root, s.csig = pk, None, root, None
        if pyr:  # the levels come from the plan's codes per batch (pyramid(), probes/palette/v3_pyramid.py's centres)
            ld = lambda f: F.normalize(torch.from_numpy(np.load(f"{root}/{f}.npy")).float(), dim=-1).to(dev)
            s.cen, s.lv = ld(f"plan_k{pk}"), [ld(f"pyr_k{k}_s{2 ** i}") for i, k in enumerate(pyr)]

    def crops(s):
        """windows described by their own pixels (owner 2026-12-12): a window row's image vector is SigLIP2 of the
        window itself, not of the source it was cut from, and its caption the noun head's tags off that vector
        (caption()). The tower runs on the card the first time a window is read and its vector stays in
        crop_sig.npy (a memmap beside the data, crop_done.npy its flags), so a later visit or run reads it free;
        cbuf[:nc] lists the encoded training windows, which step() replays (Train.crop_replay)"""
        from numpy.lib.format import open_memmap
        r, n = s.root, len(s.ix)
        mk = lambda f, dt, sh: open_memmap(f, "r+") if os.path.exists(f) else open_memmap(f, "w+", dt, sh)
        s.csig, s.cdone = mk(f"{r}/crop_sig.npy", np.float16, (n, SIG)), mk(f"{r}/crop_done.npy", np.bool_, (n,))
        s.win = np.load(f"{r}/kind.npy").astype(bool)
        s.inpool = np.zeros(n, bool)
        s.inpool[s.pool] = True
        c = np.flatnonzero(s.cdone & s.win & s.inpool)
        s.cbuf, s.nc = np.empty(n, np.int64), len(c)  # the encoded training windows, the ones replay draws from
        s.cbuf[:s.nc] = c
        s.tower = None  # loaded at the first window not yet encoded: with captions as words every one is
        s._nouns()
        s.nvec = torch.from_numpy(np.load(f"{r}/noun_vecs.npy")).float().to(s.dev)

    def tilt(s, cut, path="scratchpad/pref_head.pkl"):
        """-> the training rows whose OWN image vector the store's taste head (judges.Heads' ridge) scores >= CUT:
        a whole image by its stored vector, a window by crop_sig, the encoded ones only (the set the crop replay
        draws from; an unencoded window's score is unknown). A window inherits its source's taste.npy score, and a
        patch of sky cut from a 4.5 scene is not a 4.5, hence its own. Cached beside the data by cut and count"""
        import pickle
        whole = s.pool[~s.win[s.pool]] if s.csig is not None else s.pool
        # the encoded training windows (cbuf's set at load), from the pool, so a caption cache's cut applies
        wins = s.pool[s.win[s.pool] & s.cdone[s.pool]] if s.csig is not None else np.zeros(0, np.int64)
        f = f"{s.root}/taste_hi_{cut}_{len(whole)}_{len(wins)}.npy"
        if os.path.exists(f):
            return np.load(f)
        with open(path, "rb") as fh:
            mdl, text = pickle.load(fh)
        hi = []
        for src, rows in ((s.sig, whole), (s.csig, wins)):
            for i in range(0, len(rows), 1 << 16):  # sorted chunks: the memmap reads forward
                r = rows[i:i + (1 << 16)]
                V = np.asarray(src[r], np.float32)
                hi.append(r[np.clip(mdl.predict(np.hstack([V @ text.T, V])), 1, 5) >= cut])
        hi = np.concatenate(hi)
        np.save(f, hi)
        return hi

    def crop_vecs(s, rows):
        """-> (b, SIG) each window row's own SigLIP2 vector (the tower on the ones not yet in crop_sig.npy); the
        stored source vector for a whole image, which is already its own"""
        rows = np.asarray(rows)
        need = [r for r in rows if s.win[r] and not s.cdone[r]]
        if need:
            if s.tower is None:
                from pad.gen.siglip import Sig
                s.tower = Sig(s.dev)
            xs = []
            for r in dict.fromkeys(need):
                o, n, h, w = s.ix[r]
                a = np.frombuffer(zlib.decompress(s.blob[o:o + n]), np.uint8).reshape(h, w)
                rgba = render(a, s.pals[r].astype(np.int64), h, w)[1]
                rgb = rgba[..., :3] * (rgba[..., 3:] >= 128)  # emb_image's read: alpha dropped, clear pixels black
                xs.append(s.tower.prep(torch.from_numpy(rgb).float().to(s.dev) / 127.5 - 1))
            with torch.no_grad(), torch.autocast(s.dev, amp_dtype(s.dev), enabled=s.dev == "cuda"):
                v = F.normalize(s.tower.m(pixel_values=torch.cat(xs)).pooler_output.float(), dim=-1)
            u = np.array(list(dict.fromkeys(need)))
            s.csig[u], s.cdone[u] = v.cpu().numpy().astype(np.float16), True
            new = u[s.inpool[u]]
            s.cbuf[s.nc:s.nc + len(new)], s.nc = new, s.nc + len(new)
        return np.where(s.win[rows][:, None], s.csig[rows], s.sig[rows]).astype(np.float32)

    def words_pool(s):
        """the words path's training rows: every whole image, and the windows whose own vector is already in
        crop_sig.npy, so a window's tags cost no tower on the card (753k of them, the set tilt() scores). A row the
        captioner has not reached yet trains on its tags alone (compose), as the parent's noun-bag caption did"""
        s.pool = s.pool[~s.win[s.pool] | s.cdone[s.pool]]
        s.pool_k = (s.pool[~s.win[s.pool]], s.pool[s.win[s.pool]])

    def draw(s, rng, n):
        """-> N training rows; with captions as words, a window at the pool's own share of windows (the captioned rows
        come in another mix: the captioner runs whole images and the encoded windows), else uniform over the pool"""
        if s.caps is None:
            return rng.choice(s.pool, n)
        w = rng.random(n) < s.win_share
        (h, k), (ch, ck) = s.pool_k, s.cap_k
        return np.where(w, _pick(rng, k, ck, s.cap_share, n), _pick(rng, h, ch, s.cap_share, n))

    def tilted(s, rng, n):
        """-> N rows for the taste tilt (Train.taste_tilt), CAP_SHARE of them captioned as draw()'s"""
        return _pick(rng, s.hi, s.cap_hi, s.cap_share, n)

    def lean(s, share):
        """at each (re)load of the caption cache: the captioned rows of each kind and of the taste tilt, which draw()
        and tilted() take SHARE of their rows from (Train.cap_share)"""
        s.cap_share = share
        s.cap_k = tuple(r[s.caps.has(r)] for r in s.pool_k)
        s.cap_hi = None if s.hi is None else s.hi[s.caps.has(s.hi)]

    def _nouns(s):
        from pad import nouns
        from pad.gen.caption_match import CONTAINERS
        h = nouns.head()
        s.nW = torch.from_numpy(h["W"]).float().to(s.dev)
        s.nb = torch.from_numpy(h["b"]).float().to(s.dev)
        s.nok = torch.tensor([str(w) not in CONTAINERS for w in h["vocab"]], device=s.dev)
        s.vocab = [str(w) for w in h["vocab"]]

    def tags(s, rows):
        """-> [[noun]] each row's tags off its own image vector: at most 12 at the noun head's P(yes) >= nouns.CUT,
        likeliest first (caption()'s window tags, as text)"""
        from pad import nouns
        if s.nW is None:
            s._nouns()
        V = s.crop_vecs(rows) if s.csig is not None else s.sig[np.asarray(rows)].astype(np.float32)
        P = torch.sigmoid(torch.from_numpy(V).to(s.dev) @ s.nW + s.nb).masked_fill(~s.nok, 0)
        top = P.topk(min(12, P.shape[1]), -1)
        ok = (top.values >= nouns.CUT).cpu().numpy()
        return [[s.vocab[i] for i, o in zip(ix, oo) if o] for ix, oo in zip(top.indices.cpu().numpy(), ok)]

    def caption_text(s, rows, rng):
        """-> [str] each row's caption composed for this visit (pad.gen.words.compose): its own caption and tags"""
        from pad.gen.words import compose
        return [compose(c, t, rng) for c, t in zip(s.caps.get(np.asarray(rows)), s.tags(rows))]

    def caption_words(s, rows, rng):
        """-> (b, n, width) the composed captions' per-token states (pad.gen.words.Encoder, loaded on first use)"""
        if s.enc is None:
            from pad.gen.words import Encoder
            s.enc = Encoder(s.dev)
        return s.enc(s.caption_text(rows, rng))

    def caption(s, rows, rng):
        """-> (b, SIG) one composed caption vector a row (zero where the image has no segment): each part kept at
        KEEP, at least one part, a part's segments averaged, the parts summed and normalised. With crops(), a window
        row's caption is its own tags instead (at most 12, the noun head's P(yes) >= nouns.CUT, likeliest first, as
        v3_side's tags part), their "It shows <noun>." vectors averaged"""
        from pad import nouns
        rows, out = np.asarray(rows), torch.zeros(len(rows), SIG)
        if s.csig is not None and s.win[rows].any():
            wr = np.flatnonzero(s.win[rows])
            P = torch.sigmoid(torch.from_numpy(s.crop_vecs(rows[wr])).to(s.dev) @ s.nW + s.nb)
            P = P.masked_fill(~s.nok, 0)
            top = P.topk(min(12, P.shape[1]), -1)
            w = (top.values >= nouns.CUT).float()
            if "w" in s.tx:  # text2's tags are idf-weighted; a window's own tags the same way
                if not hasattr(s, "nidf"):
                    s.nidf = torch.from_numpy(np.load(f"{s.root}/noun_idf.npy")).float().to(s.dev)
                w = w * s.nidf[top.indices]
            v = (s.nvec[top.indices] * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
            out[wr] = torch.where(w.sum(1, keepdim=True) > 0, F.normalize(v, dim=-1), 0).cpu()
        for j, r in enumerate(rows):
            if s.csig is not None and s.win[r]:
                continue
            u = s.row_img[r]
            sg, pt = s.tx["seg"][s.tx["off"][u]:s.tx["off"][u + 1]], s.tx["part"][s.tx["off"][u]:s.tx["off"][u + 1]]
            if not len(sg):
                continue
            have = np.unique(pt)
            kept = [k for k in have if rng.random() < KEEP[k]] or [rng.choice(have)]
            sw = s.tx["w"][s.tx["off"][u]:s.tx["off"][u + 1]].astype(np.float32) if "w" in s.tx else np.ones(len(sg))
            v = sum(s.pw[k] * (sw[pt == k, None] * s.tx["vecs"][sg[pt == k]].astype(np.float32)).sum(0)
                    / max(sw[pt == k].sum(), 1e-6) for k in kept)
            out[j] = F.normalize(torch.from_numpy(v), dim=0)
        return out.to(s.dev)

    def batch(s, rows, rng, flip=True):
        """-> (m (b, C, C) slot / CLEAR / PAD, pal (b, K, 3) values or NONE, sig, taste, geo, plan (b, P, P) or None,
        or with the pyramid its levels and the plan, coarsest first), each image top left, mirrored half the time"""
        b = len(rows)
        # ponytail: no mirror with a plan (its codes are of the unmirrored image); encode mirrored codes if it matters
        flip = flip and s.plan is None
        m = np.full((b, C, C), PAD, np.int64)
        for j, r in enumerate(rows):
            o, n, h, w = s.ix[r]
            a = np.frombuffer(zlib.decompress(s.blob[o:o + n]), np.uint8).reshape(h, w)
            m[j, :h, :w] = a[:, ::-1] if flip and rng.integers(2) else a
        pal = s.pals[rows].astype(np.int64)
        pal[np.arange(K)[None] >= s.npal[rows][:, None]] = NONE
        y, x, H, W = s.place[rows].T.astype(np.float32)
        geo = np.stack([y / H, x / W, H / 512, W / 512], 1)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(s.dev)
        pl = None if s.plan is None else t(s.plan[rows].astype(np.int64))
        if s.lv:
            pl = pyramid(pl, s.cen, s.lv, s.pk) + [pl]
        sig = s.crop_vecs(rows) if s.csig is not None else s.sig[rows].astype(np.float32)
        return t(m), t(pal), t(sig), t(s.taste[rows]), t(geo), pl


def noised(sig, std, rng):
    """the image vector moved off itself (LAFITE): x + std |x| e, renormalised; zero rows stay zero"""
    e = torch.from_numpy(rng.standard_normal(sig.shape).astype(np.float32)).to(sig.device)
    out = sig + std * sig.norm(dim=1, keepdim=True) * e / math.sqrt(sig.shape[1])
    return torch.where(sig.abs().sum(1, keepdim=True) > 0, F.normalize(out, dim=1) * sig.norm(dim=1, keepdim=True), sig)


# ---- the draw

@dataclasses.dataclass(frozen=True)
class Draw:
    steps: int = 32
    temp: float = 1.0      # pixels
    ptemp: float = 1.0     # palette channels
    cfg: float = 1.0       # text guidance
    pe: float = 3.0        # the palette's curve, as trained
    pp: float = 2.0        # the plan's curve, as trained
    pltemp: float = 1.0    # plan codes
    revise: float = 0.0    # a committed pixel whose own value the step gives below this is redrawn (rule 49)
    remask: float = 0.0    # above 0 a pixel step hides each committed pixel again with chance remask / steps, and the
                           # same step redraws it from the context drawn since (ReMDM, Wang et al. 2025): a pixel
                           # committed at the start is redrawn about remask times. An early commit the later context
                           # rejects otherwise stays (rule 95). Chosen at random, not by the net's read of the committed
                           # value: the loss reads hidden pixels only, so that read is untrained, while a hidden pixel
                           # redrawn is a Gibbs step on what was learned, with no cut for CLEAR to absorb (rule 87).
                           # Under eb the budget counts first commits only
    ps: float = 1.0        # pixels committed by step k: (k / steps)^ps; above 1 a slow start (A's sq, rule 40)
    tend: float = 0.0      # above 0: the pixel temperature slides from temp to this over the draw (rule 74)
    pclock: float = 0.0    # above 0: the palette and plan on their own clock, all of them by step pclock * steps
    atok: float = 16.0     # phases: a plan level takes ceil(cells / atok) steps of phase A (1: the plan token by token)
    asteps: float = 0.0    # phases: above 0 each plan level takes min(cells, asteps) steps instead (owner 2026-12-11):
                           # the coarse levels token by token (the first commits fix the layout, rule 70), the finer
                           # ones a growing number of tokens a step, so every level gets at most asteps steps
    previse: float = 0.0   # a committed plan code (or CLEAR) the step gives below this is redrawn (rule 49), in phase A
    pjoint: float = 0.0    # phases: 1 draws the palette with the pixels in phase B (the joint path), 0 in phase A
                           # (ahead of a slow pixel start); 0 ties them to the pixels' hidden share, as hide() trains
    carry: float = 1.0     # with arch.soft: 1 carries each step's soft() maps into the next, 0 reads none (part 21's
                           # off read, the soft inputs' worth at the same weights)
    cmix: float = 0.0      # with carry: the carried maps moved this share of the way to uniform (owner 2026-12-12:
                           # a map from a step thousands of commits back is staler than training's, so read less sure)
    cpal: float = 1.0      # with carry: 0 reads the palette channels' map as zero (the pixels' and plan's still carried)
    cplan: float = 1.0     # with carry: 0 reads the plan levels' maps as zero
    ctemp: float = 1.0     # with carry: the carried logits divided by this before the softmax (above 1: read less sure,
                           # the map's shape kept, unlike cmix's uniform share on slots no map of training put mass on)
    fresh: float = 0.0     # with arch.soft: 1 makes each step's map in a first pass at its own state, as training does
                           # (carry 0: training's input exactly, at twice the passes; carry 1: that pass reads the carry)
    nplan: float = 1.0     # phases: above 1 phase A (plan and palette) is drawn this many times and the candidate whose
                           # codes the caption explains best is kept for phase B (plan search, todo/221): each code's
                           # log p(code | text) - log p(code | none) as committed, summed. A carried map does not
                           # cross into phase B
    eb: float = 0.0        # phases, palette in phase A: above 0 a pixel step commits, in the draw's random order, as
                           # many pixels as fit its budget of summed entropy (at least one). Pixels committed together
                           # are drawn from their marginals; the joint's distance from that product (their total
                           # correlation) is at most the summed entropy, so the budget bounds each step's error and the
                           # schedule follows the image: few commits while it is open, many once it is settled
                           # (EB-sampler, Ben-Hamu et al. 2025). steps is the pass budget: a step's budget is eb or the
                           # hidden pixels' entropy over the steps left, whichever is more, so the passes spread the
                           # image's entropy evenly and the last one never dumps the rest (a fixed eb at a cap did:
                           # 8 nats on one3's own draws left most pixels to pass 512). eb is then the tolerance below
                           # which a settled image finishes early. The order stays random, as trained (rule 76); tend
                           # slides by the share committed, not the step, along ps's curve
    ebw: float = 0.0       # with eb: above 0 a step's budget ramps from half to full over the first ebw of the pixels.
                           # The first commits share the unknown layout, so a nat committed together there costs more
                           # dependence than later (part 43); the steps after the ramp take up what it saved


# the eval's sampler (probes/palette/one3_sched): a slow pixel start under a palette on the plain clock (it settles the
# colours first, which made the draws coherent where a palette tied to the pixels did not), cooled to 0.6 by the end.
# one3_s's scheduled evals ran the plain 32-step linear draw ('')
EVAL_DRAW = "ps=2,tend=0.6,pclock=1"


def parse_draw(s, **kw):
    """'ps=2,tend=0.6' -> Draw with those fields over kw"""
    kw.update((k, int(v) if k == "steps" else float(v)) for k, v in (f.split("=") for f in s.split(",") if f))
    return Draw(**kw)


@torch.no_grad()
def draw(net, sig, taste, geo, size, spec=None, seed=0, start=None, keep=None, given=(), phases="AB", score=None,
         stats=None):
    """-> (m (b, C, C) slot / CLEAR / PAD, pal (b, K, 3)): everything hidden, both groups unmasked on their
    training curves in one random order each; size (b, 2) the h, w to draw; KEEP, a list, gets the drawn plan;
    GIVEN, plan levels coarsest first (the data's codes, None to draw a level), fixed from the start. With a pyramid,
    PHASES "A" draws the plan and palette only, "B" the pixels only (the plan given, the palette in START unless
    pjoint); SCORE, a (b,) tensor, gains each committed code's log p(code | sig) - log p(code | none); STATS, a
    dict, gains "passes", the pixel steps taken"""
    spec = spec or Draw()
    b, dev = len(sig), sig.device
    if spec.eb and not (net.arch.pyr_w and not spec.pjoint):  # elsewhere the palette and plan clocks read the
        raise ValueError("eb needs the phased draw with the palette in phase A")  # pixels' share before it is known
    if spec.nplan > 1 and net.arch.pyr_w and phases == "AB":  # plan search: the best of nplan phase A draws
        best = None
        for c in range(int(spec.nplan)):
            kp, sc = [], torch.zeros(b, device=dev)
            _, pc = draw(net, sig, taste, geo, size, spec, seed + 7919 * (c + 1), start, kp, given, "A", sc)
            if best is None:
                best, bpal, bs = kp[0], pc, sc
                continue
            w = (sc > bs)[:, None, None]
            best = [torch.where(w, q, p) for q, p in zip(kp[0], best)]
            bpal, bs = torch.where(w, pc, bpal), torch.maximum(sc, bs)
        if score is not None:
            score += bs
        x0 = torch.full((b, C, C), MASK, device=dev) if start is None else start[0]
        return draw(net, sig, taste, geo, size, spec, seed, (x0, bpal), keep, best, "B")
    g = torch.Generator(dev).manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(C, device=dev), torch.arange(C, device=dev), indexing="ij")
    ins = (yy[None] < size[:, :1, None]) & (xx[None] < size[:, 1:, None])
    x = torch.where(ins, MASK, PAD)
    pal = torch.full((b, K, 3), CMASK, device=dev)
    if start is not None:  # (x, pal) with some tokens given: they rank first in the order, so the schedule counts them
        x, pal = torch.where(ins, start[0], PAD), start[1].clone()
    rx = torch.rand(ins.shape, device=dev, generator=g).masked_fill(~ins, 2).masked_fill(ins & (x != MASK), -1)
    order = rx.flatten(1).argsort(1)  # the pixels' positions, first committed first
    rx = order.argsort(1).view(ins.shape)
    rp = torch.rand(pal.shape, device=dev, generator=g).masked_fill(pal != CMASK, -1).flatten(1).argsort(1).argsort(1).view(pal.shape)
    nx, npl = ins.flatten(1).sum(1), K * 3
    mc = (ins & (x != MASK)).flatten(1).sum(1)  # with eb: pixels committed so far, the first mc in the order
    given_x = ins & (x != MASK)  # start's pixels: never hidden again
    pk, plan, lq, ph = net.arch.pk, None, [], bool(net.arch.pyr_w)
    if pk:  # a block mostly outside the image is OUT, as v3_plan codes it; a pyramid cell when all its blocks are
        pin = F.avg_pool2d(ins[:, None].float(), C // P)[:, 0] >= 0.5
        for i, (_, _, kq) in enumerate(net.levels()):
            s_ = 2 ** i if i < len(net.arch.pyr) else P
            cin = pin.view(b, s_, P // s_, s_, P // s_).any(4).any(2)
            rq = torch.rand(cin.shape, device=dev, generator=g).masked_fill(~cin, 2).flatten(1).argsort(1).argsort(1)
            w = net.arch.pyr_w[i] if ph else None
            lq.append([torch.where(cin, kq + 2, kq + 1), rq.view(cin.shape), cin.flatten(1).sum(1), kq,
                       (lambda tp, w=w: _hidden(tp, w)) if w else (lambda tp: tp ** spec.pp)])
        for lev, gq in zip(lq, given):
            if gq is not None:
                lev[0] = torch.where(lev[0] == lev[3] + 2, gq, lev[0])
        plan = [q[0] for q in lq] if net.arch.pyr else lq[0][0]
    # a step: (the plan's clock, the palette's hidden share, the pixels' hidden share after it, the pixel step or None)
    sched, clock = [], lambda k, t: max(0.0, 1 - (k + 1) / (spec.pclock * spec.steps)) if spec.pclock else t
    if ph:  # phase A: each plan level over its window in ceil(cells / atok) steps, the palette on its window (or, with
        # pjoint, none of it), no pixel; phase B: the pixels on their schedule with the plan whole, and the palette whole
        # (or, with pjoint, drawn with them as one3_s draws it)
        for i, w in enumerate(net.arch.pyr_w if phases != "B" else ()):
            cells = (2 ** i if i < len(net.arch.pyr) else P) ** 2
            n = int(min(cells, spec.asteps)) if spec.asteps else math.ceil(cells / spec.atok)
            for j in range(n):
                c = 1 - w[0] - (w[1] - w[0]) * (j + 1) / n
                sched.append((c, 1.0 if spec.pjoint else _hidden(c, net.arch.pal_w), 1.0, None))
        for k in range(spec.steps if phases != "A" else 0):
            t = 1 - ((k + 1) / spec.steps) ** spec.ps
            sched.append((0.0, clock(k, t) ** spec.pe if spec.pjoint else 0.0, t, k))
    else:  # the pixels' hidden share after each step; the palette and plan follow it on their curves, as hide() ties
        for k in range(spec.steps):
            t = 1 - ((k + 1) / spec.steps) ** spec.ps
            sched.append((clock(k, t), clock(k, t) ** spec.pe, t, k))
    last = None  # arch.soft: the last step's logits, read as soft() maps on what is still hidden now (A's carried map,
    # rule 48: overwritten each step, a token committed since reads zero)
    for tp, hpal, t, k in sched:
        if k is not None and spec.eb and bool((mc >= nx).all()):
            break
        if k is not None and stats is not None:
            stats["passes"] = stats.get("passes", 0) + 1
        if spec.remask and k is not None:  # hidden again: a committed pixel's rank is inside the count, so this step's
            # commit below redraws it
            rm = torch.rand(x.shape, device=dev, generator=g) < spec.remask / spec.steps
            rm = rm & (x != MASK) & ins & ~given_x
            x = x.masked_fill(rm, MASK)
            if stats is not None:
                stats["remasked"] = stats.get("remasked", 0.0) + float((rm.flatten(1).sum(1) / nx).sum())
        sc = soft(*last, x, pal, plan, allowed(pal), spec.cmix, spec.ctemp) if last is not None else None
        if sc is not None and not (spec.cpal and spec.cplan):  # carry only some maps: which one costs the colours
            sc = (sc[0], sc[1] * spec.cpal, [q * spec.cplan for q in sc[2]])
        if spec.fresh and net.arch.soft:  # a first pass at this step's own state, as training makes its map (rule 48)
            sc = soft(*net(x, pal, sig, taste, geo, plan, sc), x, pal, plan, allowed(pal))
        lg, cl, pl = net(x, pal, sig, taste, geo, plan, sc)
        pc = pu = pl
        if spec.cfg != 1 or (score is not None and k is None):
            lu, cu, pu = net(x, pal, sig * 0, taste, geo, plan, sc)
        if spec.cfg != 1:
            lg, cl = lu + spec.cfg * (lg - lu), cu + spec.cfg * (cl - cu)
            if pl is not None:
                pl = [u + spec.cfg * (c - u) for c, u in zip(_lv(pl), _lv(pu))]
                pl = pl if net.arch.pyr else pl[0]
        last = (lg, cl, pl) if net.arch.soft and spec.carry else None
        for lev, lp, lc, lu_ in zip(lq, _lv(pl), _lv(pc), _lv(pu)):
            q, rq, nq, kq, hid = lev
            pq = (lp / spec.pltemp).softmax(-1)
            qs = torch.multinomial(pq.flatten(0, 2), 1, generator=g).view(q.shape)
            if spec.previse and (k is None or not ph):  # not under drawn pixels: they follow the plan they were drawn on
                own = pq.gather(-1, q.clamp(max=kq)[..., None])[..., 0]
                q = torch.where((q <= kq) & (own < spec.previse), qs, q)
            newq = (rq < (nq * (1 - hid(tp))).round().long()[:, None, None]) & (q == kq + 2)
            lev[0] = torch.where(newq, qs, q)
            if score is not None and k is None:  # the caption's log-likelihood ratio of what was just committed
                lr = lc.float().log_softmax(-1) - lu_.float().log_softmax(-1)
                score += (lr.gather(-1, qs[..., None])[..., 0] * newq).flatten(1).sum(1)
        if pk:
            plan = [q[0] for q in lq] if net.arch.pyr else lq[0][0]
        # the data's unused slots are a suffix (slot >= npal), and a used slot has three values: a slot with a value
        # or a pixel on it, or one before such a slot, may not turn NONE; a slot at or after a NONE one must
        # ponytail: two channels of one slot drawn in the same step can still disagree; render reads channel 0
        used = (pal < NONE).any(-1) | F.one_hot(x.flatten(1).clamp(max=K), K + 1)[..., :K].any(1)
        used = used.flip(1).cummax(1).values.flip(1)
        gone = (pal == NONE).any(-1).cummax(1).values
        cl = cl.clone()
        cl[..., NONE] = cl[..., NONE].masked_fill(used[..., None], -1e4)
        cl[..., :NONE] = cl[..., :NONE].masked_fill(gone[..., None, None], -1e4)
        cs = torch.multinomial((cl / spec.ptemp).softmax(-1).flatten(0, 2), 1, generator=g).view(pal.shape)
        newp = (rp < round(npl * (1 - hpal))) & (pal == CMASK)
        pal = torch.where(newp, cs, pal)
        if k is None:
            continue
        lg = lg.masked_fill(~torch.cat([~(pal == NONE).any(-1).cummax(1).values, allowed(pal)[:, K:]], 1)[:, None, None], -1e4)
        # the slide reads the share committed c through the fixed schedule's curve, c^(1/ps): so a pixel committed at
        # a given share is drawn at the same temperature under either rule (a bare c ran eb hotter: 0.80 average
        # against 0.73 at ps 2 and tend 0.6, with 4x the lone pixels, part 43)
        f = (mc / nx).view(-1, 1, 1, 1) ** (1 / spec.ps) if spec.eb else k / max(spec.steps - 1, 1)
        pr = (lg / (spec.temp + (spec.tend - spec.temp) * f if spec.tend else spec.temp)).softmax(-1)
        xs = torch.multinomial(pr.flatten(0, 2), 1, generator=g).view(ins.shape)
        if spec.revise:
            own = pr.gather(-1, x.clamp(max=K)[..., None])[..., 0]
            x = torch.where((x < CLEAR + 1) & (own < spec.revise), torch.where(xs == K, CLEAR, xs), x)
        xs = torch.where(xs == K, CLEAR, xs)
        if spec.eb:  # the next pixels in the order while their summed entropy fits the budget
            pf = pr.float()
            h = -(pf * pf.clamp_min(1e-12).log()).sum(-1).flatten(1).gather(1, order)
            rank = torch.arange(h.shape[1], device=dev)[None]
            open_ = (rank >= mc[:, None]) & (rank < nx[:, None])
            h = h.masked_fill(~open_, 0)
            budget = torch.maximum(h.sum(1) / (spec.steps - k), torch.full_like(h[:, 0], spec.eb))
            if spec.ebw and k < spec.steps - 1:
                budget = budget * (0.5 + 0.5 * (mc / nx / spec.ebw).clamp(max=1))
            fit = ((h.cumsum(1) <= budget[:, None] * (1 + 1e-5)) & open_).sum(1)
            if stats is not None and k == spec.steps - 1:  # what the cap forced past the budget: zero by design
                stats["forced"] = stats.get("forced", 0.0) + float(((nx - mc - fit) / nx).sum())
            mc = torch.minimum(nx, mc + fit.clamp(min=1)) if k < spec.steps - 1 else nx
            newx = (rx < mc[:, None, None]) & (x == MASK)
        else:
            newx = (rx < (nx * (1 - t)).ceil().long()[:, None, None]) & (x == MASK)
        x = torch.where(newx, xs, x)
    if keep is not None:
        keep.append(plan)
    return x, pal


def render(m, pal, h, w, bg=128):
    """one draw -> (h, w, 3) uint8 over a flat grey (the judges read RGB), and (h, w, 4) RGBA"""
    m, pal = m[:h, :w], pal.clip(max=255).astype(np.uint8)
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = pal[m.clip(max=K - 1)]
    rgba[..., 3] = np.where(m >= K, 0, 255)
    rgb = np.where(rgba[..., 3:] > 0, rgba[..., :3], bg).astype(np.uint8)
    return rgb, rgba


# ---- training

@dataclasses.dataclass(frozen=True)
class Train:
    arch: Arch
    data: str
    batch: int
    lr: float
    betas: tuple
    wd: float
    clip: float
    ema: float
    warmup: int        # linear LR warmup steps
    rp: float          # t = U^(1/rp): above 1 leans to mostly hidden
    pe: float          # the palette hides t^pe
    sig_drop: float    # share trained without the text (guidance)
    sig_noise: float   # LAFITE's noise on the image vector
    taste_drop: float
    text_share: float = 0.0   # share of rows (with a caption) conditioned on a composed caption vector instead
    rej: float = 0.5          # rows whose image is at reject_p >= rej are left out (with v3_side's files)
    pp: float = 2.0           # the plan hides t^pp (with arch.pk)
    plan_drop: float = 0.1    # share trained with the whole plan hidden
    decay: float = 0.0        # the last share of the run's train time, the LR falls linearly to 0 (g1d's anneal)
    phase_a: float = 0.0      # with arch.pyr_w: the share of rows in phase A (the plan and palette drawn, no pixel)
    pal_joint: float = 0.0    # with arch.pyr_w: the share of rows whose palette is drawn with the pixels (Draw.pjoint)
    front: float = 0.0        # with arch.pyr_w: the share of rows in the draw's first state, everything hidden (hide)
    lvw: tuple = ()           # with arch.pyr: the plan levels' loss weights, coarsest first (loss); () all 1
    pal_area: float = 0.0     # the share of the palette's training term weighted by each slot's pixels (loss); 0 by
                              # token alone, as before
    head_lr: float = 0.0      # with arch.pyr: an LR multiplier on the coarse levels' heads; 0 off (one3_front_feat.py)
    contrast: float = 0.0     # with arch.pk: the contrastive term's weight on phase A caption rows (loss NEG); 0 off
    contrast_m: float = 0.0   # its margin, nats of plan CE: a caption more than this ahead of another's adds nothing
    contrast_pal: float = 0.0    # the same term on the palette (owner 2026-12-19): the ladder put the caption's loss in
    contrast_pal_m: float = 0.0  # the drawn palette (real plan +.035 follow, real palette on top +.29); its margin,
                                 # nats of the palette's training CE (pal_area's mix)
    contrast_front: float = 0.0  # 1: each term on its group's first state only (phase A; the plan: every code hidden,
                                 # the palette: every channel), where the caption is all it has beside the coarse codes
                                 # drawn before it; a coarse level drawn, the finer ones should follow it, not the
                                 # caption (owner 2026-12-16; one3_front_gap.py reads the gaps it pushes)
    text: str = "text"        # the caption segments: text (v3_side) or text2 (v3_text2.py: rejected florence2, idf tags)
    pw: tuple = ()            # a kept part's weight, title, view, desc, tags, author; () all 1 (v3_cap_mix.py)
    crop_text: float = 0.0    # 1: a window's image vector and caption come from its own pixels (Data.crops); 0 its source's
    crop_replay: float = 0.0  # with crop_text: the share of window rows swapped for an already encoded training window
    self_cond: float = 0.0    # with arch.soft: the share of steps whose trained pass reads a gradient-free first pass's
                              # soft() maps at the same mask (A's recipe, rule 48); the rest read none
    accum: int = 0            # micro-batches of BATCH a step (0 or 1: one): the effective batch is batch x accum
    sparse: float = 0.0       # hide's SPARSE: the share of rows on a near-empty canvas (phase B, t on [sparse_t, 1])
    sparse_t: float = 0.0
    texp: float = 0.0         # hide's TEXP: t from the density exp(texp t), not U^(1/rp); 23 puts 90% at t >= 0.9
    tmix: float = 0.0         # hide's TMIX: that share of texp's rows uniform on [0, 1] (mid-draw, near-complete)
    words: str = ""           # with arch.words: the caption cache under data (probes/palette/v3_captions.py's caps.npz);
                              # every row conditions on its own caption's words; a row without one, on its tags
    cap_share: float = 0.0    # with words: the share of draw()'s rows (and the taste tilt's) taken from the captioned
                              # ones, the mix of windows and whole images kept; 0 every row alike. The captioner runs
                              # for days and the eval reads a sentence on every bench row, while the cache held 9% of
                              # the training rows (2026-12-18): at 0, the run trains on few of the sentences it is
                              # judged on (owner 2026-12-18)
    taste_tilt: float = 0.0   # the share of a micro-batch's rows swapped for rows whose own image scores taste >=
    taste_cut: float = 0.0    # taste_cut (Data.tilt): the quality anneal in the decay tail (owner 2026-12-16: 3.5);
                              # both 0 off, so a checkpoint from before them resumes


def negatives(r, capr, use, planx, palx, sig):
    """-> loss()'s NEG for a micro-batch, or None: each phase A caption row (CAPR, hide's USE) against the next such
    row's caption SIG, a term for each of R's plan and palette weights. With R.contrast_front, only rows at some term's
    first state, each term reading its own: the plan where every code is hidden (first_state), the palette where every
    channel is. PLANX before the plan drop, which hides every level at any clock"""
    terms = [(g, w, mg) for g, w, mg in (("plan", r.contrast, r.contrast_m), ("pal", r.contrast_pal,
                                                                            r.contrast_pal_m)) if w]
    if not terms:
        return None
    first = None
    if r.contrast_front:
        first = {"plan": first_state(planx, [*r.arch.pyr, r.arch.pk]), "pal": (palx == CMASK).flatten(1).all(1)}
    on = capr & use[2]
    if first is not None:
        on = on & torch.stack([first[g] for g, *_ in terms]).any(0)
    ix = on.nonzero()[:, 0]
    if len(ix) < 2:
        return None
    return ix, sig[ix].roll(1, 0), [(g, w, mg, None if first is None else first[g][ix]) for g, w, mg in terms]


def _pick(rng, every, some, share, n):
    """-> N rows of EVERY, SHARE of them (on average) from SOME, a subset of it: all from EVERY while SOME is empty"""
    if some is None or not len(some) or not share:
        return every[rng.integers(len(every), size=n)]
    return np.where(rng.random(n) < share, some[rng.integers(len(some), size=n)],
                    every[rng.integers(len(every), size=n)])


def bench(D, n=256):
    """n held rows, the same every run: whole images and windows as the held set has them"""
    return np.sort(np.random.default_rng(0).choice(D.held, n, replace=False))


def train_bench(D, n=256):
    """n training rows, the same every run. held()'s CE on them beside the held rows' is the train-held gap, the eval's
    only overfitting read: held CE alone cannot tell a model that memorises its rows from one that learns. The pool and
    the held split need not mix alike (arlink_train_held_gap.py read a gap from the mix), so read its trend, not its
    level. A window row's vector joins the crop replay once encoded; 256 of ~9.8M training rows leave the pool's
    draw as it was"""
    return np.sort(np.random.default_rng(0).choice(D.pool, n, replace=False))


def train_ce(net, D, rows, phase_a=0.0, pal_joint=0.0):
    """-> {train_<group>_ce}: held() on training rows (train_bench())"""
    return {f"train_{k[5:]}": v for k, v in held(net, D, rows, phase_a, pal_joint).items()}


HI = 4.5  # the taste a deploy asks for: the owner's 4s and 5s (docs/generation/the-target.md)


def _draws(net, cond, taste, geo, size, spec, seed, keep=None, given=()):
    """-> ([(h, w, 3) over grey], [(h, w, 4) RGBA]); KEEP gets each batch's drawn plan, GIVEN as draw()'s"""
    ims = []
    for i in range(0, len(cond), 32):
        sl = slice(i, i + 32)
        x, p = draw(net, cond[sl], taste[sl], geo[sl], size[sl], spec, seed=seed + i, keep=keep,
                    given=[None if g is None else g[sl] for g in given])
        ims += [render(x[j].cpu().numpy(), p[j].cpu().numpy(), *(int(v) for v in size[i + j])) for j in range(len(x))]
    return [a for a, _ in ims], [b for _, b in ims]


def follow(V, T, pre):
    """-> does each image answer its own caption: mean SigLIP cos(image, its caption) and the share whose own caption
    ranks first / in the top 5 among the bench's captions (rows without a caption left out). The judges' FDs compare
    sets and cannot tell a draw that ignores its caption from one that follows it"""
    has = np.abs(T).sum(1) > 0
    S = V[has] @ T[has].T
    rank = (S > S.diagonal()[:, None]).sum(1)
    return {f"{pre}cos": float(S.diagonal().mean()), f"{pre}top1": float((rank == 0).mean()),
            f"{pre}top5": float((rank < 5).mean())}


def held(net, D, rows, phase_a=0.0, pal_joint=0.0):
    """-> {held_<group>_ce}: the held rows' CE per group (and pyramid level) under fixed masks, as training hides them
    (PHASE_A, PAL_JOINT: the training's shares): seconds, so the cheap tier reads it between the draw evals. hide()
    draws its masks from torch's RNG and only t from the numpy one, so the masks are fixed by seeding torch here
    (until 2026-12-16 they moved every call); the fork leaves the training's RNG where it was"""
    dev = next(net.parameters()).device
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(0)
        return _held(net, D, rows, phase_a, pal_joint)


@torch.no_grad()
def _held(net, D, rows, phase_a, pal_joint):
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    if D.caps is not None:  # the eval's caption (read()'s), not the image vector the net no longer reads
        sig = D.caption_words(rows, np.random.default_rng(0))
    a = net.arch
    with torch.autocast(m.device.type, amp_dtype(m.device.type), enabled=m.device.type == "cuda"):
        x, px, qx, use = hide(m, pal, np.random.default_rng(1), 1.0, plan=plan, pk=a.pk, pyr=a.pyr, pyr_w=a.pyr_w,
                              pal_w=a.pal_w, phase_a=phase_a, pal_joint=pal_joint)
        gs = []
        for i in range(0, len(rows), 32):
            sl = slice(i, i + 32)
            cut = lambda v: [u[sl] for u in v] if a.pyr else v[sl]
            q = (None, None) if plan is None else (cut(plan), cut(qx))
            gs.append(loss(net, m[sl], pal[sl], x[sl], px[sl], sig[sl], taste[sl], geo[sl], True, *q,
                           [u[sl] for u in use]))
        fr = []  # a pyramid's levels each at its draw-time frontier, on every row: the coarser levels given; it, the
        # finer ones, the palette and the pixels hidden (the mixed masks above leave the 1 x 1 code ~13 rows of 256)
        for j, (q, k) in enumerate(zip(plan if a.pyr else [], [*a.pyr, a.pk])):
            qx = [u if i < j else torch.where(u == kk + 1, u, kk + 2) for i, (u, kk) in enumerate(zip(plan, [*a.pyr, a.pk]))]
            xh, ph = torch.where(m == PAD, PAD, MASK), torch.full_like(pal, CMASK)
            r = [loss(net, m[i:i + 32], pal[i:i + 32], xh[i:i + 32], ph[i:i + 32], sig[i:i + 32], taste[i:i + 32],
                      geo[i:i + 32], True, [u[i:i + 32] for u in plan], [u[i:i + 32] for u in qx])[3 + j]
                 for i in range(0, len(rows), 32)]
            fr.append((f"front{q.shape[1]}", float(torch.cat(r).nanmean())))
        # the draw's first pixels: the plan and palette whole, t uniform on [0.95, 1], every row (one3_pyr9)
        xs, pxs, qxs, us = hide(m, pal, np.random.default_rng(2), 1.0, plan=plan, pk=a.pk, pyr=a.pyr, pyr_w=a.pyr_w,
                                pal_w=a.pal_w, sparse=1.0, sparse_t=0.95)
        sp = []
        for i in range(0, len(rows), 32):
            sl = slice(i, i + 32)
            cut = lambda v: [u[sl] for u in v] if a.pyr else v[sl]
            q = (None, None) if plan is None else (cut(plan), cut(qxs))
            sp.append(loss(net, m[sl], pal[sl], xs[sl], pxs[sl], sig[sl], taste[sl], geo[sl], True, *q,
                           [u[sl] for u in us])[0])
    names = ("pix", "pal", "plan", *(f"plan{2 ** i}" for i in range(len(a.pyr))), "plan16")
    out = {f"held_{k}_ce": float(torch.cat(v).nanmean()) for k, v in zip(names, zip(*gs))}
    return out | {f"held_{k}_ce": v for k, v in fr} | {"held_sparse_ce": float(torch.cat(sp).nanmean())}


def read(net, D, rows, judges, spec, seed=0, tj=None, phase_a=0.0, pal_joint=0.0, hi=False, train_rows=None):
    """-> (metrics, sheet): the held rows drawn from their own image vector, size and place, judged against them;
    with captions also drawn from a composed caption (cap_*, the deploy input); with TJ (judges.Heads) the store's
    taste, reject and pixel-art heads on each set's draws, cap_follow_* (does a draw answer its own caption; real_follow_*
    the reals on the same captions), and with HI the captions drawn again at taste HI (hi_*: does the
    knob move the score; off by default since one3_pyr's read it equal to the plain draw, a third of the eval). With a pyramid, plan_agree{s}: the share of a level's drawn codes that its drawn 8 px plan
    gives back through pyramid() (the reals: 1 by construction), so a draw that leaves its own coarse plan shows.
    PHASE_A: the training's share, for the held CE. TRAIN_ROWS: train_<group>_ce, the same CE on training rows"""
    m, pal, sig, taste, geo, plan = D.batch(rows, np.random.default_rng(0), flip=False)
    size = torch.from_numpy(D.ix[rows][:, 2:4]).to(m.device)
    rr = [render(m[j].cpu().numpy(), pal[j].cpu().numpy(), *(int(v) for v in size[j])) for j in range(len(rows))]
    reals = [a for a, _ in rr]
    words = D.caps is not None  # the net reads captions only: the image-vector draw is gone, the caption draw stays
    with torch.autocast(m.device.type, amp_dtype(m.device.type), enabled=m.device.type == "cuda"):
        kept = []
        ims, ims4 = (None, None) if words else _draws(net, sig, taste, geo, size, spec, seed, kept if D.lv else None)
        txt = bool(D.tx) or words
        cv = (D.caption_words if words else D.caption)(rows, np.random.default_rng(0)) if txt else None
        caps, caps4 = _draws(net, cv, taste, geo, size, spec, seed, kept if words and D.lv else None) if txt else \
            (None, None)
        hi = _draws(net, cv, torch.full_like(taste, HI), geo, size, spec, seed) if txt and tj and hi else (None, None)
        hi, hi4 = hi
    a = net.arch
    met = held(net, D, rows, phase_a, pal_joint)
    if words:  # the bench's text is its tags alone until the captioner reaches it: evals either side differ in that
        met["cap_have"] = float(D.caps.has(np.asarray(rows)).mean())
    if train_rows is not None:
        met.update(train_ce(net, D, train_rows, phase_a, pal_joint))
    if ims:
        met.update(judges(ims))
    if kept:
        lv = [torch.cat(v) for v in zip(*kept)]
        for c, back, k in zip(lv, pyramid(lv[-1], D.cen, D.lv, a.pk), a.pyr):
            code = (c < k) & (back < k)
            met[f"plan_agree{c.shape[1]}"] = float(((c == back) & code).sum() / code.sum().clamp(min=1))
    sheet = {"real": reals[:32]} | ({"draw": ims[:32]} if ims else {})
    if caps:
        met.update({f"cap_{k}": v for k, v in judges(caps).items()})
        sheet["cap"] = caps[:32]
    if tj:
        for name, a in (("", ims4), ("cap_", caps4), ("hi_", hi4)):
            if a:
                h = tj(a)
                met.update(tj.summary(h, name))
                if name == "cap_":  # the real is the yardstick: how well its own image answers the same caption
                    if words:  # the caption's SigLIP2 text vector, as the vector path's composed caption was
                        from pad.gen.words import siglip_text
                        T = siglip_text(D.caption_text(rows, np.random.default_rng(0)))
                    else:
                        T = cv.float().cpu().numpy()
                    met.update(follow(h["vec"], T, "cap_follow_") | follow(tj([b for _, b in rr])["vec"], T, "real_follow_"))
        if hi:
            sheet["hi"] = hi[:32]
    return met, sheet


def fit_batch(eff, trial, budget, grow=1.0):
    """-> (micro-batch, checkpointing) that trains fastest within BUDGET bytes for an effective batch EFF, or None.
    trial(mb, ck) -> (peak bytes, s a row), None on OOM. GROW > 1 first tries plain micro-batches above EFF, up to
    GROW x EFF in steps of half EFF, largest first: the first that fits is the step (the effective batch grows with
    the card; checkpointing would cost a third more a row for it). Else halves down from EFF; checkpointing is tried
    only where the plain net does not fit, and the search ends at the first plain fit (a smaller one is not faster)."""
    for mb in range(int(grow * eff) // (eff // 2) * (eff // 2), eff, -(eff // 2)) if eff > 1 else ():
        got = trial(mb, False)
        if got is not None and got[0] <= budget:
            return mb, False
    best, mb = None, eff
    while mb >= 1 and eff % mb == 0:
        for ck in (False, True):
            got = trial(mb, ck)
            ok = got is not None and got[0] <= budget
            if ok and (best is None or got[1] < best[2]):
                best = (mb, ck, got[1])
            if ok:
                break
        if best and not best[1]:
            break
        mb //= 2
    return best and best[:2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--grad-ckpt", nargs="?", const=True, default=False, type=int,
                    help="recompute the blocks in the backward: all, or the first N (one3_speed: 4 fits 12 GB at batch 32)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the training net (one3_speed: -24%% a step)")
    ap.add_argument("--pixel", action="store_true", help="the eval also runs pixel_auc (a ConvNeXt critic trained five "
                    "times a set: half the eval, and 0.99+ on every one3 eval so far): the expensive tier")
    ap.add_argument("--draw", default=EVAL_DRAW, help="the eval's Draw fields, e.g. 'ps=2,tend=0.6'; '' the plain draw")
    ap.add_argument("--eval-only", metavar="CKPT", help="one tagged eval of CKPT's EMA weights into OUT, no training")
    ap.add_argument("--tag", default="reread")
    ap.add_argument("--seeds", default="0", help="with --eval-only: the draw seeds, comma-separated, one tagged eval "
                    "each (TAG_s<seed> past the first 0): a single draw's FD varies by seed, so a step's change needs "
                    "several")
    ap.add_argument("--init", default="", help="a checkpoint to fork under this recipe when OUT has none (harness)")
    ap.add_argument("--no-fork-eval", action="store_true",
                    help="a fork evals on its parent's schedule, not at once (an eval on a T4 costs ~30 min a restart)")
    ap.add_argument("--hi", action="store_true", help="the eval also draws the captions at taste HI (hi_*)")
    ap.add_argument("--eval-every", type=float, default=0, help="train-min between draw evals (default the harness's "
                    "hour); a short Colab session spaces them out, since one cfg 2 eval costs ~30 min of a T4")
    ap.add_argument("--held-only", action="store_true", help="no draws or judges: every 10 train-min the held CE of "
                    "the raw and the EMA weights (an LR test reads the raw ones, which the EMA lags by ~1/(1-ema) steps)")
    ap.add_argument("--fit", action="store_true", help="the micro-batch and checkpointing measured to fit this card "
                    "fastest, the effective batch kept (the recipe's batch x accum); not recorded, so a resume is free")
    ap.add_argument("--grow", type=float, default=1.0, help="with --fit: let the effective batch grow to up to GROW x "
                    "the recipe's where the card holds it in one plain micro-batch, the LR by its square root")
    args = ap.parse_args()
    from pad.gen import config, harness
    from pad.gen.judges import Judges
    r = config.load(args.recipe, Train, args.set)
    torch.set_float32_matmul_precision("high")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert bool(r.words) == bool(r.arch.words), "train.words (the caption cache) and arch.words go together"
    D = Data(r.data, dev, r.rej, plan=bool(r.arch.pk), pyr=r.arch.pyr, pk=r.arch.pk, text=r.text, pw=tuple(r.pw),
             words=r.words)
    if r.crop_text:
        D.crops()
    if D.caps is not None:  # the encoder on the card before --fit measures what is left of it
        from pad.gen.words import Encoder
        assert D.csig is not None, "train.words needs crop_text: a window's tags come off its own encoded vector"
        D.words_pool()
        D.enc = Encoder(dev)
        print(f"words: {len(D.pool)} training rows ({len(D.pool_k[1])} windows, drawn at {D.win_share:.3f}), "
              f"{D.caps.has(D.pool).mean():.3f} of them and {D.caps.has(bench(D)).mean():.3f} of the bench captioned; "
              f"{D.enc.width}-wide states", flush=True)
    if r.taste_tilt:
        assert r.taste_cut > 0, "taste_tilt needs a taste_cut"
        D.hi = D.tilt(r.taste_cut)
        print(f"taste tilt: {len(D.hi)} training rows at own taste >= {r.taste_cut}, {r.taste_tilt:.0%} of each batch",
              flush=True)
    if D.caps is not None:
        D.lean(r.cap_share)
        print(f"captioned rows: {r.cap_share:.0%} of the draws from the {len(D.cap_k[0]) + len(D.cap_k[1])} "
              f"captioned ones" + ("" if D.cap_hi is None else f" ({len(D.cap_hi)} of the taste tilt's)"), flush=True)
    net = Net(r.arch).to(dev)
    if r.arch.tree:  # before the EMA's copy; a resumed or forked checkpoint's trees replace these
        net.set_tree([*D.lv, D.cen])
    net.grad_ckpt = args.grad_ckpt
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(r.ema))
    heads = {id(p) for p in net.pyrhead.parameters()} if r.head_lr else set()  # the coarse levels' heads
    groups = [{"params": [p for p in net.parameters() if id(p) not in heads]}]
    groups += [{"params": [p for p in net.parameters() if id(p) in heads], "mult": r.head_lr}] if heads else []
    opt = torch.optim.AdamW(groups, r.lr, betas=r.betas, weight_decay=r.wd, fused=dev == "cuda")
    # static: the word length takes few values (pad.gen.words.BUCKET), and the dynamic graph failed on them
    fwd = torch.compile(net, dynamic=False) if args.compile else net
    amp = amp_dtype(dev)  # fp16 on a pre-Ampere card (T4), with the scaler; bf16 (scaler off, a pass-through) elsewhere
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda" and amp == torch.float16)
    rows, trows = bench(D), train_bench(D)
    m, pal, *_ = D.batch(rows, np.random.default_rng(0), flip=False)
    J = TJ = None
    if not args.held_only:  # the judges load CLIP, DINOv3 and the store's heads: the draw evals' alone
        reals = [render(m[j].cpu().numpy(), pal[j].cpu().numpy(), *(int(v) for v in D.ix[rows[j]][2:4]))[0]
                 for j in range(len(rows))]
        J = Judges(reals, dev, pixel=args.pixel)
        from pad.gen.judges import Heads
        TJ = Heads(dev)
        rt = TJ.summary(TJ([render(m[j].cpu().numpy(), pal[j].cpu().numpy(), *(int(v) for v in D.ix[rows[j]][2:4]))[1]
                            for j in range(len(rows))]))
        print("the store's heads on the bench reals: " + "  ".join(f"{k} {v:.3f}" for k, v in rt.items()), flush=True)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, {len(D.pool)} train rows, batch {r.batch}"
          f" x {max(1, r.accum)}", flush=True)
    logs = []

    # the micro-batch, the accumulation and an LR factor: not the recipe's, so --fit and an OOM can change them
    B = {"mb": r.batch, "acc": max(1, r.accum), "lrx": 1.0}

    def micro(i, j):
        """one micro-batch J of step I: forward, backward of its share of the step's loss -> its loss"""
        rng = np.random.default_rng(1000003 * i + 13 + 7919 * j)
        n = B["mb"]
        rows = D.draw(rng, n)
        if r.crop_text and r.crop_replay and D.nc and D.caps is None:  # replay: fewer windows through the tower a step
            sw = D.win[rows] & (rng.random(n) < r.crop_replay)
            rows = np.where(sw, D.cbuf[rng.integers(D.nc, size=n)], rows)
        if r.taste_tilt:  # after the replay, so a tilted window stays the encoded one its score was read from
            rows = np.where(rng.random(n) < r.taste_tilt, D.tilted(rng, n), rows)
        m, pal, sig, taste, geo, plan = D.batch(rows, rng)
        if D.caps is not None:  # every row its own caption's words: the image vector is only a read-back (rule 15)
            sig = D.caption_words(rows, rng)
            capr = sig.abs().sum((1, 2)) > 0
        else:
            sig = noised(sig, r.sig_noise, rng)
            capr = torch.zeros(n, dtype=torch.bool, device=dev)
            if D.tx and r.text_share:
                cap = D.caption(rows, rng)
                capr = torch.from_numpy(rng.random(n) < r.text_share).to(dev) & (cap.abs().sum(1) > 0)
                sig = torch.where(capr[:, None], cap, sig)
        keep = torch.from_numpy(rng.random(n) >= r.sig_drop).to(dev)
        sig, capr = sig * keep.view(-1, *[1] * (sig.dim() - 1)), capr & keep
        taste = torch.where(torch.from_numpy(rng.random(n) < r.taste_drop).to(dev), float("nan"), taste)
        a = r.arch
        x, palx, planx, use = hide(m, pal, rng, r.rp, r.pe, plan, r.pp, a.pk, a.pyr, a.pyr_w, a.pal_w, r.phase_a,
                                   r.pal_joint, r.front, r.sparse, r.sparse_t, r.texp, r.tmix)
        # before the plan drop, which hides every level at any clock
        neg = negatives(r, capr, use, planx, palx, sig) if plan is not None else None
        if plan is not None:  # the plan dropped as a group (every level): draws without one, and plan guidance
            drop = torch.from_numpy(rng.random(n) < r.plan_drop).to(dev)[:, None, None]
            planx = [torch.where(drop & (q != k + 1), k + 2, qx)
                     for q, qx, k in zip(_lv(plan), _lv(planx), [*r.arch.pyr, r.arch.pk])]
            planx = planx if r.arch.pyr else planx[0]
        with torch.autocast(dev, amp, enabled=dev == "cuda"):
            sc = None
            if r.arch.soft and rng.random() < r.self_cond:
                with torch.no_grad():
                    sc = soft(*fwd(x, palx, sig, taste, geo, planx), x, palx, planx, allowed(pal))
            lo, parts = loss(fwd, m, pal, x, palx, sig, taste, geo, plan=plan, planx=planx, use=use, lvw=r.lvw,
                             neg=neg, sc=sc, pal_area=r.pal_area)
        scaler.scale(lo / B["acc"]).backward()
        nt = bool(r.contrast) + bool(r.contrast_pal)
        if nt and neg is None:  # the gaps' slots kept, so the parts stack
            parts = (*parts, *[torch.full((), float("nan"), device=dev)] * nt)
        logs.append(torch.stack(parts).detach())
        return lo.detach()

    def optstep(i):
        for pg in opt.param_groups:
            tail = min(1.0, max(0.0, 1 - harness.FRAC) / r.decay) if r.decay else 1.0
            pg["lr"] = r.lr * B["lrx"] * pg.get("mult", 1.0) * min(1.0, (i + 1) / r.warmup) * tail
        opt.zero_grad(set_to_none=True)
        lo = sum(micro(i, j) for j in range(B["acc"])) / B["acc"]
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), r.clip)
        scaler.step(opt)
        scaler.update()
        ema.update_parameters(net)
        if len(logs) >= 500:
            v = torch.stack(logs).nanmean(0).tolist()
            names = ("pixel", "palette", "plan", *(f"plan{2 ** i}" for i in range(len(r.arch.pyr))), "plan16",
                     *(("contrast gap",) if r.contrast else ()), *(("contrast pal gap",) if r.contrast_pal else ()))
            print(f"parts step {i}: " + "  ".join(f"{k} ce {a:.4f}" for k, a in zip(names, v)), flush=True)
            logs.clear()
        return lo

    recheck = [0.0]

    def step(i):
        if D.caps is not None and time.time() > recheck[0]:  # each merge of new captions is swapped in under the run
            recheck[0] = time.time() + 120
            if D.caps.reload() and i:
                D.lean(r.cap_share)
                print(f"captions at step {i}: {len(D.caps)} rows, {D.caps.has(D.pool).mean():.3f} of the training "
                      f"rows and {D.caps.has(rows).mean():.3f} of the bench", flush=True)
        while True:
            try:
                return optstep(i)
            except torch.OutOfMemoryError:
                if B["mb"] == 1:
                    raise
            opt.zero_grad(set_to_none=True)  # outside the except: its frame no longer pins the step's tensors
            logs.clear()
            torch.cuda.empty_cache()
            B.update(mb=B["mb"] // 2, acc=B["acc"] * 2)
            print(f"out of memory at step {i}: micro-batch {B['mb']} x {B['acc']} from here", flush=True)

    def evaluate(i, t, seed=0):
        if args.held_only:  # held CE on the raw weights beside the EMA's: an LR's effect before the EMA catches up
            raw = held(net.eval(), D, rows, r.phase_a, r.pal_joint)
            v = {f"raw_{k}": x for k, x in raw.items()} | held(ema.module.eval(), D, rows, r.phase_a, r.pal_joint)
            v |= train_ce(ema.module.eval(), D, trows, r.phase_a, r.pal_joint)
            print(f"held-only step {i} ({t / 60:.0f} train-min): " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()),
                  flush=True)
            return harness.Eval(v, "raw_held_sparse_ce", {"none": [np.zeros((8, 8, 3), np.uint8)]})
        met, sheet = read(ema.module.eval(), D, rows, J, parse_draw(args.draw, pe=r.pe, pp=r.pp), seed=seed, tj=TJ,
                          phase_a=r.phase_a, pal_joint=r.pal_joint, hi=args.hi, train_rows=trows)
        print(f"eval step {i} ({t / 60:.0f} train-min): " + "  ".join(f"{k} {v:.4f}" for k, v in met.items()
                                                                       if isinstance(v, float)), flush=True)
        key = "cap_dino_fd32" if D.tx or D.caps is not None else "dino_fd32"  # deploy has only text: best.pt follows it
        side = ("cap_clip_fd32", "held_pix_ce") if D.caps is not None else ("dino_fd32", "clip_fd32", "held_pix_ce")
        return harness.Eval(met, key, sheet, side)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=dev, weights_only=False)
        ema.load_state_dict(ck["ema"])
        os.makedirs(args.out, exist_ok=True)
        print(f"eval only: {args.eval_only} with draw '{args.draw}'", flush=True)
        for sd in map(int, args.seeds.split(",")):
            harness.eval_once(args.out, lambda i, t: evaluate(i, t, sd), ck["step"], ck["t"],
                              args.tag if sd == 0 else f"{args.tag}_s{sd}")
        return
    def probe():  # the cheap tier: every group's held CE every 10 train-min, seconds; the draw evals stay hourly
        v = held(ema.module.eval(), D, rows, r.phase_a, r.pal_joint)
        print("held " + "  ".join(f"{k[5:-3]} {x:.4f}" for k, x in v.items()), flush=True)
        return sum(x for k, x in v.items() if k in ("held_pix_ce", "held_pal_ce", "held_plan_ce"))

    if args.fit and dev == "cuda":
        def trial(mb, ck):
            B.update(mb=mb, acc=max(1, eff // mb))
            net.grad_ckpt = ck
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if D.enc is not None:  # the longest caption a batch can carry, not this draw's: captions grow under the run
                D.enc.floor = D.enc.wmax
            try:
                micro(10 ** 9, 0)
                torch.cuda.synchronize()
                t0 = time.time()
                micro(10 ** 9 + 1, 0)
                torch.cuda.synchronize()
                return torch.cuda.max_memory_allocated(), (time.time() - t0) / mb
            except torch.OutOfMemoryError:
                return None
            finally:
                net.zero_grad(set_to_none=True)
                logs.clear()
                if D.enc is not None:
                    D.enc.floor = 0

        eff, fwd = B["mb"] * B["acc"], net  # eager: compiled steps take no more memory
        free, total = torch.cuda.mem_get_info()
        budget = 0.85 * (free + torch.cuda.memory_reserved())  # what this process can have; the rest is evals' slack
        got = fit_batch(eff, trial, budget, args.grow)
        if got is None:
            raise SystemExit(f"--fit: not even a micro-batch of 1 fits in {budget / 2 ** 30:.1f} GiB")
        # a grown batch: the LR by its square root (Adam's rule), so the step's noise stays about as it was
        B.update(mb=got[0], acc=max(1, eff // got[0]), lrx=math.sqrt(max(got[0], eff) / eff))
        net.grad_ckpt = got[1]
        print(f"fit: micro-batch {B['mb']} x {B['acc']} (effective {B['mb'] * B['acc']}, the recipe's {eff}; LR x"
              f"{B['lrx']:.2f}), checkpointing {'on' if got[1] else 'off'} ({budget / 2 ** 30:.1f} GiB of "
              f"{total / 2 ** 30:.1f})", flush=True)
        fwd = torch.compile(net, dynamic=False) if args.compile else net
    if args.held_only:
        harness.EVAL_EVERY = 600  # cheap: every 10 train-min
    elif args.eval_every:
        harness.EVAL_EVERY = int(args.eval_every * 60)
    harness.run(args.out, args.hours * 3600, config.as_dict(r), net, ema, opt, step=step, evaluate=evaluate,
                probe=None if args.held_only else probe, init=args.init,
                fork_eval=not args.no_fork_eval)


if __name__ == "__main__":
    main()
