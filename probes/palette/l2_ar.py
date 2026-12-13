# L2 (2026-11-14): the 2 px stage drawn one cell at a time by a causal transformer, on a 4 px map, then G9's hop.
# Why (coarse-to-fine.md, "L4 at step 14,150"): with the bench reals' own 4 px map, G10l + G9 still score FD32 18.9,
# named 0.764 and struct 0.874, while G9 alone from the real 2 px map is FD32 1.6 and named 0.53. So the named and
# struct gaps are G10l's (a flow drawing every 2 px cell in parallel), and no layout model can move them. L2 is L4's
# recipe one level down: the exact joint likelihood, each ambiguous decision taken after the ones before it.
# A token is a 2 px cell's pair: a = its commonest slot, b = its second or U (G9's `two`, what G9 reads). a is drawn
# first, then b given a. Only the 64 x 64 cells G9 reads are drawn (the bench's centre, a random crop in training).
# Each cell sees its 4 px parent through a 5x5 conv over the whole window's 4 px map, so the layout below and to the
# right of the raster front is known, as it is to G10l.
#   l2_ar.py train | check      (env: g10e_flow's flags, CPX=4; L4CK=<L4 ckpt> adds rows on L4's drawn layouts)
import math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g10e_flow as F
import g9_tree as N
import tok as T
import l4_ar as L4

OUT = os.environ.get("L2_OUT", "scratchpad/l2")
D, DEPTH, H = L4.D, L4.DEPTH, L4.H
BATCH, TRAIN_S, SAVE_S = L4.BATCH, L4.TRAIN_S, 1800
# an eval's draw set is 217 s, and two every 30 min were 20% of the card (2026-11-14); the owner's budget is 10%, so
# draws are hourly, real 4 px layouts every time and L4's every other time: about 9%
EVAL_S = 3600
G2 = 64  # cells a side: the 128 px G9 reads
U = N.U  # b of a one-colour cell; the same id as L4.OUTT, told apart by position (b vs a)
CKPT, TEMP, EMA = L4.CKPT, L4.TEMP, L4.EMA
# SIGC (2026-11-15, after ANY tied raster): L2 reads the scene's stored SigLIP2 vector, as L4's SIGC does. Shuffling
# the caption moved L2's held-out ce 0.25% on v2, where nearly every row has text, so detail that depends on what the
# scene is cannot come from the caption. Its own env var: L4's SIGC run builds this net as its judge from a checkpoint
# without the layer.
SIGC = os.environ.get("L2_SIGC") == "1"
# draws contradicted their 4 px parent in 2-4% of blocks (l2_probe, 2026-11-15); KEEP4 allows a slot only while the
# parent can still be its block's majority (blocks4's argmax, ties to the lower slot) when the block's remaining cells come in
KEEP4 = os.environ.get("KEEP4", "0") == "1"
# ANY (2026-11-15, owner's design talk): raster order leaves a cell blind to the row below, and the soft-parallel G10l
# failed because a half-committed outline tells its neighbours nothing. ANY trains one bidirectional model on any
# subset of cells, each shown hard, hidden, or soft (a = the model's own prediction, Gumbel-sharpened), loss on the
# hidden and soft ones; SAMPLER picks how it draws: gibbs = a stride-8 lattice pass coarse to fine, then annealed
# redraws of far-apart subsets; soft = every cell's lean re-sharpened each round, the noise falling to a commit.
ANY = os.environ.get("ANY", "0") == "1"
SAMPLER = os.environ.get("SAMPLER", "gibbs")
STRIDE, SWEEPS, ROUNDS = int(os.environ.get("STRIDE", "8")), float(os.environ.get("SWEEPS", "1")), int(os.environ.get("ROUNDS", "24"))
# softlat (owner, 2026-11-15): soft first, coarse lattice level by level, every placed cell re-sharpened each pass as tau
# falls to TAU_END; EXTRA more soft passes once every cell has had one; then the gibbs lattice pass commits each cell
# given soft neighbours, so no cell is drawn hard from the 4 px layout alone. It starts from hidden cells, a state
# training shows, where soft starts from a uniform lean that no training row ever had
EXTRA, TAU_END = int(os.environ.get("EXTRA", "2")), float(os.environ.get("TAU_END", "0.3"))
# snap (owner, 2026-11-15): softlat, but a cell whose own probability passes SNAP shows its value hard to the others,
# and falls back to soft below UNSNAP; SNAP_EXTRA passes after coverage, in 2x2 quarters so each cell is re-read
SNAP, SNAP_EXTRA = float(os.environ.get("SNAP", "0.8")), int(os.environ.get("SNAP_EXTRA", "8"))
UNSNAP = float(os.environ.get("UNSNAP", str(SNAP)))
# more samplers (owner, 2026-11-15 09:30), each the probe's question about where a draw's budget goes:
# remask: the gibbs lattice pass, then REMASK_R rounds of four quarter passes; each redraws the REMASK_FRAC of its
#   quarter whose current a is least likely given the rest (ReMDM's remasking, aimed at errors instead of at random)
# conf: MaskGIT - CONF_K passes, cosine schedule, each commits the hidden cells whose drawn value is likeliest, ranked
#   with Gumbel noise at CONF_T falling to 0. Flat cells are the most confident, so it should deepen the flat-mode trap
# eb: entropy-bounded steps - each pass commits the lowest-entropy hidden cells while their summed entropy stays under
#   EB_BUDGET nats a crop, so flat regions go many at a time and detail few at a time; everything left at EB_MAX
# LVL_T: per-level temperatures for the gibbs lattice pass, coarse to fine (variety in the layout, care in the detail)
# KEEP4 also holds for these: a slot only while the 4 px parent can still be its block's majority, given the block's hard cells
REMASK_R, REMASK_FRAC = int(os.environ.get("REMASK_R", "2")), float(os.environ.get("REMASK_FRAC", "0.1"))
CONF_K, CONF_T = int(os.environ.get("CONF_K", "16")), float(os.environ.get("CONF_T", "4.5"))
EB_BUDGET, EB_MAX = float(os.environ.get("EB_BUDGET", "200")), int(os.environ.get("EB_MAX", "64"))
LVL_T = [float(v) for v in os.environ["LVL_T"].split(",")] if os.environ.get("LVL_T") else None
# training against the samplers (2026-11-15 10:00). ANY trains on iid masks at a rate ~ U(0, 1) with the loss a mean over
# hidden cells, so a row's weight is its hidden count: rates under 1/16, where the lattice's last passes, every sweep and
# every remask score sit, get a tenth of their share. The lattice samplers hide regular grids, never an iid scatter,
# and softlat / snap end with every cell soft, a state 0.3% of training rows come near.
# ANY_W=1: the loss a mean per row (MDLM's 1/t weight), each row at most S/STRIDE^2 cells' worth, the fewest a pass hides.
# ANY_LAT=p: a share p of rows hides the lattice's offsets from a random K on, coarse to fine as gibbs places them;
#   on half of those the earlier offsets are soft, as softlat shows them (K = STRIDE^2: every cell soft).
# MASKS (eval): held-out ce under each named mask, then exit - the check that the trained model reads them.
ANY_W, ANY_LAT = os.environ.get("ANY_W", "0") == "1", float(os.environ.get("ANY_LAT", "0"))


def lat_order():
    """the gibbs lattice's offsets coarse to fine, each one's level, and the number of levels less one"""
    nb = STRIDE.bit_length() - 1
    lvl = lambda o: 0 if o == 0 else nb - ((o & -o).bit_length() - 1)  # 0 at offset 0, nb on the odd offsets
    order = sorted(range(STRIDE * STRIDE), key=lambda k: (max(lvl(k // STRIDE), lvl(k % STRIDE)), lvl(k // STRIDE) + lvl(k % STRIDE), k))
    return order, [max(lvl(k // STRIDE), lvl(k % STRIDE)) for k in order], nb
os.makedirs(OUT, exist_ok=True)


def net():
    import torch
    from torch import nn
    Block = L4.block_cls(D, H)
    if ANY:
        class Bi(Block):  # the same weights, attention over every cell
            def forward(s, z, mk, mv, att, cache=None, i=None):
                F_ = torch.nn.functional
                q, k, v = (L4_hd(u) for u in s.qkv(s.n1(z)).chunk(3, -1))
                z = z + s.o1(F_.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
                z = z + s.o2(F_.scaled_dot_product_attention(L4_hd(s.q(s.n2(z))), mk, mv, attn_mask=att).transpose(1, 2).flatten(2))
                return z + s.mlp(s.n3(z))
        L4_hd = lambda u: u.unflatten(-1, (H, D // H)).transpose(1, 2)
        Block = Bi

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pal, self.pid = nn.Linear(4, D), nn.Embedding(T.NT, D)
            self.ta, self.tb, self.t4 = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
            self.spec = nn.Parameter(torch.randn(4, D) * 0.02)  # BOS, outside cell, b = U, outside 4 px block
            self.row, self.col = nn.Parameter(torch.randn(G2, D) * 0.02), nn.Parameter(torch.randn(G2, D) * 0.02)
            self.flag = nn.Parameter(torch.randn(2, D) * 0.02)
            self.par = nn.Conv2d(D, D, 5, padding=2)
            self.txt, self.words = nn.Linear(1152, D), nn.Linear(1152, D)
            self.geo = nn.Linear(7 * 16, D)  # the window's place and size, taste, the crop's place in the window
            self.null = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            self.norm, self.qa, self.qb, self.ain = nn.LayerNorm(D), nn.Linear(D, F.E), nn.Linear(D, F.E), nn.Linear(D, D)
            self.u = nn.Linear(D, 1)
            self.key = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, F.E))
            if ANY:
                self.msk = nn.Parameter(torch.randn(2, D) * 0.02)  # a hidden, b hidden
            if SIGC:  # last, zero: a fork from a checkpoint without it starts as that checkpoint
                self.sigc = nn.Linear(1152, D)
                nn.init.zeros_(self.sigc.weight), nn.init.zeros_(self.sigc.bias)
            self.sv = None  # the scene vector for the next prep; None or missing rows (cfg's second half) are the dropped path

        def emb_any(self, two, st, qa, pe, fl):
            """cells (b, S, 2), state 0 hard / 1 hidden / 2 soft (qa (b, S, NT): a's lean, b hidden) -> input embeddings"""
            bi = torch.arange(len(two), device=two.device)[:, None]
            a, b_ = two[..., 0], two[..., 1]
            eb = torch.where((b_ == U)[..., None], self.spec[2], self.tb(pe[bi, b_.clamp(0, T.NT - 1)]))
            hard = self.ta(pe[bi, a.clamp(0, T.NT - 1)]) + eb
            soft = self.ta(torch.einsum("bsk,bkd->bsd", qa.to(pe.dtype), pe)) + self.msk[1]
            e = torch.where((st == 0)[..., None], hard, torch.where((st == 2)[..., None], soft, (self.msk[0] + self.msk[1]).to(hard.dtype)))
            return torch.where(fl[..., None], e, self.spec[1].to(e.dtype))

        def run_any(self, two, st, qa, fl, pre):
            """one bidirectional pass -> the final hidden states (b, S, D)"""
            from torch.utils.checkpoint import checkpoint
            c, pe, mkv, att, keys, on, par = pre
            z = self.emb_any(two, st, qa, pe, fl) + self.pos(fl) + par + c
            for blk, (mk, mv) in zip(self.blocks, mkv):
                z = checkpoint(blk, z, mk, mv, att, use_reentrant=False) if CKPT and self.training else blk(z, mk, mv, att)
            return z

        def forward_any(self, two, fl, pooled, words, pv, keep, geo, t4, yx):
            """a random subset hidden (rate ~ U(0, 1)); on half the rows, a random part of it shown soft, as the model's
            own prediction from the hidden pass, Gumbel-sharpened at tau ~ U(0.05, 1). Sets self.lmask: loss there."""
            pre = self.prep(pooled, words, pv, keep, geo, t4, yx)
            t, fl = two.flatten(1, 2), fl.flatten(1)
            b, S = t.shape[:2]
            g = None if self.training else torch.Generator(t.device).manual_seed(0)
            r = lambda *sh: torch.rand(*sh, device=t.device, generator=g)
            hid = r(b, S) < r(b, 1)
            soft = hid & (r(b, 1) < 0.5) & (r(b, S) < r(b, 1))
            mode, _, v = getattr(self, "mask", "").partition(":")  # MASKS' eval masks; "" is training's
            if mode == "rate":  # every row at one hide rate, none soft
                hid, soft = r(b, S) < float(v), torch.zeros_like(hid)
            elif mode == "soft":  # every cell hidden, a share of them soft at one tau; loss on the soft ones
                hid, soft = torch.ones_like(hid), r(b, S) < float(v.split(",")[0])
            elif mode == "lat" or self.training and ANY_LAT:
                order = lat_order()[0]
                rk = torch.empty(STRIDE * STRIDE, dtype=torch.long)
                rk[order] = torch.arange(STRIDE * STRIDE)
                yy, xx = torch.arange(S) // G2, torch.arange(S) % G2
                pre_ = rk[(yy % STRIDE) * STRIDE + xx % STRIDE].to(t.device)[None] < (
                    int(v) if mode else torch.randint(0, STRIDE * STRIDE + 1, (b, 1), device=t.device))
                sr = r(b, 1) < (0.0 if mode else 0.5)  # eval: the earlier offsets hard, as gibbs leaves them
                on = r(b, 1) < (1.0 if mode else ANY_LAT)
                hid, soft = torch.where(on, ~pre_ | sr, hid), torch.where(on, pre_ & sr, soft)
            st = hid.long()
            qa = torch.zeros(b, S, T.NT, device=t.device)
            if soft.any():
                with torch.no_grad():
                    z = self.run_any(t, st, qa, fl, pre)
                    la, _ = self.heads(z, pre[4], pre[5], pre[1], t[..., 0])
                    tau = torch.full((b, 1, 1), float(v.split(",")[1]), device=t.device) if mode == "soft" else 0.05 + 0.95 * r(b, 1, 1)
                    gum = -torch.log(-torch.log(r(b, S, T.NT).clamp(1e-9, 1 - 1e-9)))
                    qa = ((la.float().log_softmax(-1) + gum) / tau).softmax(-1)
                st = torch.where(soft, 2, st)
            self.lmask = ((soft if mode == "soft" else hid) & fl).view(b, -1)
            z = self.run_any(t, st, qa, fl, pre)
            return self.heads(z, pre[4], pre[5], pre[1], t[..., 0])

        def sample_any(self, fl, pooled, words, pv, keep, geo, t4, yx, temp=1.0, seed=0, init=None):
            """gibbs: a stride-STRIDE lattice pass coarse to fine, then SWEEPS sweeps of far-apart redraws with the temperature
            falling from 1.0 to temp; soft: ROUNDS rounds of every cell's a re-sharpened (tau 1 -> 0.05), then a committed,
            then b drawn on the lattice given every a. init (b, G2, G2, 2): gibbs starts from those cells, skipping the
            lattice pass - from real cells, the sweeps must leave the stats where they are"""
            g = torch.Generator(pv.device).manual_seed(seed)
            pre = self.prep(pooled, words, pv, keep, geo, t4, yx)
            fl = fl.flatten(1)
            b, S, dv = len(pv), G2 * G2, pv.device
            two = torch.stack([torch.zeros(b, S, dtype=torch.long, device=dv), torch.full((b, S), U, device=dv)], -1)
            st = torch.ones(b, S, dtype=torch.long, device=dv)
            qa = torch.zeros(b, S, T.NT, device=dv)
            draw = lambda lo, tt: torch.multinomial((lo.float() / tt).softmax(-1).flatten(0, -2), 1, generator=g).view(lo.shape[:-1])
            yy, xx = torch.arange(S, device=dv) // G2, torch.arange(S, device=dv) % G2
            order, lv, nb = lat_order()
            lattice = [((yy % STRIDE == k // STRIDE) & (xx % STRIDE == k % STRIDE)) for k in order]
            NT_, bi = T.NT, torch.arange(b, device=dv)[:, None]
            if KEEP4:
                y0, x0, nw = yx[:, :1], yx[:, 1:], G2 // 2 + 1
                blk = ((yy + y0 % 2) // 2) * nw + (xx + x0 % 2) // 2  # (b, S): each cell's 4 px block, counted from the crop's first
                P4 = t4[bi, (y0 + yy) // 2, (x0 + xx) // 2]
                ncell = torch.zeros(b, nw * nw, device=dv).scatter_add_(1, blk, fl.float())
                con4 = (ncell.gather(1, blk) == 4) & (P4 != L4.OUTT) & fl  # whole blocks with a parent, as raster's KEEP4
                P4 = P4.clamp(max=NT_ - 1)[..., None]
                o4 = torch.arange(NT_, device=dv)

            def kbias(sel):
                """KEEP4 in any order: slot o is allowed while the parent P, given every hard cell of the block outside sel
                and the block's unknown cells all P, still beats o's count plus one (ties to the lower slot)"""
                if not KEEP4:
                    return 0.0
                hm = ((st == 0) & fl & ~sel).float()
                oh = torch.nn.functional.one_hot(two[..., 0].clamp(max=NT_ - 1), NT_).float() * hm[..., None]
                cs = torch.zeros(b, nw * nw, NT_, device=dv).scatter_add_(1, blk[..., None].expand(-1, -1, NT_), oh).gather(1, blk[..., None].expand(-1, -1, NT_))
                m = cs.gather(-1, P4) + (3 - cs.sum(-1, keepdim=True))  # P's count if the block's other unknowns all went to P
                beat = lambda v, mm: (mm > v) | ((mm == v) & (P4 < o4))
                rest = (beat(cs, m) | (o4 == P4)).all(-1, keepdim=True)
                ok = torch.where(o4 == P4, (beat(cs, m + 1) | (o4 == P4)).all(-1, keepdim=True), beat(cs + 1, m) & rest)
                ok = ok | ~ok.any(-1, keepdim=True) | ~con4[..., None]  # no allowed slot (an earlier contradiction): no constraint
                return torch.where(ok, 0.0, -1e4)

            def step(sel, tt, what="ab"):
                z = self.run_any(two, st, qa, fl, pre)
                la, _ = self.heads(z, pre[4], pre[5], pre[1], two[..., 0])
                a = torch.where(sel, draw(la.float() + kbias(sel), tt), two[..., 0]) if "a" in what else two[..., 0]
                _, lb = self.heads(z, pre[4], pre[5], pre[1], a)
                bb = torch.where(sel, draw(lb, tt), two[..., 1])
                return torch.stack([a, bb], -1)

            if init is not None:
                two, st = init.flatten(1, 2).clone(), torch.where(fl, 0, st)
            if SAMPLER in ("softlat", "snap", "snapn"):
                groups = [torch.stack([s_ for s_, l_ in zip(lattice, lv) if l_ == L]).any(0) for L in range(nb + 1)]
                snap = SAMPLER in ("snap", "snapn")
                # snapn (owner, 2026-11-15): the threshold reads the noised lean, its noise drawn once per cell and kept, so
                # the argmax is a Gumbel-max sample of p and every cell commits as tau falls - plain snap can leave a
                # true tie at 50/50 for good; redrawn noise would snap a tied cell to a different value every pass
                u0 = torch.rand(b, S, T.NT, device=dv, generator=g).clamp(1e-9, 1 - 1e-9)
                extra = SNAP_EXTRA if snap else EXTRA
                n_, q4 = len(groups) + extra, (yy % 2) * 2 + xx % 2
                sn, ah, bh = torch.zeros(b, S, dtype=torch.bool, device=dv), two[..., 0].clone(), two[..., 1].clone()
                for r, grp in enumerate(groups + [torch.ones_like(groups[0])] * extra):
                    # snap: a snapped cell shows its value hard to the others, so it is re-read only in its own 2x2
                    # quarter's pass, shown soft to itself - a cell seeing its own hard value would copy it
                    ev = (grp[None] | ((st != 1) & (q4 == r % 4)[None] if snap else grp[None] | (st == 2))) & fl
                    vis = torch.where(sn & ~ev, 0, torch.where((st != 1) | ev, 2, 1))
                    vis = torch.where(ev & (st == 1), 1, vis)  # a cell's first read: hidden, not a lean it never had
                    z = self.run_any(torch.stack([ah, bh], -1), vis, qa, fl, pre)
                    la, _ = self.heads(z, pre[4], pre[5], pre[1], ah)
                    tau = TAU_END ** (r / max(1, n_ - 1))
                    u = u0 if SAMPLER == "snapn" else torch.rand(b, S, T.NT, device=dv, generator=g).clamp(1e-9, 1 - 1e-9)
                    lp = (la.float() / temp).log_softmax(-1)
                    qa = torch.where(ev[..., None], ((lp - torch.log(-torch.log(u))) / tau).softmax(-1), qa)
                    st = torch.where(ev, 2, st)
                    if snap:  # the threshold reads the model's own probability, not the noised lean; a snapped
                        # cell commits b too, drawn given a - training's hard cells always carry both
                        pm, am = (qa if SAMPLER == "snapn" else lp.exp()).max(-1)
                        sn = torch.where(ev, torch.where(sn, pm >= UNSNAP, pm >= SNAP), sn)
                        _, lb = self.heads(z, pre[4], pre[5], pre[1], am)
                        new = ev & sn
                        ah, bh = torch.where(new, am, ah), torch.where(new, draw(lb, temp), bh)
                st = torch.where(sn, 0, st)
                two = torch.stack([torch.where(sn, ah, two[..., 0]), torch.where(sn, bh, two[..., 1])], -1)
                self.snapped = (sn & fl).sum() / fl.sum()
            if SAMPLER in ("gibbs", "softlat", "snap", "snapn", "remask"):
                for k_, sel in enumerate(lattice) if init is None else ():
                    sel = sel[None] & fl
                    st = torch.where(sel, 1, st)
                    two, st = step(sel, LVL_T[lv[k_]] if LVL_T else temp), torch.where(sel, 0, st)
                q4 = (yy % 2) * 2 + xx % 2
                for r in range(REMASK_R if SAMPLER == "remask" else 0):
                    for q in range(4):
                        sel = (q4 == q)[None] & fl
                        st = torch.where(sel, 1, st)
                        z = self.run_any(two, st, qa, fl, pre)
                        la, _ = self.heads(z, pre[4], pre[5], pre[1], two[..., 0])
                        sc = (la.float() / temp).log_softmax(-1).gather(-1, two[..., :1].clamp(max=NT_ - 1))[..., 0]
                        sc = torch.where(sel, sc, float("inf"))
                        k = max(1, int(REMASK_FRAC * int(sel.sum(1).max())))
                        worst = torch.zeros_like(sel).scatter_(1, (-sc).topk(k, 1).indices, True) & sel
                        a = draw(la.float() + kbias(sel), temp)
                        _, lb = self.heads(z, pre[4], pre[5], pre[1], a)
                        two = torch.where(worst[..., None], torch.stack([a, draw(lb, temp)], -1), two)
                        st = torch.where(sel, 0, st)
                n = 0 if SAMPLER == "remask" else int(SWEEPS * len(lattice))
                for r in range(n):
                    k = int(torch.randint(len(lattice), (1,), generator=g, device=dv))
                    sel = lattice[k][None] & fl
                    tt = 1.0 + (temp - 1.0) * (r + 1) / n
                    st = torch.where(sel, 1, st)
                    two, st = step(sel, tt), torch.where(sel, 0, st)
            elif SAMPLER in ("conf", "eb"):
                kk = CONF_K if SAMPLER == "conf" else EB_MAX
                nf = fl.sum(1, keepdim=True)
                for r in range(kk + 4 * KEEP4):  # KEEP4's one commit a block a pass can leave up to 4 a block
                    hid = (st == 1) & fl
                    if not hid.any():
                        break
                    z = self.run_any(two, st, qa, fl, pre)
                    la, _ = self.heads(z, pre[4], pre[5], pre[1], two[..., 0])
                    a = draw(la.float() + kbias(hid), temp)
                    _, lb = self.heads(z, pre[4], pre[5], pre[1], a)
                    lp = (la.float() / temp).log_softmax(-1)
                    if SAMPLER == "conf":
                        gum = -torch.log(-torch.log(torch.rand(b, S, device=dv, generator=g).clamp(1e-9, 1 - 1e-9)))
                        sc = lp.gather(-1, a[..., None])[..., 0] + CONF_T * max(0, 1 - (r + 1) / kk) * gum
                        left = (torch.cos(torch.tensor(math.pi / 2 * min(r + 1, kk) / kk)) * nf).floor().long()  # hidden after this pass
                        nc = (hid.sum(1, keepdim=True) - left).clamp(min=1)
                        key = torch.where(hid, -sc, float("inf"))
                    else:
                        ent = -(lp.exp() * lp).sum(-1)
                        key = torch.where(hid, ent, float("inf"))
                        cum = key.sort(1).values.cumsum(1)
                        nc = (cum <= EB_BUDGET).sum(1, keepdim=True).clamp(min=1)
                        nc = torch.where(torch.tensor(r >= kk - 1, device=dv), hid.sum(1, keepdim=True), nc)
                    rank = key.argsort(1).argsort(1)
                    com = hid & (rank < nc)
                    if KEEP4:  # the per-cell rule assumes the block's other unknowns are still open: one commit a block a pass
                        rk = torch.where(com & con4, rank, S)
                        first = torch.full((b, nw * nw), S, device=dv).scatter_reduce(1, blk, rk, "amin").gather(1, blk)
                        com = com & (~con4 | (rank == first))
                    two = torch.where(com[..., None], torch.stack([a, draw(lb, temp)], -1), two)
                    st = torch.where(com, 0, st)
                self.passes = r + 1
            else:  # soft
                st = torch.where(fl, 2, st)
                qa = torch.full((b, S, T.NT), 1.0 / T.NT, device=dv)
                for r in range(ROUNDS):
                    z = self.run_any(two, st, qa, fl, pre)
                    la, _ = self.heads(z, pre[4], pre[5], pre[1], two[..., 0])
                    tau = 1.0 * (0.05 / 1.0) ** (r / max(1, ROUNDS - 1))
                    u = torch.rand(b, S, T.NT, device=dv, generator=g).clamp(1e-9, 1 - 1e-9)
                    qa = ((la.float() / temp).log_softmax(-1) - torch.log(-torch.log(u))) / tau
                    qa = qa.softmax(-1)
                a = qa.argmax(-1)
                two = torch.stack([a, two[..., 1]], -1)
                st = torch.where(fl, 2, st)
                qa = torch.nn.functional.one_hot(a, T.NT).float()  # a known, b hidden: the soft state at tau -> 0
                for sel in lattice:
                    sel = sel[None] & fl
                    two = step(sel, temp, "b")
                    st = torch.where(sel, 0, st)
            two = torch.where(fl[..., None], two, torch.stack([torch.zeros_like(two[..., 0]), torch.full_like(two[..., 1], U)], -1))
            return two.view(b, G2, G2, 2)

        def prep(self, pooled, words, pv, keep, geo, t4, yx):
            """-> bias, palette entries, cross k/v, mask, keys, present slots, each crop cell's parent feature (b, S, D)"""
            b = len(pv)
            bi = torch.arange(b, device=pv.device)
            fg = (geo[..., None] * 2 ** torch.arange(8, device=pv.device) * math.pi).flatten(1)
            c = self.txt(pooled.float()) * keep[:, None] + self.geo(torch.cat([fg.sin(), fg.cos()], 1))
            if SIGC:
                sv = pv.new_zeros(b, 1152, dtype=torch.float32)
                if self.sv is not None:
                    sv[:len(self.sv)] = self.sv.float()
                c = c + self.sigc(sv)
            pe = self.pal(pv) + self.pid.weight
            on = keep[:, None] > 0
            mem = torch.cat([self.null.expand(b, 1, D), self.words(words.to(pe.dtype)), pe], 1)
            att = torch.cat([on.new_ones(b, 1), (words.abs().amax(-1) > 0) & on, (pv[..., 0] > 0.5) & on], 1)[:, None, None]
            e4 = self.t4(pe[bi[:, None, None], t4.clamp(max=T.NT - 1)])
            e4 = torch.where((t4 == L4.OUTT)[..., None], self.spec[3].to(e4.dtype), e4)
            pm = self.par(e4.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            r = (yx[:, :1] + torch.arange(G2, device=pv.device)) // 2
            k = (yx[:, 1:] + torch.arange(G2, device=pv.device)) // 2
            par = pm[bi[:, None, None], r[:, :, None], k[:, None, :]].flatten(1, 2)
            return c[:, None], pe, [blk.mem(mem) for blk in self.blocks], att, self.key(pe), pv[..., 0] > 0.5, par

        def emb(self, prev, pe):
            """previous cells (b, S, 2) -> input embeddings: BOS for a = -1, outside for a = OUTT"""
            bi = torch.arange(len(prev), device=prev.device)[:, None]
            a, b_ = prev[..., 0], prev[..., 1]
            eb = torch.where((b_ == U)[..., None], self.spec[2], self.tb(pe[bi, b_.clamp(0, T.NT - 1)]))
            e = self.ta(pe[bi, a.clamp(0, T.NT - 1)]) + eb
            e = torch.where((a == -1)[..., None], self.spec[0], e)
            return torch.where((a == L4.OUTT)[..., None], self.spec[1], e)

        def pos(self, fl):
            return (self.row[:, None] + self.col[None]).flatten(0, 1) + self.flag[fl.long()]

        def heads(self, z, keys, on, pe, a):
            """-> a's logits (b, S, NT); b's given a (b, S, NT + 1), U last, a itself masked"""
            n = self.norm(z)
            la = torch.einsum("bse,bke->bsk", self.qa(n), keys).float() / math.sqrt(F.E)
            la = la.masked_fill(~on[:, None], -1e4)
            bi = torch.arange(len(a), device=a.device)[:, None]
            h = n + self.ain(pe[bi, a.clamp(0, T.NT - 1)])
            lb = torch.einsum("bse,bke->bsk", self.qb(h), keys).float() / math.sqrt(F.E)
            lb = lb.masked_fill(~on[:, None] | (torch.arange(T.NT, device=a.device) == a[..., None]), -1e4)
            return la, torch.cat([lb, self.u(h).float()], -1)

        def forward(self, two, fl, pooled, words, pv, keep, geo, t4, yx):
            if ANY:
                return self.forward_any(two, fl, pooled, words, pv, keep, geo, t4, yx)
            """teacher-forced: two (b, G2, G2, 2), fl (b, G2, G2) -> a's and b's logits for every cell"""
            from torch.utils.checkpoint import checkpoint
            c, pe, mkv, att, keys, on, par = self.prep(pooled, words, pv, keep, geo, t4, yx)
            t = two.flatten(1, 2)
            prev = torch.cat([torch.stack([t.new_full((len(t), 1), -1), t.new_full((len(t), 1), U)], -1), t[:, :-1]], 1)
            prev = torch.where(torch.cat([fl.new_ones(len(t), 1), fl.flatten(1)[:, :-1]], 1)[..., None], prev,
                               torch.stack([torch.full_like(prev[..., 0], L4.OUTT), prev[..., 1]], -1))
            prev[:, 0, 0] = -1
            z = self.emb(prev, pe) + self.pos(fl.flatten(1)) + par + c
            for blk, (mk, mv) in zip(self.blocks, mkv):
                z = checkpoint(blk, z, mk, mv, att, use_reentrant=False) if CKPT and self.training else blk(z, mk, mv, att)
            return self.heads(z, keys, on, pe, t[..., 0])

        @torch.no_grad()
        def sample(self, fl, pooled, words, pv, keep, geo, t4, yx, temp=1.0, seed=0, cfg=1.0, init=None):
            """cell by cell with a KV cache, a then b; cells outside the scene come out (0, U), as `two` gives them"""
            if ANY:
                return self.sample_any(fl, pooled, words, pv, keep, geo, t4, yx, temp, seed, init)
            b, S = len(pv), G2 * G2
            g = torch.Generator(pv.device).manual_seed(seed)
            if cfg != 1.0:
                fl, pooled, words, pv, geo, t4, yx = (torch.cat([v, v]) for v in (fl, pooled, words, pv, geo, t4, yx))
                keep = torch.cat([keep, torch.zeros_like(keep)])
            c, pe, mkv, att, keys, on, par = self.prep(pooled, words, pv, keep, geo, t4, yx)
            ps, fl = self.pos(fl.flatten(1)) + par, fl.flatten(1)
            dt = c.dtype if not torch.is_autocast_enabled() else torch.bfloat16
            caches = [(c.new_zeros(len(pv), H, S, D // H, dtype=dt), c.new_zeros(len(pv), H, S, D // H, dtype=dt)) for _ in self.blocks]
            prev = torch.stack([torch.full((len(pv), 1), -1, device=pv.device), torch.full((len(pv), 1), U, device=pv.device)], -1)
            out = []
            mix = lambda lo: lo if cfg == 1.0 else lo[b:] + cfg * (lo[:b] - lo[b:])
            dup = lambda t: t if cfg == 1.0 else torch.cat([t, t])
            draw = lambda lo, bias=0: torch.multinomial((mix(lo) / temp + bias).softmax(-1), 1, generator=g)
            if KEEP4:
                dv, bi, R, NT = pv.device, torch.arange(b, device=pv.device), torch.arange(G2, device=pv.device), T.NT
                y0, x0, f2 = yx[:b, :1], yx[:b, 1:], fl[:b].view(b, G2, G2)
                pr, pc = (y0 + R) % 2, (x0 + R) % 2  # (b, G2): a cell's row and column inside its block
                P = t4[:b][bi[:, None, None], ((y0 + R) // 2)[:, :, None], ((x0 + R) // 2)[:, None, :]]
                fp = torch.nn.functional.pad(f2, (1, 1, 1, 1))
                at = lambda dr, dc: fp[bi[:, None, None], (R[None, :, None] + dr + 1).clamp(0, G2 + 1), (R[None, None, :] + dc + 1).clamp(0, G2 + 1)]
                pc_ = pc[:, None, :]
                rem = ((pc_ == 0) * at(0, 1) + (pr[:, :, None] == 0) * (at(1, -pc_) + at(1, 1 - pc_))).flatten(1)  # later inside cells of the block
                inb = lambda q: (R - q >= 0) & (R - q + 1 < G2)
                con = (inb(pr)[:, :, None] & inb(pc)[:, None, :] & (P != L4.OUTT) & f2).flatten(1)  # whole blocks with a parent
                rb, cb = ((R + y0 % 2) // 2)[:, :, None].expand(-1, -1, G2).flatten(1), ((R + x0 % 2) // 2)[:, None, :].expand(-1, G2, -1).flatten(1)
                P, cnt, eye, o = P.flatten(1).clamp(max=NT - 1), torch.zeros(b, G2 // 2 + 1, G2 // 2 + 1, NT, device=dv), torch.eye(NT, device=dv), torch.arange(NT, device=dv)
            for i in range(S):
                z = self.emb(prev, pe) + ps[:, i:i + 1] + c
                for blk, (mk, mv), ca in zip(self.blocks, mkv, caches):
                    z = blk(z, mk, mv, att, ca, i)
                la, _ = self.heads(z, keys, on, pe, torch.zeros(len(pv), 1, dtype=torch.long, device=pv.device))
                bias = 0
                if KEEP4:
                    cs, p = cnt[bi, rb[:, i], cb[:, i]][:, None, :] + eye, P[:, i, None, None]  # (b, slot drawn, slot o) counts
                    fP = cs.gather(2, p.expand(-1, NT, 1)) + rem[:, i, None, None]
                    ok = ((fP > cs) | ((fP == cs) & (p < o)) | (o == p)).all(-1)
                    bias = torch.where(~ok & con[:, i, None], -1e4, 0.0)
                a = draw(la[:, 0], bias)
                _, lb = self.heads(z, keys, on, pe, dup(a))
                b_ = draw(lb[:, 0])
                inn = fl[:b, i:i + 1]
                if KEEP4:
                    cnt[bi, rb[:, i], cb[:, i], a[:b, 0]] += inn[:, 0].float()
                cell = torch.stack([torch.where(inn, a, 0), torch.where(inn, b_, U)], -1)
                out.append(cell)
                prev = dup(torch.stack([torch.where(inn, a, L4.OUTT), cell[..., 1]], -1))
            return torch.cat(out, 1).view(b, G2, G2, 2)
    return M()


def crops(ins2, r, centre=False):
    """(n, L, L) inside 2 px cells, top-left anchored -> (n, 2) each crop's top-left: random, or the bench's centre"""
    h, w = ins2[:, :, 0].sum(1), ins2[:, 0, :].sum(1)
    if centre:
        return np.stack([(h - G2) // 2, (w - G2) // 2], 1).clip(0)
    return np.stack([r.integers(0, np.maximum(h - G2, 0) + 1), r.integers(0, np.maximum(w - G2, 0) + 1)], 1)


def cut(x, yx):
    import torch
    return torch.stack([x[j, y:y + G2, k:k + G2] for j, (y, k) in enumerate(yx.tolist())])


def hop(b, cells, i, seed=None):
    """drawn 2 px cells (n, G2, G2, 2) -> G9's last hop -> finished images; i is the batch's start, seed defaults to it"""
    out = N.sample(b["hop"], cells, b["e"][i:i + len(cells)], b["pal"][i:i + len(cells)], i if seed is None else seed, 0.9, 1)[..., 0]
    return out.cpu().numpy().astype(np.uint8)


def bench(dev):
    """the bench as L2 reads it: real 4 px maps, centre crops, the real 2 px cells; and the cached text encoder"""
    import torch
    text = F.Text(dev)
    b = F.setup(dev, text)
    from probes import structure
    b["real_f"] = np.stack([structure.feats(np.asarray(v.convert("RGBA") if hasattr(v, "convert") else v)[..., :3]) for v in b["real"]])
    two_r = F.decode(b["x1"], b["pv"])
    b["t4"], b["f4"] = L4.blocks4(two_r, b["ins"])
    b["yx"] = torch.from_numpy(crops(b["ins"].cpu().numpy(), None, True)).to(dev)
    b["fl2"], b["two"] = cut(b["ins"], b["yx"]), cut(two_r, b["yx"])
    b["geo2"] = torch.cat([b["geo"], b["yx"] / F.L], 1)
    tx = F.Cached(dev)
    del text.m
    torch.cuda.empty_cache()
    return b, tx


def train():
    import torch
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    from pad.gen.captions import compose
    # DATA2 (l4_data2.py's 2.55M scenes): a detail stage learns from every window, and v1 gave it about one per scene
    maps, n1, ids, TASTE, PARTS, PV, tr2 = L4.load(dev)
    n_ev = max(n1 // 100, 64)
    perm = np.random.default_rng(0).permutation(n1)
    ev, tr = perm[:n_ev], perm[n_ev:]  # G10's split
    rng = np.random.default_rng(0)

    def batch(idx, r, flip=True):
        tk, ins, geo = F.canvas([maps[i] for i in idx], r, flip)
        ins2 = ins[:, ::2, ::2]
        yx = crops(ins2, r)
        tk, ins2 = torch.from_numpy(tk).to(dev), torch.from_numpy(np.ascontiguousarray(ins2)).to(dev)
        two = N.two(tk, 2)
        t4, _ = L4.blocks4(two, ins2)
        geo = np.concatenate([geo, TASTE[idx, None], yx / F.L], 1).astype(np.float32)
        yx = torch.from_numpy(yx).to(dev)
        return cut(two, yx), cut(ins2, yx), torch.from_numpy(geo).to(dev), t4, yx

    b, tx = bench(dev)
    layouts = {"real4": b["t4"]}
    if os.environ.get("L4CK"):  # L4's drawn layouts, drawn once: the whole chain from the caption
        l4 = L4.net().to(dev).eval()
        l4.load_state_dict(torch.load(os.environ["L4CK"], map_location=dev)["ema"])
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            layouts["l4"] = torch.cat([l4.sample(b["f4"][i:i + 32], b["pooled"][i:i + 32], b["words"][i:i + 32], b["pv"][i:i + 32],
                                                 torch.ones(len(b["pv"][i:i + 32]), device=dev), b["geo"][i:i + 32], 1.0, i, 3.0)
                                       for i in range(0, len(b["pv"]), 32)])
        del l4
        torch.cuda.empty_cache()
    print("real hop: the bench's own 2 px cells through G9 only", flush=True)
    SVA = {None: None}
    if SIGC:
        import json
        SIG = torch.from_numpy(np.load(f"{L4.DATA2}/sig.npy"))  # 5.9 GB of host RAM
        # A scene trains on a neighbour's vector, never its own (scratchpad/l2_nb.py): its own names the exact image,
        # which no deployed draw has, so a model trained on it learns to copy, and the "own" arm reads the answer back.
        # Neighbours at cos >= 0.95 are copies or recolours and are skipped.
        NB, NBOK = np.load(f"{L4.DATA2}/nb16.npy"), np.load(f"{L4.DATA2}/nbcos16.npy") < 0.95
        BSV = torch.nn.functional.normalize(torch.from_numpy(b["suite"].S).float(), dim=1).to(dev)
        # "ret" is the fair arm: what L4 and a deployed draw are given, the stored scene nearest the caption. "own" is the
        # bench real's own vector, which reads the answer back; "zero" is the dropped path.
        RET, _ = L4.retrieve(b["pooled"].float(), BSV, SIG, torch.from_numpy(np.isin(ids, json.load(open(F.G.BENCH_IDS)))), dev)
        SVA = {"ret": RET, "own": BSV, "zero": None}
    ARMS = os.environ.get("SIGC_ARMS", "ret").split(",") if SIGC else [None]

    ne = 512
    r1 = np.random.default_rng(1)
    ev_b = [batch(ev[i:i + 64], r1, False) for i in range(0, ne, 64)]
    ev_c = [tx.enc([F.full(PARTS[j]) for j in ev[i:i + 64]]) for i in range(0, ne, 64)]
    ev_s = [tx.enc([F.full(PARTS[j]) for j in np.roll(ev[:ne], 1)[i:i + 64]]) for i in range(0, ne, 64)]

    m = net().to(dev)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, {len(tr)} train, batch {BATCH}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(EMA))
    ck = torch.load(os.environ["RESUME"], map_location="cpu") if os.environ.get("RESUME") else {}
    if SIGC and ck and "sigc.weight" not in ck["ema"]:  # fork: the trunk keeps its Adam state, the new layer joins after
        main = [p for n_, p in m.named_parameters() if not n_.startswith("sigc.")]
        opt = torch.optim.AdamW(main, 3e-4, betas=(0.9, 0.95), weight_decay=0.05)
        print("SIGC fork:", m.load_state_dict(ck["m"], strict=False), ema.module.load_state_dict(ck["ema"], strict=False), flush=True)
        opt.load_state_dict(ck["opt"])
        opt.add_param_group({"params": list(m.sigc.parameters())})
        ck = {k: ck[k] for k in ("step", "t") if k in ck}
    elif ck and ANY and not ck.get("any"):  # warm start from the raster model: same weights, a fresh optimiser and clock
        print("ANY warm start:", m.load_state_dict(ck["ema"], strict=False), flush=True)
        ema.module.load_state_dict(ck["ema"], strict=False)
        ck = {}
    elif ck:
        m.load_state_dict(ck["m"]), ema.module.load_state_dict(ck["ema"]), opt.load_state_dict(ck["opt"])
    step, t_train, best = ck.get("step", 0), ck.get("t", 0.0), ck.get("best", 1e9)

    def ce(net_, two, fl, cond, idx, geo, t4, yx, keep, nosv=False):
        if SIGC:
            # a random usable neighbour in training, the nearest usable one in eval. A row whose 16 are all copies (24% of
            # the corpus, 4.5% of v1, 25.6% of v2) gets no vector: its own, or a copy's, is the answer read back
            ok = NBOK[idx]
            j = NB[idx, np.argmax(ok * (np.random.rand(*ok.shape) if net_.training else 1), 1)]
            sv = None if nosv else SIG[j].to(dev).float() * torch.from_numpy(ok.any(1)).to(dev)[:, None]
            net_.sv = sv * (torch.rand(len(sv), 1, device=dev) > 0.1) if sv is not None and net_.training else sv
        with torch.autocast("cuda", torch.bfloat16):
            la, lb = net_(two, fl, *cond, PV[idx].float(), keep, geo, t4, yx)
        f = fl.flatten(1) & (net_.lmask if ANY else True)
        t = two.flatten(1, 2)
        if ANY_W and net_.training:  # each row's mean over its hidden cells; eval stays a mean over cells, comparable across runs
            w = f / f.sum(1, keepdim=True).clamp(min=G2 * G2 // STRIDE ** 2)
            xe = lambda lo, y: (torch.nn.functional.cross_entropy(lo.flatten(0, 1).float(), y.flatten(), reduction="none") * w.flatten()).sum() / f.any(1).sum().clamp(min=1)
            ca = xe(la, t[..., 0].clamp(max=la.shape[-1] - 1))
            return ca + xe(lb, t[..., 1].clamp(max=lb.shape[-1] - 1)), ca
        ca = torch.nn.functional.cross_entropy(la[f], t[..., 0][f])
        return ca + torch.nn.functional.cross_entropy(lb[f], t[..., 1][f]), ca

    n_evals = 0  # read by evaluate's arm choice, also on the EVAL_SEEDS path
    seed_off = [0]  # EVAL_SEEDS redraws one checkpoint on other seeds: the spread of the suite between draw sets

    def evaluate(net_, tag, l4=True):
        net_.eval()
        with torch.no_grad():
            one = torch.ones(64, device=dev)
            run = lambda cs: np.mean([[float(v) for v in ce(net_, ev_b[k][0], ev_b[k][1], cs[k], ev[k * 64:(k + 1) * 64], *ev_b[k][2:], one)]
                                      for k in range(len(ev_b))], 0)
            lc, ls = run(ev_c), run(ev_s)
            print(f"held-out {tag} ce {lc[0]:.4f} (a {lc[1]:.4f}), shuffled caption {ls[0]:.4f}", flush=True)
            if SIGC:
                lz = np.mean([float(ce(net_, ev_b[k][0], ev_b[k][1], ev_c[k], ev[k * 64:(k + 1) * 64], *ev_b[k][2:], one, True)[0])
                              for k in range(len(ev_b))])
                print(f"held-out {tag} without the vector {lz:.4f} ({100 * (lz / lc[0] - 1):+.2f}%)", flush=True)
            sa = None
            arms = ARMS if n_evals <= 1 else ARMS[:1]  # the other arms once: the eval budget stays at 10%
            for (name, t4), arm in ((lt, a_) for lt in (layouts.items() if tag == "ema" else ()) for a_ in arms):
                if name == "l4" and not l4:
                    continue  # raw weights: loss only, a draw set is 217 s
                t0, ims = time.time(), []
                for i in range(0, len(b["ins"]), 32):
                    s = slice(i, i + 32)
                    net_.sv = SVA[arm][s] if SVA[arm] is not None else None
                    with torch.autocast("cuda", torch.bfloat16):
                        cells = net_.sample(b["fl2"][s], b["pooled"][s], b["words"][s], b["pv"][s], torch.ones(len(b["pv"][s]), device=dev),
                                            b["geo2"][s], t4[s], b["yx"][s], TEMP, i + seed_off[0])
                    ims += [T.fill(t_, o_) for t_, o_ in zip(hop(b, cells, i, i + seed_off[0]), b["own"][s])]
                ts = time.time() - t0
                s_ = b["suite"].cheap(ims)[0]
                s_["struct_auc"] = F.struct_auc(ims, b["real_f"])
                sa = s_["struct_auc"] if sa is None else sa
                print(f"suite {tag} {name}{'' if arm is None else ' ' + arm} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s_.items())
                      + f"  draw {ts:.0f} s", flush=True)
        net_.train()
        return sa  # on the real 4 px map: this stage's own score

    def draws():
        pool = L4.mix(tr, tr2, PARTS, n1)
        while True:
            i_ = rng.choice(pool, BATCH) if pool is not None else np.concatenate([rng.choice(tr, BATCH // 2), rng.choice(tr2, BATCH - BATCH // 2)]) if L4.DATA2 else rng.choice(tr, BATCH)
            yield i_, [[c for c in compose(PARTS[i], rng).split("\n\n") if c] if i < len(PARTS) else ["pixel art"] for i in i_]  # keep 0 hides it

    from pad import util
    conds = util.tmap(lambda d: (d[0], tx.enc(d[1])), draws(), workers=2, ahead=2)
    if os.environ.get("EVAL0") == "1":
        with torch.no_grad():  # the ceiling: the bench's own 2 px cells, G9 only
            ims = [T.fill(t_, o_) for i in range(0, len(b["ins"]), 32) for t_, o_ in zip(hop(b, b["two"][i:i + 32], i), b["own"][i:i + 32])]
            s_ = b["suite"].cheap(ims)[0]
            s_["struct_auc"] = F.struct_auc(ims, b["real_f"])
            print("suite real2 " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s_.items()), flush=True)
    if os.environ.get("MASKS"):
        net_ = ema.module.eval()
        with torch.no_grad():
            for mk in os.environ["MASKS"].split():
                net_.mask = mk
                v = np.array([[float(x) for x in ce(net_, ev_b[k][0], ev_b[k][1], ev_c[k], ev[k * 64:(k + 1) * 64], *ev_b[k][2:],
                                                    torch.ones(64, device=dev))] for k in range(len(ev_b))])
                print(f"mask {mk:14s} ce {v[:, 0].mean():.4f}  a {v[:, 1].mean():.4f} +- {v[:, 1].std() / len(v) ** 0.5:.4f}", flush=True)
        return
    if os.environ.get("EVAL_SEEDS"):
        for seed_off[0] in map(int, os.environ["EVAL_SEEDS"].split(",")):
            print(f"== seed offset {seed_off[0]}", flush=True)
            evaluate(ema.module, "ema", False)
        return
    last_save = last_eval = t_train
    n_evals = 0
    t0 = time.time()
    while t_train < TRAIN_S:
        idx, cond = next(conds)
        two, fl, geo, t4, yx = batch(idx, rng)
        for gp in opt.param_groups:
            gp["lr"] = 3e-4 * min(1, (step + 1) / 1000)
        keep = (torch.rand(BATCH, device=dev) > 0.1).float() * torch.from_numpy(idx < len(PARTS)).to(dev)
        l, la = ce(m, two, fl, cond, idx, geo, t4, yx, keep)
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        ema.update_parameters(m)
        step += 1
        if step % 50:
            continue
        torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % 200 == 0:
            print(f"step {step} train {t_train / 60:.1f} min ce {float(l):.4f} (a {float(la):.4f}) mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        t0 = time.time()
        # A queue stops the run by touching OUT/stop: save now, skip the eval, exit. Stopping on a guessed log line
        # once killed L2 mid-eval and lost 30 min of train time; a checkpoint every 10 min bounds any other kill.
        stop = os.path.exists(f"{OUT}/stop")
        due = t_train - last_eval >= (600 if last_eval == 0 else EVAL_S) or t_train >= TRAIN_S
        if stop or due or t_train - last_save >= 600:
            last_save = t_train
            if due and not stop:
                last_eval = t_train
                evaluate(m, "raw")
                n_evals += 1
                e = evaluate(ema.module, "ema", n_evals % 2 == 1)
                best = min(best, e)
            ck = {"m": m.state_dict(), "ema": ema.module.state_dict(), "opt": opt.state_dict(), "step": step, "t": t_train, "best": best, "any": ANY}
            torch.save(ck, f"{OUT}/last.tmp")
            os.replace(f"{OUT}/last.tmp", f"{OUT}/last.pt")  # a kill mid-write leaves the old last.pt whole
            if due and not stop and e == best:
                torch.save(ck, f"{OUT}/best.pt")
            print(f"save step {step} (best struct {best:.4f}){' eval' if due and not stop else ''}", flush=True)
            if stop:
                os.remove(f"{OUT}/stop")
                break
            torch.cuda.empty_cache()
            t0 = time.time()
    print("train done", flush=True)


def check():
    """CPU, synthetic: the cached sampler's a and b logits equal the teacher-forced ones, b is never a, absent slots
    are never drawn, outside cells come out (0, U), gradients reach everything"""
    import torch
    global D, DEPTH, G2, CKPT
    torch.manual_seed(0)
    D, DEPTH, G2, CKPT = 48, 2, 8, False
    b_ = 3
    pv = torch.rand(b_, T.NT, 4)
    pv[..., 0] = (pv[..., 0] > 0.3).float()
    pv[:, 0, 0] = 1
    t4 = torch.randint(0, T.NT, (b_, 6, 6))
    t4[:, -1] = L4.OUTT
    yx = torch.tensor([[0, 0], [1, 3], [3, 2]])
    fl = torch.ones(b_, G2, G2, dtype=torch.bool)
    fl[0, 7, 5:] = False
    m = net().eval()
    args = (torch.randn(b_, 1152), torch.randn(b_, 64, 1152), pv, torch.ones(b_), torch.rand(b_, 7), t4, yx)
    if SIGC:  # a live vector: the zero init would hide a wrong path, and cfg's doubled batch must pad it
        torch.nn.init.normal_(m.sigc.weight, std=0.02)
        m.sv = torch.randn(b_, 1152)
    for cfg in (1.0, 3.0):
        c = m.sample(fl, *args, seed=1, cfg=cfg)
        a, bb = c[..., 0], c[..., 1]
        ok = lambda s: pv[..., 0].gather(1, s.clamp(max=T.NT - 1).flatten(1)).view_as(s)[fl].min() > 0
        assert ok(a) and (bb[fl] != a[fl]).all() and ok(torch.where(bb == U, a, bb)), cfg
        assert (a[~fl] == 0).all() and (bb[~fl] == U).all()
    c = m.sample(fl, *args, seed=1)
    la, lb = m(c, fl, *args)  # teacher-forced on the drawn cells must give the logits the sampler drew from
    cc, pe, mkv, att, keys, on, par = m.prep(*args)
    ps = m.pos(fl.flatten(1)) + par
    caches = [(torch.zeros(b_, H, G2 * G2, D // H), torch.zeros(b_, H, G2 * G2, D // H)) for _ in m.blocks]
    prev, ia, ib = torch.stack([torch.full((b_, 1), -1), torch.full((b_, 1), U)], -1), [], []
    t = c.flatten(1, 2)
    for i in range(G2 * G2):
        z = m.emb(prev, pe) + ps[:, i:i + 1] + cc
        for blk, (mk, mv), ca in zip(m.blocks, mkv, caches):
            z = blk(z, mk, mv, att, ca, i)
        x, y = m.heads(z, keys, on, pe, t[:, i:i + 1, 0])
        ia.append(x), ib.append(y)
        cur = t[:, i:i + 1]
        prev = torch.where(fl.flatten(1)[:, i:i + 1, None], cur, torch.stack([torch.full_like(cur[..., 0], L4.OUTT), cur[..., 1]], -1))
    f = fl.flatten(1)
    assert torch.allclose(torch.cat(ia, 1)[f], la[f], atol=1e-4) and torch.allclose(torch.cat(ib, 1)[f], lb[f], atol=1e-4)
    m.train()
    la, lb = m(c, fl, *args)
    (torch.nn.functional.cross_entropy(la[f], t[..., 0][f]) + torch.nn.functional.cross_entropy(lb[f], t[..., 1][f])).backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or not p.grad.abs().sum()]
    assert set(dead) <= {"spec"}, dead
    y = crops(np.ones((2, 128, 128), bool), None, True)
    y2 = crops(np.pad(np.ones((1, 4, 90), bool), ((0, 0), (0, 124), (0, 38))), None, True)
    assert (y == (128 - G2) // 2).all() and (y2 == [[0, (90 - G2) // 2]]).all(), (y, y2)
    print("check ok: cached a, b logits equal teacher forcing, b never a, outside (0, U), crops centred as the bench's")


if __name__ == "__main__":
    {"train": train, "check": check}[sys.argv[1]]()
