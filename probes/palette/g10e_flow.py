# G10e (2026-11-12, owner: "build the fixes"): G10d (G10c + the palette-probability head, below) with the weak points
# found by reading it end to end (coarse-to-fine.md, G10e):
#  * a pointer head: a slot is "the n-th commonest hue at this lightness", one token's hue has resultant length 0.36
#    across scenes, so a fixed out layer scoring slot k asks the trunk to look up where this scene keeps its green.
#    Each cell's query is dotted with its scene's palette entries (the same embedding cross-attention reads);
#  * a 2-layer conv over the unpatchified cells: one Linear wrote each 4x4 patch alone, and both sheets show its grid;
#  * self-conditioning (Bit Diffusion, CDCD): half the steps feed a no-grad first pass's E[x1] back as input, and the
#    sampler feeds each step's - a step otherwise starts its guess from noise again;
#  * the window's place in its scene and the scene's size (SDXL's crop conditioning): 42% of scenes are over 256, a
#    random 256 window of them was trained under the whole scene's caption with no say which part it was;
#  * 146k scenes at taste >= 3.0 (g10e_data.py), not 51k at >= 4.0, with the taste score a condition and the bench
#    drawn at each row's own: more scenes, the score keeps the good ones' look addressable.
# WARM=<G10c/G10d .pt> loads every weight whose shape fits; the input layer's new self-condition columns start at zero.
#   g10e_flow.py train | bench [cfg ...] | check
# --- G10c's header, still true of the rest:
# G10c (2026-11-12, owner: "fresh G10c, all four"): G10b with the four structural faults found by reading it against
# DiT's recipe (coarse-to-fine.md). G10b learned local statistics (stat_gap 1.14 -> 0.41) and no layout (FD32 60.9 ->
# 46.2 in 130 min) and still no caption (shuffled-caption gap 0.0005 of the loss):
#  * noise schedule shifted toward noise (SD3's shift 3): a flat 128x128 canvas keeps its layout visible through most
#    of the noise, so a 16x16-cell block reads it from t ~0.06, where logit-normal sampling put 0.3% of the steps;
#    the shift puts 4.8% there, and the sampler's grid follows it;
#  * padding masked: captions are median 10 SigLIP tokens (p90 16) padded to 64, and absent palette slots were zeros
#    that still took attention; a learned null token is the one key a dropped condition attends to;
#  * adaLN-Zero blocks (DiT): the noise level and pooled caption modulate every block, where G10b added them once at
#    the input (DiT's ablation: FID 43 adaLN-Zero, 54 cross-attention, 70 in-context);
#  * REPA (Yu et al. 2024, 17.5x faster to DiT's FID): block 3's tokens, through an MLP, aligned by cosine to
#    DINOv3 ViT-B/16's patch features of the clean canvas, lambda 0.5. Not DINOv2-S, the suite's judge, so the
#    model is not trained into the feature space that grades it; v3-B/16 reads the 256 canvas as 16x16 patches
#    with no resize, and 2x2-pooled G10c tokens are the same grid. Weighted to the noisy half of t (see loss).
#  * the whole caption (owner, 2026-11-12): G10b read only qwen3-vl's title, one sentence. Now pad.gen.captions' parts,
#    Iris's: title, view/colour line, florence2 where it agrees with the title (split in two, 494 chars median past
#    SigLIP's 64 tokens), the noun head's tags, the author's title, each dropped per visit at Iris's KEEP rates.
#    Every part raised retrieval of its own image (§ 14kp). Each part is its own 64-token SigLIP window, as SigLIP
#    was trained (max_length padding, pooled off the last position), and the net cross-attends to all of them.
# EMA, constant LR and the checkpoint shape are G10b's continuation recipe.
# G10d = HEAD=1 EMA=0.999 BATCH=24 G10_OUT=scratchpad/g10d (TODO 196; batch 32 peaked 11.5 GB beside the suite): the out layer gives each cell logits over its scene's
# palette slots for a and (slots + U) for b, trained by cross-entropy; the velocity is (E[x1] - x) / (1 - t), so the
# flow never has an MSE mean to snap, and on the last step (t > 0.9) E[x1] is the argmax's own colour. G10c's
# in-between tones were +35% over the reals' at cfg 2 and `soft` topped every SDEdit row's stat gap.
# EMA 0.999 (a ~700-step half-life): 0.9999 was still 7% init at G10c's end and its evals read 5-10 FD32 worse.
import math, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g2_index as G
import g9_tree as N
import tok as T
from pad.gen.colour import from_oklab
OUT = os.environ.get("G10_OUT", "scratchpad/g10e")
SRC = os.environ.get("SRC", "scratchpad/g10e")  # data.pkl (with pref), pals.npy
D, DEPTH, P, C = int(os.environ.get("D", "384")), int(os.environ.get("DEPTH", "8")), 4, 256
TRAIN_S, SAVE_S, BATCH, L = float(os.environ.get("TRAIN_S", "10800")), 1800, int(os.environ.get("BATCH", "24")), C // 2
SHIFT, REPA, REPA_AT, SEGS = 3.0, 0.5, 3, 7  # SEGS: caption windows of 64 tokens
HEAD, EMA = True, float(os.environ.get("EMA", "0.999"))
# TMIX of the steps take t uniform on [0, 1] (review 2026-11-12): shift 3 puts 0.64% of steps above t 0.8, where the
# sampler's last 3 steps place single pixels; EMA2 is a second, slower average (EDM2's post-hoc pair) kept on the CPU
TMIX, EMA2 = float(os.environ.get("TMIX", "0")), float(os.environ.get("EMA2", "0"))
# LIK adds log p(x_t | slot) to the logits, so the net learns only the context's share (G10f, t-bins 2026-11-12: above
# t 0.95 G10e's EMA was 17% wrong where snapping its own input was 9% - x-prediction has no x_t + (1-t)v identity path)
LIK = os.environ.get("LIK") == "1"
# Review 2026-11-12: SigLIP's 411M text tower was ~a third of each step, re-encoding 3.08 fixed caption windows a sample
# padded to 64 tokens (34% used); TCACHE=1 reads them from `cache`'s file. TREAD (training only) routes a random share
# of the trunk's tokens around blocks R0..R1-1, after REPA's block so its features stay whole
TCACHE, TREAD, R0 = os.environ.get("TCACHE") == "1", float(os.environ.get("TREAD", "0")), 3
# REG (Wu et al. 2025, representation entanglement): DINOv3's CLS of the clean window rides as one more token, noised
# at the image's t and denoised with it, so the draw settles the scene's global content alongside its first cells
# (G10f's FD32 held at ~40 for two evals while held-out CE fell: layout, review 2026-11-12 point 1). REGW is REG's beta
# (Tab. 3: 0.03 best of 0.01-0.10 on SiT-B/2), though theirs weighs a velocity MSE against a velocity MSE and ours an
# E[x1] MSE against G10's CE, so the ratio carries over only roughly.
REG, REGW = os.environ.get("REG") == "1", float(os.environ.get("REGW", "0.03"))
# the layout-finish eval: each bench real noised to this t (0 noise, 1 data) and drawn from there - its layout given,
# the model only finishes it. It is scored against the same reals it was given, so it is a ceiling, not a full draw
FT0 = float(os.environ.get("FT0", "0.5"))
# the sampler steps toward a draw from the posterior above this t, not toward its mean: a mean of b's colours is never
# a's, so an unsure cell drifts to "b differs" and the last step calls it mixed (2 px mixed 0.42-0.47 drawn against
# 0.34 real, while from real x_t the head calls mixed/uniform 100% right from t 0.8). 2 = off, the ODE as trained.
PSAMPLE = float(os.environ.get("PSAMPLE", "2"))
# CONF=1: MaskGIT's confident-first commit (Chang et al. 2022) in the flow. Each step samples every open cell from its
# posterior and fixes the surest ones for good, a cosine share of the scene by step, so later cells are drawn reading
# neighbours that are already one palette colour (G10h: 3x the lone a colours and 5x the b colours no neighbour has).
CONF = os.environ.get("CONF") == "1"
# CTEMP: CONF's commit draw temperature. G10i at 1: 73% of its excess lone cells sit within 2 L-ranks of a neighbour's
# colour (real lone cells are mostly far: outlines, details), so a cell rolls the next ramp shade by chance.
CTEMP = float(os.environ.get("CTEMP", "1"))
# BCOND=1: b's logits read the cell's a (teacher-forced in training, the drawn a when sampling). With p(a) p(b) apart,
# a cell torn between two shades also spreads b over them, and masking the drawn a scatters b onto colours no
# neighbour has (G10i: b-new 0.31-0.34 against the reals' 0.07, untouched by every sampler knob). Zero-init: a warm
# start begins at the parent.
BCOND = os.environ.get("BCOND") == "1"
CHECK = os.environ.get("CHECK") == "1"
# CBAR: CONF also commits every open cell whose draw has p >= CBAR at once (owner, 2026-11-13). MaskGIT's cosine count
# commits the most cells at the end, and confidence ranking leaves the outlines and details for exactly those steps
CBAR = float(os.environ.get("CBAR", "0"))
# CLEAN=1: CONF trained for. Half the steps show a cosine share of the cells (the sampler's for that t) clean, with a
# flag channel, and score only the rest; CONF then writes committed cells clean, which plain training never showed
# (CONF alone on G10h: a-iso 0.156 -> 0.118 against the reals' 0.050).
CLEAN = os.environ.get("CLEAN") in ("1", "2")
# CLEAN=2: CLEAN on the sampler's own states (review 2026-11-13). The CLEAN half draws sampler step i by the cells it
# commits and takes its t, and the committed cells are the top share by a no-grad pass's own confidence. Plain CLEAN put
# 4.5% of steps at t > 0.8, where CONF commits the hardest 12%, with a random mask; there G10j read the hard cells worse
# than its own noisy input did (0.360 against 0.396, scratchpad/mask_shift.py).
OWN = os.environ.get("CLEAN") == "2"
# todo/198 arm 1: the window's 16x16 coarse map (each 16 px cell's commonest a colour) as 4 more input channels, taken
# from the real window - the ceiling a coarse stage could reach (suite 38.9 against finish 18.9 FD32: half the gap is
# layout). CDROP of the training steps drop it, so a coarse-free (and cfg) path stays trained.
COARSE, CDROP = os.environ.get("COARSE") == "1", 0.1
CPX = int(os.environ.get("CPX", "16"))  # the coarse map's block in px: 16 carries no parts, 4 keeps the reals' mid-size shapes (0.177 against 0.187)
# CTIE=1: a coarse block's tied commonest colours break by a fixed random order, not by the lowest slot (15% of 4 px
# blocks tie, review 2026-11-13 point 5): the map then never prefers the scene's commoner colour in a tie
CTIE = os.environ.get("CTIE") == "1"
# PG=1 (todo/195, review 2026-11-13 point 1, owner "build now"): every step also draws PG_C training conditions G times
# with the CONF sampler and pushes the draws' committed (a, b) picks by a pixel critic's verdict (policy gradient,
# GRPO's group z-score), the critic refitted on real vs drawn 2 px maps each step. The three draw orders showed the
# conditionals repeat their context whatever the order (structure AUC 0.876-0.978): CE fits marginals, and only a
# judge of the whole map can say a lone outline pixel is right here. The critic reads verdicts only (no input
# gradient: the wall), DINO, SigLIP and the structure stats stay out as the judges. The likelihood is MaskGIT-style:
# each committed cell's log p at the step it committed, ignoring that the ranking also read the discarded samples.
PG, PG_C, PG_G, PG_K = os.environ.get("PG") == "1", int(os.environ.get("PG_C", "4")), int(os.environ.get("PG_G", "4")), int(os.environ.get("PG_K", "4"))
PGW = float(os.environ.get("PGW", "1"))  # against CE: both are per-cell means of log p
PG_CMAX, PG_GATE = int(os.environ.get("PG_CMAX", "8")), float(os.environ.get("PG_GATE", "0.6"))
PG_ADV = os.environ.get("PG_ADV", "group")
# PG_DENSE=1: the critic keeps its 16x16 map of verdicts (PatchGAN, Isola et al. 2017) and each 8x8-cell region's picks
# get that region's advantage. One pooled scalar was shared by ~1000 picks a window (review 2026-11-13, point 2)
PG_DENSE = os.environ.get("PG_DENSE") == "1"
PG_KL = float(os.environ.get("PG_KL", "0"))  # weight of KL(m || EMA) at the pushed states (0: off)
PG_LONE = float(os.environ.get("PG_LONE", "0"))  # stop when stray cells pass this multiple of the reals' (0: off)
SELECT = os.environ.get("SELECT", "loss")  # "struct": best.pt by the EMA suite draws' structure AUC (review point 4)
NIN = 15 + 4 * COARSE + CLEAN  # x, inside, self-condition (, coarse colour, coarse given)
E = 64  # pointer width: a cell's query for a, its query for b, its U logit
K = 2 * E + 1  # out channels a cell
DINO = "facebook/dinov3-vitb16-pretrain-lvd1689m"
AB = 4.0  # a, b span about +-0.25 in pixel art; x4 puts them near L's [-1, 1], and the snap reads the same space
os.makedirs(OUT, exist_ok=True)


def lab(pv):
    """(b, NT, 4) present, L, a, b -> (b, NT, 3) in the flow's space."""
    import torch
    return torch.cat([pv[..., 1:2] * 2 - 1, pv[..., 2:] * AB], -1)


def encode(two, pv):
    """(b, L, L, 2) two-token map, (b, NT, 4) palette -> (b, 7, L, L): a's colour, b's (a's when uniform), U flag."""
    import torch
    c, bi = lab(pv), torch.arange(len(two), device=two.device)[:, None, None]
    u = two[..., 1] == N.U
    a = c[bi, two[..., 0]]
    b = torch.where(u[..., None], a, c[bi, two[..., 1].clamp(max=T.NT - 1)])
    return torch.cat([a, b, u[..., None].float() * 2 - 1], -1).permute(0, 3, 1, 2)


def coarse(x1, ins, pv, keep=None):
    """(b, 7, L, L) clean encoding, (b, L, L) inside -> (b, 4, L, L): each 16 px cell's commonest a colour and a
    given flag (-1 outside the scene or dropped by KEEP), held over its 8x8 2 px cells"""
    import torch
    F_, k = torch.nn.functional, CPX // 2
    s = F_.avg_pool2d((F_.one_hot(decode(x1, pv)[..., 0], T.NT).float() * ins[..., None]).permute(0, 3, 1, 2), k)
    if CTIE:  # below the 1 / (k * k) a count step is worth, so it only orders ties; fixed, so train and bench agree
        s = s + torch.rand(s.shape[1:], generator=torch.Generator().manual_seed(0)).to(s.device) * 1e-3 / (k * k) * (s > 0)
    col = torch.einsum("bnyx,bnc->bcyx", F_.one_hot(s.argmax(1), T.NT).permute(0, 3, 1, 2).float(), lab(pv))
    fl = (s.sum(1, keepdim=True) > 0).float() * (1 if keep is None else keep[:, None, None, None])
    return torch.cat([col * fl, fl * 2 - 1], 1).repeat_interleave(k, 2).repeat_interleave(k, 3)


def decode(x, pv):
    """(b, 7, L, L) -> (b, L, L, 2): a = the nearest palette colour; b = U if flagged, else the nearest that is not a."""
    import torch
    c, on = lab(pv), pv[..., 0] > 0.5
    z = x.permute(0, 2, 3, 1).flatten(1, 2)
    da = torch.cdist(z[..., :3], c).masked_fill(~on[:, None], 1e9)
    a = da.argmin(-1)
    db = torch.cdist(z[..., 3:6], c).masked_fill(~on[:, None], 1e9).scatter(-1, a[..., None], 1e9)
    b = torch.where((z[..., 6] > 0) | (db.min(-1).values >= 1e9), N.U, db.argmin(-1))
    return torch.stack([a, b], -1).view(len(x), L, L, 2)


def lik(o, x, t, pv):
    """adds log p(x_t | a slot), (b slot), (U) under x_t = (1-t) eps + t x1 to logits o (b, L, L, 2 NT + 1) in
    place, a block at a time: the whole term at once in fp32 was the 194 MB that OOM'd G10f's first step"""
    import torch
    z, tt, n = x.float().permute(0, 2, 3, 1).flatten(1, 2), t.float()[:, None, None], T.NT
    tc, s2 = tt * lab(pv), 2 * (1 - tt).clamp(min=1e-2) ** 2  # (b, NT, 3), (b, 1, 1)
    for k_, zz, fl in ((0, z[..., :3], 0), (n, z[..., 3:6], (z[..., 6:] + tt) ** 2)):  # fl: the flag says not-U
        o[..., k_:k_ + n] -= torch.cdist(zz, tc).pow_(2).add_(fl).div_(s2).view(len(x), L, L, n).to(o.dtype)
    u = ((z[..., 3:6] - z[..., :3]) ** 2).sum(-1, keepdim=True) / 2 + (z[..., 6:] - tt) ** 2  # U: b repeats a
    o[..., 2 * n:] -= u.div_(s2).view(len(x), L, L, 1).to(o.dtype)
    return o


def mask(o, on):
    """logits (..., K) and present slots (..., NT) -> a's over slots, b's over slots + U, absent slots at -1e4"""
    import torch
    return (o[..., :T.NT].masked_fill(~on, -1e4),
            o[..., T.NT:].masked_fill(~torch.nn.functional.pad(on, (0, 1), value=True), -1e4))


def net():
    import torch
    from torch import nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            g = L // P
            self.inp, self.pos = nn.Linear(NIN * P * P, D), nn.Parameter(torch.randn(g * g, D) * 0.02)
            self.t = nn.Sequential(nn.Linear(64, D), nn.GELU(), nn.Linear(D, D))
            self.txt, self.words = nn.Linear(1152, D), nn.Linear(1152, D)
            self.pal, self.pid = nn.Linear(4, D), nn.Embedding(T.NT, D)
            self.null = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            self.norm, self.ada = nn.LayerNorm(D, elementwise_affine=False), nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
            self.out = nn.Linear(D, K * P * P)
            self.geo = nn.Linear(5 * 16, D)  # window offset y, x, scene h, w, taste: Fourier features
            self.key = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 2 * E))
            self.refine = nn.Sequential(nn.Conv2d(K, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, K, 3, padding=1))
            if BCOND:
                self.bc, self.bu = nn.Linear(E, E), nn.Linear(E, 1)  # bu: "unmixed" given a, else U's level is a's marginal
                for w in (self.bc, self.bu):
                    nn.init.zeros_(w.weight), nn.init.zeros_(w.bias)
            for w in (self.ada[1], self.out, self.geo, self.refine[2]):
                nn.init.zeros_(w.weight), nn.init.zeros_(w.bias)
            self.proj = nn.Sequential(nn.Linear(D, 1024), nn.SiLU(), nn.Linear(1024, 1024), nn.SiLU(), nn.Linear(1024, 768))
            if REG:  # all zero: a warm start's token begins empty, a near-no-op the attention learns to read
                self.cin, self.cout, self.cpos = nn.Linear(768, D), nn.Linear(D, 768), nn.Parameter(torch.zeros(1, 1, D))
                for w in (self.cin, self.cout):
                    nn.init.zeros_(w.weight), nn.init.zeros_(w.bias)

        def forward(self, x, inside, t, pooled, words, pv, keep, geo=None, sc=None, feat=False, x1=False, route=0.0, gc=None, co=None, cm=None):
            """x (b, 7, L, L) at time t, inside (b, L, L) bool, geo (b, 5), sc (b, 7, L, L) the last E[x1] (zeros for
            none) -> velocity (and REPA's projected block-REPA_AT tokens when FEAT; E[x1] when X1). keep (b,) 0 drops
            caption and palette. gc (b, 768) the noisy CLS token under REG; its E[x1] lands on self.cx1."""
            b, g = len(x), L // P
            f = torch.exp(torch.linspace(0, math.log(1000), 32, device=x.device))
            te = self.t(torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], 1))
            geo = x.new_full((b, 5), 0.5) if geo is None else geo  # g10b_sdedit's call has none
            sc = torch.zeros_like(x) if sc is None else sc
            fg = (geo[..., None] * 2 ** torch.arange(8, device=x.device) * math.pi).flatten(1)
            c = te + self.txt(pooled.float()) * keep[:, None] + self.geo(torch.cat([fg.sin(), fg.cos()], 1))
            on = keep[:, None] > 0
            pe = self.pal(pv) + self.pid.weight
            mem = torch.cat([self.null.expand(b, 1, D), self.words(words.float()), pe], 1)
            att = torch.cat([on.new_ones(b, 1), (words.abs().amax(-1) > 0) & on, (pv[..., 0] > 0.5) & on], 1)
            z = torch.cat([x, inside[:, None].float() * 2 - 1, sc], 1)
            if COARSE:  # co (b, 4, L, L) from coarse(); none reads as "not given"
                co = torch.cat([x.new_zeros(b, 3, L, L), x.new_full((b, 1, L, L), -1.0)], 1) if co is None else co
                z = torch.cat([z, co.to(z.dtype)], 1)
            if CLEAN:  # (b, L, L) committed cells, clean in x
                z = torch.cat([z, (x.new_zeros(b, 1, L, L) if cm is None else cm[:, None].to(z.dtype)) * 2 - 1], 1)
            z = z.reshape(b, NIN, g, P, g, P).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, NIN * P * P)
            z, h = self.inp(z) + self.pos, None
            if gc is not None:
                z = torch.cat([z, self.cin(gc.to(z.dtype))[:, None] + self.cpos], 1)
            r1 = DEPTH - 2
            for i, blk in enumerate(self.blocks):
                if route and i == R0:  # TREAD: the rest of the tokens wait at R0 and rejoin at r1
                    zf = z
                    gi = torch.rand(b, g * g, device=z.device).argsort(1)[:, :round(g * g * (1 - route))]
                    gi = gi[..., None].expand(-1, -1, D)
                    z = zf.gather(1, gi)
                if route and i == r1:
                    z = zf.scatter(1, gi, z)
                z = blk(z, c, mem, att[:, None, None])
                if feat and i + 1 == REPA_AT:
                    h = self.proj(z[:, :g * g])  # the image tokens: REG's CLS token has no patch to align to
            sh, s_ = self.ada(c)[:, None].chunk(2, -1)
            z = self.norm(z) * (1 + s_) + sh
            if gc is not None:
                self.cx1, z = self.cout(z[:, -1]).float(), z[:, :-1]
            v = self.out(z)
            v = v.reshape(b, g, g, K, P, P).permute(0, 3, 1, 4, 2, 5).reshape(b, K, L, L)
            v = (v + self.refine(v)).permute(0, 2, 3, 1)
            ka, kb = self.key(pe).chunk(2, -1)  # (b, NT, E) each
            self.kab = ka, kb
            o = torch.cat([torch.einsum("byxe,bke->byxk", v[..., :E], ka), torch.einsum("byxe,bke->byxk", v[..., E:2 * E], kb),
                           v[..., 2 * E:]], -1) / math.sqrt(E)
            if LIK:
                o = lik(o, x, t, pv)
            v = self.expect(o, x, t, pv, x1)
            return (v, h) if feat else v

        def badd(self, a):
            """a (b, L, L) slot ids -> BCOND's additive b logits (b, L, L, NT + 1); zero without BCOND"""
            import torch
            ka, kb = self.kab
            if not BCOND:
                return 0
            k = ka[torch.arange(len(a), device=a.device)[:, None, None], a].float()  # kab is bf16 from the forward; badd also runs outside autocast
            return torch.cat([torch.einsum("byxe,bke->byxk", self.bc(k), kb.float()) / math.sqrt(E), self.bu(k)], -1)

        def expect(self, o, x, t, pv, want=False):
            """per-cell logits (b, L, L, K) -> velocity toward their expected encoding; the logits stay on self.logits
            for the loss"""
            F_, nt = torch.nn.functional, T.NT
            c, on = lab(pv), pv[..., 0] > 0.5
            self.logits = o, on
            if self.training and not want:  # the loss reads only the logits; E[x1] at batch 32 was the OOM's last 2 GB
                return x
            la, lb = mask(o.float(), on[:, None, None])
            if not self.training and float(t.min()) > 0.9:  # the last step lands on palette colours, not their mean
                a = la.argmax(-1)
                pa, pb = F_.one_hot(a, nt).float(), F_.one_hot((lb + self.badd(a)).scatter(-1, a[..., None], -1e4).argmax(-1), nt + 1).float()
            elif not self.training and float(t.min()) > PSAMPLE:
                D_ = torch.distributions.Categorical
                a = D_(logits=la).sample()
                pa = F_.one_hot(a, nt).float()
                pb = F_.one_hot(D_(logits=(lb + self.badd(a)).scatter(-1, a[..., None], -1e4)).sample(), nt + 1).float()
            else:
                pa, pb = la.softmax(-1), (lb + self.badd(la.argmax(-1))).softmax(-1)  # BCOND: b given a's likeliest slot
            if (cf := getattr(self, "cf", None)) is not None:  # CONF: committed cells are one-hot, the rest the model's
                if cf["commit"]:
                    D_ = torch.distributions.Categorical
                    a = D_(logits=la / CTEMP).sample()
                    b_ = D_(logits=(lb + self.badd(a)).scatter(-1, a[..., None], -1e4) / CTEMP).sample()
                    conf = la.log_softmax(-1).gather(-1, a[..., None])[..., 0] + (lb + self.badd(a)).log_softmax(-1).gather(-1, b_[..., None])[..., 0]
                    conf = conf.masked_fill(cf["m"] | ~cf["ins"], -1e9).flatten(1)
                    need = (cf["frac"] * cf["ins"].flatten(1).sum(1)).long() - cf["m"].flatten(1).sum(1)
                    if CBAR:  # every sure cell now, so the cosine's big last batches hold only the hard ones
                        need = torch.maximum(need, (conf > math.log(CBAR)).sum(1))
                    rank = conf.argsort(1, descending=True).argsort(1)
                    new = (rank < need[:, None]).view_as(cf["m"]) & cf["ins"]
                    if CHECK:  # one 2x2 phase a step: cells committed together never touch, so each later one reads its committed neighbours
                        k = cf["k"] = cf.get("k", -1) + 1
                        yy, xx = torch.meshgrid(torch.arange(L, device=new.device), torch.arange(L, device=new.device), indexing="ij")
                        new = new & ((yy % 2) * 2 + xx % 2 == k % 4)
                    cf["a"], cf["b"] = torch.where(new, a, cf["a"]), torch.where(new, b_, cf["b"])
                    cf["m"] = cf["m"] | new
                mm = cf["m"][..., None]
                pa = torch.where(mm, F_.one_hot(cf["a"], nt).float(), pa)
                pb = torch.where(mm, F_.one_hot(cf["b"], nt + 1).float(), pb)
            ea = pa @ c[:, None]  # (b, L, L, NT) @ (b, 1, NT, 3)
            eb = pb[..., :nt] @ c[:, None] + pb[..., nt:] * ea
            x1 = torch.cat([ea, eb, pb[..., nt:] * 2 - 1], -1).permute(0, 3, 1, 2)
            if want:
                return x1
            self.x1 = x1  # the sampler's next self-condition
            return (x1 - x.float()) / (1 - t).clamp(min=1e-3)[:, None, None, None]

    class Block(nn.Module):
        """DiT's adaLN-Zero block with a cross-attention to caption + palette between attention and MLP (PixArt)."""

        def __init__(s):
            super().__init__()
            s.n1, s.n3 = nn.LayerNorm(D, elementwise_affine=False), nn.LayerNorm(D, elementwise_affine=False)
            s.n2 = nn.LayerNorm(D)
            s.qkv, s.o1 = nn.Linear(D, 3 * D), nn.Linear(D, D)
            s.q, s.kv, s.o2 = nn.Linear(D, D), nn.Linear(D, 2 * D), nn.Linear(D, D)
            s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(approximate="tanh"), nn.Linear(4 * D, D))
            s.ada = nn.Sequential(nn.SiLU(), nn.Linear(D, 6 * D))
            nn.init.zeros_(s.ada[1].weight), nn.init.zeros_(s.ada[1].bias)

        def forward(s, z, c, mem, att):
            F_, hd = torch.nn.functional, lambda u: u.unflatten(-1, (6, D // 6)).transpose(1, 2)
            sh1, sc1, g1, sh2, sc2, g2 = s.ada(c)[:, None].chunk(6, -1)
            q, k, v = s.qkv(s.n1(z) * (1 + sc1) + sh1).chunk(3, -1)
            z = z + g1 * s.o1(F_.scaled_dot_product_attention(hd(q), hd(k), hd(v)).transpose(1, 2).flatten(2))
            k, v = s.kv(mem).chunk(2, -1)
            z = z + s.o2(F_.scaled_dot_product_attention(hd(s.q(s.n2(z))), hd(k), hd(v), attn_mask=att)
                         .transpose(1, 2).flatten(2))
            return z + g2 * s.mlp(s.n3(z) * (1 + sc2) + sh2)
    return M()


def tgrid(steps):
    """The sampler's times, 0 (noise) -> 1 (data), under SHIFT: shifted toward noise as training is."""
    import torch
    u = 1 - torch.linspace(0, 1, steps + 1)
    return 1 - SHIFT * u / (1 + (SHIFT - 1) * u)


class Dino:
    """REPA's target: DINOv3 ViT-B/16's last-layer patch features, (b, 256, 768), of the clean 256 canvas."""

    def __init__(s, dev):
        from transformers import AutoModel
        import torch
        s.m = AutoModel.from_pretrained(DINO, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)
        s.skip = 1 + getattr(s.m.config, "num_register_tokens", 0)
        s.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        s.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    def __call__(s, rgb):
        """rgb (b, 3, 256, 256) in [0, 1]"""
        import torch
        with torch.no_grad():
            hs = s.m(pixel_values=((rgb - s.mean) / s.std).bfloat16()).last_hidden_state.float()
        # REG's token: the CLS at unit variance a dimension on average, the scale of the noise it is mixed with
        s.cls = torch.nn.functional.normalize(hs[:, 0], dim=-1) * 768 ** 0.5
        return hs[:, s.skip:]


class Text:
    """SigLIP2's text tower on the card: (pooled unit vector, 64 per-word states) a caption, as reward.text tokenises."""

    def __init__(s, dev):
        from transformers import AutoModel, AutoTokenizer
        from pad.gen.siglip import REPO
        import torch
        s.m = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16).text_model.to(dev).eval().requires_grad_(False)
        s.tok, s.dev = AutoTokenizer.from_pretrained(REPO), dev

    def ids(s, caps):
        return s.tok([c.split("\n\n")[0] for c in caps], padding="max_length", max_length=64, truncation=True,
                     return_tensors="pt")["input_ids"]

    def enc(s, rows):
        """per image its caption segments -> (mean pooled unit vector (b, 1152), words (b, SEGS * 64, 1152), pads 0)"""
        import torch
        flat = [(j, k, t) for j, segs in enumerate(rows) for k, t in enumerate(segs[:SEGS])]
        j, k = (torch.tensor(v, device=s.dev) for v in list(zip(*flat))[:2])
        pooled, words = s(s.tok([t for *_, t in flat], padding="max_length", max_length=64, truncation=True,
                                return_tensors="pt")["input_ids"])
        W = words.new_zeros(len(rows), SEGS, 64, words.shape[-1])
        W[j, k] = words
        Pl = pooled.new_zeros(len(rows), pooled.shape[-1]).index_add_(0, j, pooled)
        return torch.nn.functional.normalize(Pl, dim=-1), W.flatten(1, 2)

    def __call__(s, ids):
        import torch
        with torch.no_grad():
            o = s.m(input_ids=ids.to(s.dev))
        return (torch.nn.functional.normalize(o.pooler_output.float(), dim=-1),
                o.last_hidden_state * (ids != s.tok.pad_token_id).to(s.dev)[..., None])  # pads exactly 0: masked


class Cached:
    """Text.enc off `cache`'s file: each window's pooled vector, and its non-pad word states as the tower's bf16 bits"""

    def __init__(s, dev, src=None):
        import torch
        src = src or f"{SRC}/tcache"
        s.key = {t: i for i, t in enumerate(pickle.load(open(f"{src}/keys.pkl", "rb")))}
        s.off, s.dev = np.load(f"{src}/off.npy"), dev
        s.pooled = torch.from_numpy(np.load(f"{src}/pooled.npy"))
        s.words = np.load(f"{src}/words.npy", mmap_mode="r")

    def enc(s, rows):
        import threading, torch
        W = torch.zeros(len(rows), SEGS * 64, 1152, dtype=torch.bfloat16)
        Pl = torch.zeros(len(rows), 1152)
        miss = []
        for j, segs in enumerate(rows):
            for k, t in enumerate(segs[:SEGS]):
                i = s.key.get(t)
                if i is None:
                    miss.append((j, k, t))
                    continue
                a, n = s.off[i], s.off[i + 1] - s.off[i]
                W[j, k * 64:k * 64 + n] = torch.from_numpy(np.asarray(s.words[a:a + n])).view(torch.bfloat16)
                Pl[j] += s.pooled[i]
        if miss:
            # v2's 2.55M rows (and v1's rebuilt florence2 rule) compose windows the v1 cache never saw; caching all of them
            # would be ~550 GB at v1's 32 GB for 590k windows, so the tower runs live on the misses (the same call cache() made)
            with s.__dict__.setdefault("_lk", threading.Lock()):
                if "text" not in s.__dict__:
                    s.text = Text(s.dev)
            pooled, words = s.text(s.text.tok([t for *_, t in miss], padding="max_length", max_length=64, truncation=True,
                                              return_tensors="pt")["input_ids"])
            pooled, words = pooled.cpu(), words.to(torch.bfloat16).cpu()
            for r, (j, k, _) in enumerate(miss):
                W[j, k * 64:k * 64 + 64] = words[r]
                Pl[j] += pooled[r]
        return torch.nn.functional.normalize(Pl.to(s.dev), dim=-1), W.to(s.dev)


def cache(dev="cuda", limit=None, out=None, src=None):
    """every caption window a training row can compose (and the empty style window) through the tower once, off the
    trainer's parts file (argv 2) - not data.pkl, whose 10 GB beside a trainer is what OOM-killed a run"""
    import torch
    out = out or f"{SRC}/tcache"
    os.makedirs(out, exist_ok=True)
    keys = sorted({""} | {w for p in pickle.load(open(src or sys.argv[2], "rb"))[:limit] for w in full(p)})
    text = Text(dev)
    tid = text.tok(keys, padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
    keep = tid != text.tok.pad_token_id
    off = np.concatenate([[0], np.cumsum(keep.sum(1).numpy())])
    print(f"{len(keys)} windows, {off[-1]} tokens", flush=True)
    W = np.lib.format.open_memmap(f"{out}/words.npy", "w+", np.int16, (int(off[-1]), 1152))
    P_, t0 = np.zeros((len(keys), 1152), np.float32), time.time()
    for i in range(0, len(keys), 512):
        pooled, words = text(tid[i:i + 512])
        P_[i:i + 512] = pooled.cpu().numpy()
        W[off[i]:off[min(i + 512, len(keys))]] = words[keep[i:i + 512].to(words.device)].view(torch.int16).cpu().numpy()
        if i % 51200 == 0:
            print(f"cache {i}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    W.flush()
    np.save(f"{out}/pooled.npy", P_), np.save(f"{out}/off.npy", off)
    pickle.dump(keys, open(f"{out}/keys.pkl", "wb"))
    print("cache done", flush=True)


def parts(ids, fallback):
    """pad.gen.captions.parts for image IDS off their stored qwen3-vl caption (FALLBACK where there is none), with
    florence2's description split at a sentence into two windows; cached per id list."""
    import hashlib
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/parts_{hashlib.md5(str(list(ids)).encode()).hexdigest()[:10]}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from pad import db
    from pad.gen import captions
    conn = db.connect()
    q = dict(conn.execute("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl' AND image_id = ANY(?)",
                          ([int(i) for i in ids],)).fetchall())
    conn.close()
    ps = captions.parts([(int(i), None, q.get(int(i)) or f) for i, f in zip(ids, fallback)])
    out = [halves(ps[int(i)]) for i in ids]
    pickle.dump(out, open(path, "wb"))
    return out


def halves(p):
    """florence2's description split at a sentence into two windows"""
    p = dict(p)
    if p["desc"]:
        ss = p["desc"].split(". ")
        h = max(1, len(ss) // 2)
        p["desc"] = ". ".join(ss[:h]) + (". " if len(ss) > h else "") + "\n\n" + ". ".join(ss[h:]) if len(ss) > 1 else p["desc"]
    return p


def full(p):
    """every part a row has, no drops: the bench's and the held-out eval's caption"""
    return "\n\n".join(p[k] for k in ("title", "view", "desc", "tags", "author", "style") if p[k]).split("\n\n")


def canvas(maps, rng, flip=True):
    """One upright window per 1 px map, at most C a side, top-left on a C canvas: (tokens (n, C, C), inside (n, C, C),
    geo (n, 4): the window's top and left as shares of the scene, the scene's h and w over 512)."""
    n = len(maps)
    tk, ins, geo = np.zeros((n, C, C), np.int64), np.zeros((n, C, C), bool), np.zeros((n, 4), np.float32)
    for j, a in enumerate(maps):
        h, w = a.shape
        ch, cw = min(h, C) // 2 * 2, min(w, C) // 2 * 2
        y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        c = a[y:y + ch, x:x + cw]
        if flip and rng.integers(2):
            c, x = c[:, ::-1], w - cw - x  # a mirror is still a scene; a turn is not
        tk[j, :ch, :cw], ins[j, :ch, :cw] = c, True
        geo[j] = y / h, x / w, h / 512, w / 512
    return tk, ins, geo


def taste(p):
    """pref_pred (about 1-5) -> [0, 1]"""
    return np.clip((np.asarray(p, np.float32) - 1) / 4, 0, 1)


def draw(m, ins, pooled, words, pv, seed, steps=50, cfg=1.0, geo=None, x1=None, cls=None, t0=0.0, co=None, rec=None):
    """co: COARSE's map. x1 (and REG's cls): a real to start from, noised to the first grid t >= t0 (SDEdit).
    rec (PG): {"at": step indices} gets each such step's inputs in rec["s"][i], and the committed a, b at the end"""
    import torch
    g = torch.Generator(ins.device).manual_seed(seed)
    x = torch.randn(len(ins), 7, L, L, generator=g, device=ins.device)
    sc = torch.zeros_like(x)
    gc = torch.randn(len(ins), 768, generator=g, device=ins.device) if REG else None
    on, off = torch.ones(len(ins), device=ins.device), torch.zeros(len(ins), device=ins.device)
    ts = tgrid(steps).tolist()
    j0 = min([j for j in range(steps) if ts[j] >= t0] + [steps - 1]) if x1 is not None else 0
    if j0:
        x = (1 - ts[j0]) * x + ts[j0] * x1
        if REG:
            gc = (1 - ts[j0]) * gc + ts[j0] * cls
    z_ = torch.zeros(ins.shape, dtype=torch.long, device=ins.device)
    m.cf = dict(m=torch.zeros_like(ins), ins=ins.bool(), a=z_, b=z_.clone(), commit=True, frac=0.0) if CONF else None
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(j0, steps):
            t = torch.full((len(x),), ts[i], device=x.device)
            if CONF:
                m.cf.update(commit=True, frac=1 - math.cos(math.pi / 2 * (i + 1 - j0) / (steps - j0)))
            cm = m.cf["m"].clone() if CONF and CLEAN else None
            pre = m.cf["m"].clone() if rec is not None and i in rec["at"] else None
            v = m(x, ins, t, pooled, words, pv, on, geo, sc, gc=gc, co=co, cm=cm).float()
            nxt = m.x1  # the conditional guess; the unconditional pass reads the same one
            if pre is not None:
                rec["s"][i] = dict(t=ts[i], x=x.clone(), sc=sc.clone(), gc=None if gc is None else gc.clone(), pre=pre,
                                   new=m.cf["m"] & ~pre)
            if CONF:
                m.cf["commit"] = False
            vc = (m.cx1 - gc) / (1 - ts[i]) if REG else None
            if cfg != 1.0:
                v = (u := m(x, ins, t, pooled, words, pv, off, geo, sc, gc=gc, co=co, cm=cm).float()) + cfg * (v - u)
                if REG:
                    vc = (uc := (m.cx1 - gc) / (1 - ts[i])) + cfg * (vc - uc)
            sc = nxt
            x = x + v * (ts[i + 1] - ts[i])
            if CONF and CLEAN:  # committed cells sit at their clean encoding, as training showed them
                x = torch.where(m.cf["m"][:, None], nxt, x)
            if REG:
                gc = gc + vc * (ts[i + 1] - ts[i])
    if rec is not None:
        rec["a"], rec["b"] = m.cf["a"], m.cf["b"]
    m.cf = None  # the held-out loss reads the same module in eval mode
    return decode(x, pv)


def setup(dev, text, dino=None):
    """g10_flow's bench (prompts, own palettes, G9's last hop, the suite) plus each bench scene's centre window, its
    palette's colours and its caption's word states; the centre windows encoded as x1 (and their CLS under REG) for
    the layout-finish eval."""
    import json
    import torch
    import g10_flow as F
    b = F.setup(dev)
    data = {r[0]: r[1] for r in pickle.load(open("scratchpad/scene128/data.pkl", "rb"))}
    from probes.gen_metrics import bench_reals
    caps = bench_reals()[1]
    ids = json.load(open(G.BENCH_IDS))
    ins, geo = np.zeros((len(caps), L, L), bool), np.zeros((len(caps), 5), np.float32)
    from pad import db
    conn = db.connect()
    pref = dict(conn.execute("SELECT image_id, conf FROM image_facts WHERE attr = 'pref_pred' AND image_id = ANY(?)",
                             ([int(i) for i in ids],)).fetchall())
    conn.close()
    tk = np.zeros((len(caps), C, C), np.int64)
    for j, i in enumerate(ids):
        h, w = data[i].shape[:2]
        ch, cw = min(h, C) // 2 * 2, min(w, C) // 2 * 2
        y, x = (h - ch) // 2, (w - cw) // 2
        tk[j, :ch, :cw] = T.tokens(np.ascontiguousarray(data[i][..., :3]))[0][y:y + ch, x:x + cw]  # own's tokens
        ins[j, :ch // 2, :cw // 2] = True  # in 2 px cells
        geo[j] = (h - ch) / 2 / h, (w - cw) / 2 / w, h / 512, w / 512, taste(pref.get(int(i), 4.0))  # the centre window
    b["geo"] = torch.from_numpy(geo).to(dev)
    b["ins"] = torch.from_numpy(ins).to(dev)
    b["pv"] = torch.from_numpy(np.stack([G.pal_vec(o) for o in b["own"]])).to(dev)
    tk = torch.from_numpy(tk).to(dev)
    b["x1"] = encode(N.two(tk, 2), b["pv"])
    if dino is not None:  # as train's batch(rgb=True) builds the clean canvas
        lab_ = b["pv"][torch.arange(len(tk), device=dev)[:, None, None], tk, 1:]
        in1 = b["ins"].repeat_interleave(2, 1).repeat_interleave(2, 2)
        dino(torch.where(in1[..., None], (from_oklab(lab_) + 1) / 2, 0.5).permute(0, 3, 1, 2))
        b["cls"] = dino.cls
    b["pooled"], b["words"] = text.enc([full(p) for p in parts(json.load(open(G.BENCH_IDS)), caps)])
    return b


def draw_bench(m, b, cfg, steps=50, t0=0.0):
    """-> finished draws (each 2 px map's centre 64 cells inside its scene, through G9's last hop), the 2 px maps.
    t0 > 0 starts from the bench reals noised to t0: the layout-finish eval."""
    import torch
    out, maps = [], []
    for i in range(0, len(b["ins"]), 32):
        s = slice(i, i + 32)
        mp = draw(m, b["ins"][s], b["pooled"][s], b["words"][s], b["pv"][s], i, steps, cfg, b["geo"][s],
                  b["x1"][s] if t0 else None, b["cls"][s] if t0 and REG else None, t0,
                  coarse(b["x1"][s], b["ins"][s], b["pv"][s]) if COARSE else None)
        cen = []
        for j, a in enumerate(mp):
            h, w = (int(v) for v in b["ins"][i + j].nonzero().max(0).values + 1)
            y, x = (h - 64) // 2, (w - 64) // 2
            cen.append(a[y:y + 64, x:x + 64])
        cen = torch.stack(cen)
        maps.append(cen)
        out.append(N.sample(b["hop"], cen, b["e"][s], b["pal"][s], i, 0.9, 1)[..., 0])
    mp = torch.cat(out).cpu().numpy().astype(np.uint8)
    return [T.fill(t_, o_) for t_, o_ in zip(mp, b["own"])], torch.cat(maps)


def critic():
    """PG's pixel critic over a 2 px map's clean encoding + inside flag (b, 8, L, L) -> logit: full resolution for two
    layers, so a lone cell is visible, then down to 16x16 cells and pooled. Unconditional: the tell is structure"""
    from torch import nn
    return nn.Sequential(nn.Conv2d(8, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                         nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
                         nn.Conv2d(128, 256, 4, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 4, 2, 1), nn.GELU(),
                         *((nn.Conv2d(256, 1, 1), nn.Flatten()) if PG_DENSE else (nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 1))))


def cview(x1, ins):
    import torch
    return torch.cat([x1 * ins[:, None], ins[:, None].float()], 1)


def lone(a, ins):
    """share of inside cells whose a no 4-neighbour has: G10's speckle"""
    import torch
    p = torch.nn.functional.pad(a, (1, 1, 1, 1), value=-1)
    same = (p[:, :-2, 1:-1] == a) | (p[:, 2:, 1:-1] == a) | (p[:, 1:-1, :-2] == a) | (p[:, 1:-1, 2:] == a)
    return float((~same & ins).sum() / ins.sum())


def struct_auc(ims, real_f):
    """probes/structure.py's AUC of suite draws against the bench reals' features (0.04 s an image on the CPU)"""
    from probes import structure
    rgb = lambda v: np.asarray(v.convert("RGBA") if hasattr(v, "convert") else v)[..., :3]
    return structure.auc(real_f, np.stack([structure.feats(rgb(v)) for v in ims]))


def train():
    import torch
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    Dd = pickle.load(open(f"{SRC}/data.pkl", "rb"))
    TASTE = taste(Dd["pref"])
    maps, text = Dd["maps"], Text(dev)
    from pad.gen.captions import compose
    PARTS = parts(Dd["ids"], Dd["caps"])
    PV = torch.from_numpy(np.load(f"{SRC}/pals.npy").astype(np.float32)).to(dev)
    n_ev = max(len(maps) // 100, 64)
    perm = np.random.default_rng(0).permutation(len(maps))
    ev, tr = perm[:n_ev], perm[n_ev:]  # G9's and G10's split
    rng = np.random.default_rng(0)

    def batch(idx, r, flip=True, rgb=False):
        tk, ins, geo = canvas([maps[i] for i in idx], r, flip)
        tk, ins1 = torch.from_numpy(tk).to(dev), torch.from_numpy(ins).to(dev)
        geo = torch.from_numpy(np.concatenate([geo, TASTE[idx, None]], 1)).to(dev)
        out = encode(N.two(tk, 2), PV[idx]), ins1[:, ::2, ::2].contiguous(), geo
        if not rgb:
            return out
        # each token's own Oklab in its scene, outside the scene mid grey: what DINO reads as the clean canvas
        lab_ = PV[idx][torch.arange(len(idx), device=dev)[:, None, None], tk, 1:]
        im = torch.where(ins1[..., None], (from_oklab(lab_) + 1) / 2, 0.5).permute(0, 3, 1, 2)
        return (*out, im, torch.nn.functional.avg_pool2d(ins1[:, None].float(), 16).flatten(1) > 0.5)

    r1 = np.random.default_rng(1)
    dino = Dino(dev)
    ev_x, ev_in, ev_g, ev_c = [], [], [], []
    for i in range(0, n_ev, 64):
        x_, in_, g_, im_, _ = batch(ev[i:i + 64], r1, False, rgb=True)
        ev_x.append(x_), ev_in.append(in_), ev_g.append(g_)
        if REG:
            dino(im_)
            ev_c.append(dino.cls)
    ev_x, ev_in, ev_g = torch.cat(ev_x), torch.cat(ev_in), torch.cat(ev_g)
    gen = torch.Generator(dev).manual_seed(2)
    ev_n, ev_t = torch.randn(ev_x.shape, generator=gen, device=dev), torch.rand(len(ev_x), generator=gen, device=dev)
    # drawn after ev_n and ev_t, so those stay the numbers every earlier eval used
    ev_c = (torch.cat(ev_c), torch.randn(n_ev, 768, generator=gen, device=dev)) if REG else None
    m = net().to(dev)
    ck = torch.load(os.environ["RESUME"], map_location="cpu") if os.environ.get("RESUME") else {}
    if ck:
        fresh = m.load_state_dict(ck["m"], strict=not REG).missing_keys
        if fresh:  # REG's three new tensors; Adam's moments no longer match the parameter list, so it warms up again
            print("resume, fresh:", fresh, flush=True)
            ck.pop("opt", None)
    elif os.environ.get("WARM"):  # every weight whose shape fits; the input's self-condition columns start at zero
        w, own = torch.load(os.environ["WARM"])[os.environ.get("WARMK", "m")], m.state_dict()  # WARMK=ema: PG starts from the weights the bench drew
        w["inp.weight"] = torch.cat([w["inp.weight"], own["inp.weight"][:, w["inp.weight"].shape[1]:] * 0], 1)
        w = {k_: v for k_, v in w.items() if k_ in own and v.shape == own[k_].shape}
        print("warm start, fresh:", [k_ for k_ in own if k_ not in w], flush=True)
        m.load_state_dict(w, strict=False)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params, {len(tr)} train, {n_ev} held out, "
          f"inside share {float(ev_in.float().mean()):.2f}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.01)
    # EMA of the weights, what DiT/EDM sample from: raw weights are noisy step to step, which hides slow progress in an
    # eval. 0.9999 is a ~7k-step (~30 min) half-life, about a tenth of the run (EDM2's sweet spot is 5-15%).
    ema = torch.optim.swa_utils.AveragedModel(m, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(EMA))
    if "ema" in ck:
        ema.module.load_state_dict(ck["ema"], strict=not REG)
        ema.n_averaged.fill_(1)
    # every 10 steps at EMA2^10, on the CPU: the card is at 11.7 GB
    old = ck.get("ema2") or {}
    slow = {k_: old.get(k_, v).detach().float().cpu().clone() for k_, v in m.state_dict().items()} if EMA2 else None
    step, t_train, best = ck.get("step", 0), ck.get("t", 0.0), ck.get("best", ck.get("ev", 1e9))
    if SELECT == "struct":
        best = ck.get("best_s", 1e9)  # a loss and an AUC are not one scale
    if PG:
        crit = critic().to(dev)
        copt = torch.optim.Adam(crit.parameters(), 2e-4, betas=(0.5, 0.999))
        if "critic" in ck:
            crit.load_state_dict(ck["critic"]), copt.load_state_dict(ck["copt"])
        # each step's commit share under CONF's cosine: PG's grad steps are drawn in proportion, so the late steps that
        # place most cells are the ones re-run, and 1 / (K p) keeps the sum over steps unbiased
        fr = [1 - math.cos(math.pi / 2 * (i + 1) / 50) for i in range(50)]
        pstep = np.diff([0.0] + fr)
        pstep = pstep / pstep.sum()
        pgs, lones, lones_r = {}, [], []
    last_save, k = t_train, 0
    if "opt" in ck:
        opt.load_state_dict(ck["opt"])
        k = 500
    # Constant LR after a 500-step warmup, as DiT trains (owner, 2026-11-12): the 3 h run's cosine had cut LR to 0.10 of
    # peak, a plateau of the schedule's making, and the EMA stands in for the end-of-run anneal. A continuation keeps
    # its clock; without saved Adam moments it warms up again.

    OWN_T = tgrid(50)[:50].to(dev)
    OWN_P = torch.tensor(np.diff([0.0] + [1 - math.cos(math.pi / 2 * (i + 1) / 50) for i in range(50)]), device=dev).float()

    def loss(x1, ins, idx, x0, t, keep, cond, geo, net_=m, target=None, selfc=False, route=0.0, cls=None):
        """flow loss inside the scene under COND (pooled, words); with TARGET (DINO features, patch mask) also
        REPA's (flow, alignment, REG's CLS MSE). SELFC: conditioned on a no-grad first pass's E[x1], as the sampler
        is. CLS (clean CLS, its noise) under REG."""
        pooled, words = cond
        cm = None
        if CLEAN and net_.training:  # the sampler's committed share at this t: step fraction s from SHIFT's inverse, then the cosine
            pick = torch.rand(len(t), device=t.device) < 0.5
            if OWN:  # step i by its commit share, at its t, with what CONF has committed before it
                i_ = torch.multinomial(OWN_P, len(t), replacement=True)
                t = torch.where(pick, OWN_T[i_], t)
                fr = (1 - torch.cos(math.pi / 2 * i_ / 50)) * pick
            else:
                y = 1 - t
                fr = (1 - torch.cos(math.pi / 2 * (1 - y / (SHIFT - (SHIFT - 1) * y)))) * pick
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        gc = (1 - t[:, None]) * cls[1] + t[:, None] * cls[0] if cls is not None else None
        co = coarse(x1, ins, PV[idx], (torch.rand(len(x1), device=dev) > CDROP).float() if net_.training else None) if COARSE else None
        if CLEAN and net_.training:
            if OWN:  # CONF's ranking without the truth: the open cells' most likely slot, from the state before step i
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    net_(xt, ins, t, pooled, words, PV[idx], keep, geo, gc=gc, co=co, cm=torch.zeros_like(ins))
                    o, on = net_.logits
                    conf = mask(o.float(), on[:, None, None])[0].log_softmax(-1).amax(-1).masked_fill(~ins, -1e9).flatten(1)
                need = (fr * ins.flatten(1).sum(1)).long()
                cm = (conf.argsort(1, descending=True).argsort(1) < need[:, None]).view_as(ins) & ins
            else:
                cm = (torch.rand(ins.shape, device=t.device) < fr[:, None, None]) & ins
            xt = torch.where(cm[:, None], x1, xt)
        sel = ins if cm is None else ins & ~cm  # CLEAN's shown cells carry no loss
        dec = decode(x1, PV[idx])  # before the forward: its cdist is off the peak
        tg = dec[sel]
        sc = None
        with torch.autocast("cuda", torch.bfloat16):
            if selfc:
                with torch.no_grad():
                    sc = net_(xt, ins, t, pooled, words, PV[idx], keep, geo, x1=True, gc=gc, co=co, cm=cm).float()
            v = net_(xt, ins, t, pooled, words, PV[idx], keep, geo, sc, feat=target is not None, route=route, gc=gc, co=co, cm=cm)
        if target is not None:
            v, h = v
        o, on = net_.logits
        la, lb = mask(o[sel].float(), on[:, None, None].expand(-1, L, L, -1)[sel])  # inside cells only, 69%
        ce = torch.nn.functional.cross_entropy
        if BCOND:  # teacher-forced: b reads the real a
            lb = lb + net_.badd(dec[..., 0])[sel]
        fl = (ce(la, tg[:, 0]) + ce(lb, tg[:, 1])) / 2
        if target is None:
            return fl
        g = L // P
        h = torch.nn.functional.avg_pool2d(h.float().view(len(h), g, g, -1).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)
        cos = torch.nn.functional.cosine_similarity(h, target[0], dim=-1)
        # full weight on the noisy half, fading to 0 at the clean end (owner): layout is decided under noise, and
        # near t = 1 the input already shows the clean scene, so aligning there teaches no structure and only ties
        # the detail finish to photo features
        wt = (2 * (1 - t)).clamp(max=1)[:, None]
        cm = torch.nn.functional.mse_loss(net_.cx1, cls[0]) if cls is not None else fl.new_zeros(())
        return fl, -(cos * target[1] * wt).sum() / target[1].sum().clamp(min=1), cm

    b = setup(dev, text, dino if REG else None) if os.environ.get("SUITE", "1") == "1" else None
    if b:
        from probes import structure
        b["real_f"] = np.stack([structure.feats(np.asarray(v.convert("RGBA") if hasattr(v, "convert") else v)[..., :3]) for v in b["real"]])
    EDGES = (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0)
    tx = Cached(dev) if TCACHE else text
    if TCACHE:  # the bench captions are encoded; the tower's 0.8 GB is the headroom the post-eval step OOM'd for
        del text.m
        torch.cuda.empty_cache()
    tb_cond = [tx.enc([full(PARTS[j]) for j in ev[i:i + 64]]) for i in range(0, 256, 64)]

    def tbins(net_):
        """per noise band, on 256 held-out windows: how often the model's a is wrong against how often x_t's own
        nearest colour is (review 2026-11-12) - a band where the model loses to its input is under-trained, and the
        t density (TMIX, SHIFT) is what to move"""
        g_, out = torch.Generator(dev).manual_seed(3), []
        for lo, hi in zip(EDGES, EDGES[1:]):
            e_ = [0.0, 0.0, 0.0]
            for k_, i in enumerate(range(0, 256, 64)):
                s_ = slice(i, i + 64)
                x1, ins_, pv = ev_x[s_], ev_in[s_], PV[ev[s_]]
                t = lo + (hi - lo) * torch.rand(len(x1), generator=g_, device=dev)
                xt = (1 - t[:, None, None, None]) * torch.randn(x1.shape, generator=g_, device=dev) + t[:, None, None, None] * x1
                one = torch.ones(len(x1), device=dev)
                gc = (1 - t[:, None]) * torch.randn(len(x1), 768, generator=g_, device=dev) + t[:, None] * ev_c[0][s_] if REG else None
                co = coarse(x1, ins_, pv) if COARSE else None
                with torch.autocast("cuda", torch.bfloat16):
                    sc = net_(xt, ins_, t, *tb_cond[k_], pv, one, ev_g[s_], x1=True, gc=gc, co=co).float()
                    net_(xt, ins_, t, *tb_cond[k_], pv, one, ev_g[s_], sc, gc=gc, co=co)
                la = mask(net_.logits[0].float(), net_.logits[1][:, None, None])[0]
                tg = decode(x1, pv)[..., 0]
                e_[0] += float((la.argmax(-1) != tg)[ins_].float().sum())
                e_[1] += float((decode(xt / t[:, None, None, None], pv)[..., 0] != tg)[ins_].float().sum())
                e_[2] += float(ins_.sum())
            out.append(f"{lo:.2f} {e_[0] / e_[2]:.2f}/{e_[1] / e_[2]:.2f}")
        return "  ".join(out)

    def evaluate(net_, tag):
        net_.eval()
        with torch.no_grad():
            r = {}
            for name, rows in [("caption", ev), ("shuffled", np.roll(ev, 1))]:  # the caption's worth, G10's blind spot
                r[name] = float(np.mean([float(loss(ev_x[i:i + 64], ev_in[i:i + 64], ev[i:i + 64], ev_n[i:i + 64],
                                                    ev_t[i:i + 64], torch.ones(len(ev_x[i:i + 64]), device=dev),
                                                    tx.enc([full(PARTS[j]) for j in rows[i:i + 64]]), ev_g[i:i + 64],
                                                    net_, selfc=True,
                                                    cls=(ev_c[0][i:i + 64], ev_c[1][i:i + 64]) if REG else None))
                                         for i in range(0, n_ev, 64)]))
            sa = None
            if b:
                for name, t0 in (("suite", 0.0), ("finish", FT0)):
                    ims = draw_bench(net_, b, 1.0, t0=t0)[0]
                    s = b["suite"].cheap(ims)[0]
                    if name == "suite":
                        s["struct_auc"] = sa = struct_auc(ims, b["real_f"])
                    print(f"{name} {tag} " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                       for k, v in s.items()), flush=True)
            tb = tbins(net_)
        net_.train()
        print(f"t-bins {tag} (from t: model / nearest-colour a wrong) {tb}", flush=True)
        print(f"held-out {tag} flow loss {r['caption']:.4f}, shuffled caption {r['shuffled']:.4f}", flush=True)
        # the held-out loss fell 0.794 -> 0.772 over G10k while every critic stayed flat, so it cannot pick best.pt alone
        return sa if SELECT == "struct" and sa is not None else r["caption"]

    def pg_step(idx, cond, x1, ins, geo):
        """PG: draw PG_C rows x PG_G, refit the critic on them against the batch's reals, then backward the group-
        normalised verdicts through each sampled step's committed picks (adds to .grad; the caller steps)"""
        F_ = torch.nn.functional
        rep = lambda t_: t_[:PG_C].repeat_interleave(PG_G, 0)
        pv, ins_, geo_ = rep(PV[idx]), rep(ins), rep(geo)
        pooled, words = rep(cond[0]), rep(cond[1])
        co = coarse(rep(x1), ins_, pv) if COARSE else None
        at = np.random.default_rng(step).choice(50, PG_K, p=pstep)
        rec = dict(at=set(at.tolist()), s={})
        m.eval()
        mp = draw(m, ins_, pooled, words, pv, step, 50, 1.0, geo_, co=co, rec=rec)
        m.train()
        fake, real = cview(encode(mp, pv), ins_), cview(x1, ins)
        bce = F_.binary_cross_entropy_with_logits
        # the critic's own accuracy on draws it has not seen sets how many steps it takes on them: 8 at chance, 1
        # near perfect. One step a draw left it at racc 0.46-0.67 (G10m), so its verdicts were noise the push followed
        for j in range(PG_CMAX):
            with torch.autocast("cuda", torch.bfloat16):
                lr_, lf = crit(real).float(), crit(fake).float()
            if j == 0:
                acc = ((lr_ > 0).float().mean() + (lf < 0).float().mean()).item() / 2
                n_c = max(1, round(1 + (PG_CMAX - 1) * min(1, 2 * (1 - acc))))
                r0, f0 = lr_.detach(), lf.detach()
            if j == n_c:
                break
            cl = bce(lr_, torch.ones_like(lr_)) + bce(lf, torch.zeros_like(lf))
            copt.zero_grad(set_to_none=True)
            cl.backward()
            copt.step()
        lr_, lf = r0, f0
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            rg = crit(fake).float().view(PG_C, PG_G, -1)  # the refitted critic's logit: higher reads more real
        # PG_ADV=batch divides by the spread over all draws, not within the group (Dr. GRPO, Liu et al. 2025): four
        # near-alike draws had their noise blown up to +-1 and G10n speckled while its critic ranked speckle as fake
        sd = rg.std() if PG_ADV in ("batch", "pos") else rg.std(1, keepdim=True)
        adv = ((rg - rg.mean(1, keepdim=True)) / (sd + 1e-3)).flatten(0, 1)
        g_ = round(adv.shape[1] ** 0.5)  # 1, or PG_DENSE's 16: each region's advantage on its cells
        adv = F_.interpolate(adv.view(-1, 1, g_, g_), size=(L, L), mode="nearest")[:, 0]
        # PG_ADV=pos keeps only the better-than-group draws (RAFT / ReST's filtered samples). A negative advantage
        # lowers a pick's p and spreads its mass over every other slot of the cell: G10m-G10q all speckled while
        # their critics ranked speckle as fake, and a positive-only push sharpens instead of flattening
        if PG_ADV == "pos":
            adv = adv.clamp(min=0)
        pgs.update(cacc=acc, csteps=n_c)
        if acc < PG_GATE:  # a critic at chance only points the push at noise; let it catch up first
            at = []
        A, B_ = rec["a"], rec["b"]
        cnt = ins_.flatten(1).sum(1).float()
        one = torch.ones(len(A), device=dev)
        for i in at:  # with replacement: a step drawn twice counts twice
            s_ = rec["s"][int(i)]
            with torch.autocast("cuda", torch.bfloat16):
                m(s_["x"], ins_, torch.full((len(A),), s_["t"], device=dev), pooled, words, pv, one, geo_, s_["sc"],
                  gc=s_["gc"], co=co, cm=s_["pre"] if CLEAN else None)
            def lsm(net):
                o, on = net.logits
                la, lb = mask(o.float(), on[:, None, None])
                return (la / CTEMP).log_softmax(-1), ((lb + net.badd(A)).scatter(-1, A[..., None], -1e4) / CTEMP).log_softmax(-1)
            sa, sb = lsm(m)
            lpa, lpb = sa.gather(-1, A[..., None])[..., 0], sb.gather(-1, B_[..., None])[..., 0]
            w_ = (s_["new"] & ins_).float()
            obj = -((adv * (lpa + lpb) * w_).flatten(1).sum(1) / cnt).mean() * PGW
            if PG_KL:  # KL(m || EMA) on the states the push acts on: G10n and G10o both speckled from step ~300 on
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    ema.module(s_["x"], ins_, torch.full((len(A),), s_["t"], device=dev), pooled, words, pv, one, geo_,
                               s_["sc"], gc=s_["gc"], co=co, cm=s_["pre"] if CLEAN else None)
                    ra, rb = lsm(ema.module)
                kl = sum((q.exp() * (q - r)).sum(-1) for q, r in ((sa, ra), (sb, rb))).nan_to_num()
                obj = obj + PG_KL * ((kl * w_).flatten(1).sum(1) / cnt).mean()
                pgs["kl"] = float(((kl * w_).sum() / w_.sum()))
            (obj / (PG_K * pstep[int(i)])).backward()
        pgs.update(closs=float(cl), racc=float((lr_ > 0).float().mean()), facc=float((lf < 0).float().mean()),
                   spread=float(rg.std(1).mean() / rg.mean(1).std().clamp(min=1e-6)),
                   lone=lone(mp[..., 0], ins_), lone_real=lone(decode(x1, PV[idx])[..., 0], ins))
        lones.append(pgs["lone"]); lones_r.append(pgs["lone_real"])

    def draws():
        while True:
            i_ = rng.choice(tr, BATCH)
            yield i_, [compose(PARTS[i], rng).split("\n\n") for i in i_]

    # the cache's 72 slices a step are 0.16 s of page faults on a 32 GB file the page cache cannot hold - a third of a
    # step, on the thread that then waits on the card; two threads read the next batches behind it
    from pad import util
    conds = util.tmap(lambda d: (d[0], tx.enc(d[1])), draws(), workers=2, ahead=2)
    if os.environ.get("EVAL0") == "1":  # the warm start's own numbers, on the same eval the run is judged by
        evaluate(ema.module, "ema0")
    t0 = time.time()
    stop_ = False
    while t_train < TRAIN_S and not stop_:
        idx, cond = next(conds)
        x1, ins, geo, im, pm = batch(idx, rng, rgb=True)
        for gp in opt.param_groups:
            gp["lr"] = 3e-4 * min(1, (k + 1) / 500)
        keep = (torch.rand(BATCH, device=dev) > 0.1).float()
        u = 1 - torch.sigmoid(torch.randn(BATCH, device=dev))  # logit-normal noise level, then SD3's shift
        tt = 1 - SHIFT * u / (1 + (SHIFT - 1) * u)
        tt = torch.where(torch.rand(BATCH, device=dev) < TMIX, torch.rand(BATCH, device=dev), tt)
        tgt = (dino(im), pm)
        fl, al, cm = loss(x1, ins, idx, torch.randn_like(x1), tt, keep,
                          cond, geo, target=tgt, selfc=bool(rng.integers(2)), route=TREAD,  # self-conditioning half the steps, as Bit Diffusion
                          cls=(dino.cls, torch.randn_like(dino.cls)) if REG else None)
        l = fl + REPA * al + REGW * cm
        opt.zero_grad(set_to_none=True)
        l.backward()
        if PG:
            pg_step(idx, cond, x1, ins, geo)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        ema.update_parameters(m)
        if slow is not None and step % 10 == 0:
            for k_, v in m.state_dict().items():
                slow[k_].mul_(EMA2 ** 10).add_(v.detach().float().cpu(), alpha=1 - EMA2 ** 10)
        step += 1
        k += 1
        if step % 50:
            continue
        torch.cuda.synchronize()
        t_train += time.time() - t0
        if step % (50 if PG else 500) == 0:  # a PG step is ~10x a CE one
            print(f"step {step} train {t_train / 60:.1f} min flow {float(fl):.4f} repa cos {-float(al):.3f}"
                  + (f" cls mse {float(cm):.3f}" if REG else "")
                  + ("".join(f" {k_} {v:.3f}" for k_, v in pgs.items()) if PG else ""), flush=True)
        t0 = time.time()
        if PG and PG_LONE and step >= 300 and np.mean(lones[-50:]) > PG_LONE * np.mean(lones_r[-50:]):
            print(f"stop: stray cells {np.mean(lones[-50:]):.3f} against the reals' {np.mean(lones_r[-50:]):.3f}", flush=True)
            stop_ = True  # saves and evals below, then the loop ends; the saved time stays true for a resume
        if t_train - last_save >= (600 if last_save == 0 else SAVE_S) or t_train >= TRAIN_S or stop_:
            last_save = t_train
            evaluate(m, "raw")
            e = evaluate(ema.module, "ema")  # best.pt is chosen on, and drawn from, the EMA
            best = min(best, e)
            if slow is not None:  # in the fast EMA's place: a second net on the card is its 125 MB at 11.7 GB
                keep_ = {k_: v.cpu().clone() for k_, v in ema.module.state_dict().items()}
                ema.module.load_state_dict(slow)
                evaluate(ema.module, "ema2")
                ema.module.load_state_dict(keep_)
            ck = {"m": m.state_dict(), "ema": ema.module.state_dict(), "opt": opt.state_dict(), "step": step, "t": t_train, "ev": e,
                  "best_s" if SELECT == "struct" else "best": best}
            if PG:
                ck["critic"], ck["copt"] = crit.state_dict(), copt.state_dict()
            if slow is not None:
                ck["ema2"] = slow
            torch.save(ck, f"{OUT}/last.pt")
            if e == best:
                torch.save(ck, f"{OUT}/best.pt")
            print(f"save step {step} (best {best:.4f})", flush=True)
            torch.cuda.empty_cache()  # the eval's draws fragment the cache; G10e and G10f both OOM'd the step after
            t0 = time.time()
    print("train done", flush=True)


def weights(path):
    """-> the raw weights. EMA 0.9999 over ~26k steps is still 7% the init at the end (0.9999^26000): DiT's decay
    assumes 400k+ steps, and G10c's EMA eval at 40 min read FD32 58.2 against raw 48.9. best.pt is chosen on the EMA's
    loss, which only falls as the init washes out, so it is the latest save and its raw weights the newest."""
    import torch
    return torch.load(path)[os.environ.get("WEIGHTS") or ("ema" if EMA < 0.9999 else "m")]  # WEIGHTS=ema2 for the slow one


def bench():
    import torch
    dev = "cuda"
    m = net().to(dev).eval()
    m.load_state_dict(weights(f"{OUT}/best.pt"))
    b = setup(dev, Text(dev), Dino(dev) if REG else None)
    share = lambda t: float((t[..., 1] != N.U).float().mean())
    keep = {}
    for cfg in sys.argv[2:] or ["1.0"]:
        t0 = time.time()
        ims, two2 = draw_bench(m, b, float(cfg))
        keep[cfg] = ims
        r = b["suite"].full(ims)
        print(f"cfg {cfg} {time.time() - t0:.0f} s, 2 px mixed {share(two2):.3f}, "
              + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
        pickle.dump(keep, open(f"{OUT}/bench.pkl", "wb"))
        r = b["suite"].full(draw_bench(m, b, float(cfg), t0=FT0)[0])
        print(f"finish t0 {FT0} cfg {cfg}, " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in r.items()), flush=True)
    from PIL import Image
    Image.fromarray(np.concatenate([np.concatenate([np.asarray(a)[..., :3] for a in v[:8]], 1) for v in (b["real"], *keep.values())], 0)).resize(
        (8 * 128 * 3, (1 + len(keep)) * 128 * 3), Image.NEAREST).save(f"{OUT}/sheet.png")
    print("bench done", flush=True)


def check():
    """encode -> decode is the identity on real two-token maps, inside the scene; the net keeps shapes."""
    import torch
    maps = pickle.load(open(f"{SRC}/data.pkl", "rb"))["maps"][:4]
    pv = torch.from_numpy(np.load(f"{SRC}/pals.npy", mmap_mode="r")[:4].astype(np.float32))
    tk, ins, geo = canvas(maps, np.random.default_rng(0))
    assert ((geo[:, :2] >= 0) & (geo[:, :2] < 1)).all()
    x, ins = N.two(torch.from_numpy(tk), 2), torch.from_numpy(ins[:, ::2, ::2].copy())
    y = decode(encode(x, pv), pv)
    print(f"round trip inside the scene: a {float((y[..., 0] == x[..., 0])[ins].float().mean()):.4f}, "
          f"b {float((y[..., 1] == x[..., 1])[ins].float().mean()):.4f}")
    globals().update(D=48, DEPTH=1, REPA_AT=1)
    m = net()
    w = torch.randn(4, 64, 1152)
    w[:, 12:] = 0
    g5 = torch.from_numpy(np.concatenate([geo, np.full((4, 1), 0.7, np.float32)], 1))
    args = (encode(x, pv), ins, torch.rand(4), torch.randn(4, 1152), w, pv, torch.tensor([1., 1, 0, 1]), g5)
    m.eval()
    with torch.no_grad():
        sc = m(*args, x1=True)
        v, h = m(*args, sc, feat=True)
    assert v.shape == (4, 7, L, L) and h.shape == (4, (L // P) ** 2, 768) and torch.isfinite(v).all()
    assert torch.allclose(sc, m.x1), "eval E[x1] and the sampler's self-condition agree"
    g = tgrid(50)
    assert abs(float(g[0])) < 1e-6 and abs(float(g[-1]) - 1) < 1e-6 and bool((g[1:] > g[:-1]).all())
    print("check ok")


if __name__ == "__main__":
    {"train": train, "bench": bench, "check": check, "cache": cache}[sys.argv[1]]()
