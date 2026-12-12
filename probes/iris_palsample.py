"""[pad.gen is the live code since 2026-11-04; this file is the measurement that chose its pieces.]
Gate 5: the grid and the palette built into the sampler, not snapped on
after it. Gate 4 (§ 14jv) found the trunk would not read a palette from tokens,
but the `mse` LoRA already draws pixel art from a prompt. FlowDPM-Solver++ is a
data-prediction solver: every step is a function of the model's x0 estimate. So
the constraint goes there. Each step's x0 is replaced by its projection:

* onto the grid: the k x k block mean, upsampled NEAREST. Every x_t the model
  then sees is heading to a native-grid image, from t = 1;
* onto a palette, from T_FIT: N colours fitted by k-means to that step's
  native x0, refitted by one Lloyd step per solver step until T_FREEZE, then
  fixed. Each pixel goes to its nearest colour. The model keeps painting, so
  the drawing adapts to the palette, which a snap afterwards cannot do.

The last update is x <- x0, so the output is the projection itself: on the
grid and on N colours by construction, with no clean-up step.

Arms, on the same noise and prompts:
* `snap`: the plain sampler, block median, then the same k-means to N. The
  control, and the owner's win rule's "MSE + LoRA snapped";
* `grid`: grid projection only, then the k-means snap;
* `pal`: grid and palette projection (the arm);
* `given`: the palette is a real <= N-colour crop's, fixed from T_FIT, which
  is the swap test gate 4 failed: on-palette is 1 by construction, so the
  question is whether it still draws.

Each output is read by SigLIP2 -> medium's P(pixel art) and the pref ridge,
and by the isolated-pixel share (a pixel no 8-neighbour shares: snap noise,
where a checkerboard dither is not isolated). The arm must beat `snap` on
pref, paired over prompts x seeds, or tie it within 0.05 and halve the
isolated share.

    ./gpu-job.sh iris-palsample env -u PYTHONPATH PYTHONPATH=$PWD sh -c \
        '.venv/bin/python probes/iris_palsample.py && .venv/bin/python probes/iris_palsample.py --score'
"""
import json
import os
import sys
import time

import numpy as np

from pad import util
from probes.iris_head import NATIVE, K, crops
from probes.iris_lora import CFG, SAMPLE_STEPS, SHIFT, TARGETS
from probes.iris_lora import OUT as LORA_OUT
from probes.iris_roundtrip import config, load
from probes.pixcolor import from_oklab, kmeans, lloyd, nearest, oklab, potts  # noqa: F401  (re-exported)

# The deployed sampler (docs/generation/past-ddo.md), so a run line names only what it changes; an explicit
# variable still wins. Potts and chroma run here, not as score_d128's two offline passes and re-embed.
# 25 steps is 50's equal at half the time on drawn128 (SigLIP 0.813 / pixel 0.579 against 0.827 / 0.603), and
# TRIM is not deployed: its pixel critic read 0.693 on the same seeds (chain-af).
DEPLOY = {"STEPS": "25", "LORA": "scratchpad/iris_x0_ddo/last.pt", "SEEDS": "1", "ARMS": "pal", "PALFIT": "resid", "T_FIT": "0.2",
          "T_FREEZE": "0.1", "NCOL": "prompt", "CFG": "3", "STYLE_CFG": "6", "POTTS": "0.006,0.0015", "CHROMA": "0.8",
          # int8 base (iris_roundtrip.load): DUO trains on it (bf16 plus the critics passes the card), and its hourly
          # draws inherited it from the driver's environment from hour 3 on (hours 1-2, the CFG 1 checks and the DDO
          # baseline drew bf16), so the benched model was int8 already
          "QUANT": "int8",
          # reals use under 0.75 of their stated cap 26% of the time, our draws 3%: hour 12 at 0.8 / 128 against
          # 1 / 64 was pixel -0.049 [-0.081, -0.019], SigLIP -0.009 [-0.023, +0.004], cos +0.001 (past-ddo.md)
          "NCOL_SCALE": "0.8", "RICH": "128", "TWIN": "3"}
if os.environ.get("PRESET") == "deploy":
    for k, v in DEPLOY.items():
        os.environ.setdefault(k, v)
OUT = os.environ.get("IRIS_PALSAMPLE_OUT", "scratchpad/iris_palsample")
N_COLORS = int(os.environ.get("N_COLORS", "16"))
# One count for every prompt gave every fake 15-16 colours, where the bench's reals
# use 14 under "crisp" shading, 25 untagged and 44.5 under "soft" (2026-10-22): a
# ramp cannot be drawn in 16, and a flat drawing spends its spare centres on edge
# blends. "real" is the oracle (the matched real's own count, the ceiling of any
# rule); "prompt" reads the budget the style line already states ("at most 32
# colours", "a rich palette" = 64), which the sampler ignored; "tol:<eps>" grows k
# until the mean Oklab residual is under eps.
NCOL = os.environ.get("NCOL", "")
NCOL_SCALE, RICH = float(os.environ.get("NCOL_SCALE", "1")), int(os.environ.get("RICH", "64"))
CFG = float(os.environ.get("CFG", CFG))  # gate 6 sweeps it: a caption LoRA can want a different guidance
# swept too: fakes on >= 144 px canvases draw half their reals' foreground edges and small ones nearly
# match, which a fixed shift across a 3x range of pixel counts could cause (§ 14jx)
SAMPLE_STEPS, SHIFT = int(os.environ.get("STEPS", SAMPLE_STEPS)), float(os.environ.get("SHIFT", SHIFT))
T_FIT, T_FREEZE = float(os.environ.get("T_FIT", "0.5")), float(os.environ.get("T_FREEZE", "0.2"))
# DDIM-eta for a flow: each step re-noises x0 to the next t with sqrt(1-eta^2) of the
# implied noise and eta of fresh. The deterministic solver drew 0.007 dither under a
# "dithered" tag whose reals have 0.090, and 57% of the reals' edge density: an ODE
# under CFG lands on the mean drawing, and fresh noise is what lets texture survive.
ETA = float(os.environ.get("ETA", "0"))
# SIGMAS="1,0.938,0.833,0.625": a few-step distill's own schedule (Iris-3B Turbo's distill.yaml), one forward per
# level and no CFG, as iris3b.sampling.generate_few_step: x0 is re-noised with the noise it implies, and the last
# level's x0 is the image. Run with CFG=1 and no STYLE_CFG: guidance is in the weights.
# K_SIDE=1024: each prompt's K picked so its canvas is ~1024^2. Turbo is distilled at 1024^2 only and draws noise
# on deploy's K 2 canvases (256-384 px); at K 6 the same prompts are clean (2026-11-09, 4 prompts by eye).
K_SIDE = int(os.environ.get("K_SIDE", "0"))
SIGMAS = [float(v) for v in os.environ["SIGMAS"].split(",")] if os.environ.get("SIGMAS") else None
# Autoguidance (Karras et al. 2024): the guidance direction is the main LoRA against a weaker one on the
# same caption, not against the null caption. CFG's direction also carries "be more typical of the caption",
# which is a simplification, and CFG 3 is the suspect for the flat interiors (TODO 160). AG is the weak
# LoRA's checkpoint; CFG keeps its role as the guidance weight.
AG = os.environ.get("AG")
# Guidance only for t in CFG_T (Kynkäänniemi et al. 2024): at high noise it trades variety for a
# template, which is what fakes with more background and bigger blobs than their reals look like.
CFG_T = tuple(float(v) for v in os.environ.get("CFG_T", "0,1").split(","))
# CFG 3 draws 1.4-1.5x its matched real's Oklab chroma in 81-88% of pairs, and that is most of
# what the pixel critic reads: DDO round 1's fakes at chroma x0.8 bench 0.467 against 0.674
# (probes/critic_why.py, docs/generation/detail-without-a-fight.md). RESCALE is Lin et al. 2024's
# fix for guidance overshoot: the guided v's std pulled back to the conditional's, mixed by phi.
# CHROMA scales the finished image's chroma in Oklab, after the palette, so the count stays.
RESCALE = float(os.environ.get("RESCALE", "0"))
CHROMA = float(os.environ.get("CHROMA", "1"))
# The style paragraph (the caption's last: "Dithered shading, ... at most 8 colours") gets its own
# guidance weight, as composable diffusion does per concept (Liu et al. 2022, arXiv 2206.01714) and
# InstructPix2Pix per condition (Brooks et al. 2023): null -> caption without it at CFG, then -> the
# whole caption at STYLE_CFG, so STYLE_CFG = CFG is plain CFG. Dither followed its prompt at rho
# +0.24, and the `dith` projection on tagged prompts drew less of it than `pal` (TODO 169).
STYLE_CFG = float(os.environ["STYLE_CFG"]) if os.environ.get("STYLE_CFG") else None
# SPLIT="t:LORA:PROMPTS.json[:CFG:STYLE]": below noise level t, the second adapter, prompt set and guidance take
# over the same trajectory. Layout is set in the noisy steps and the pixel format in the clean ones, and the PLAN
# LoRA that composes best loses the format deploy keeps (docs/generation/plan-compose-paint.md § 9); § 6's
# two-pass did the same through a decode and a re-noise and paid +0.30 pixel for it. Needs STYLE_CFG.
SPLIT = os.environ.get("SPLIT")
# POTTS="soft,any": the finished image re-assigned on its own palette under a Potts prior (ICM,
# Besag 1986), a neighbour pair costing `soft` when its colours differ by under SOFT and `any`
# when they differ at all. k-means on a smooth drawing spends colours along its gradients, so
# close shades sit side by side: soft share 0.25 at k 16 and 0.53 at the prompt's budget,
# against the reals' 0.10 at 25 colours. Offline on DDO r1, "0.006,0.003" brought the soft share,
# speckle and run length to the reals' (probes/potts_offline.py, TODO 171). Without `any`, pixels
# escape a soft pair by jumping to a far colour, which is speckle.
POTTS = tuple(float(v) for v in os.environ["POTTS"].split(",")) if os.environ.get("POTTS") else None
# TWIN=dE: the finished image's colours closer than dE (CIELAB) merged into their commonest member, last in finish() so
# the critics judge it too (rollout_deploy scores ps.finish). k-means leaves near-identical twins that draw thin contour
# lines across flat areas. Complete linkage, so a gradient is not chained into one colour. Re-finishing DUO hour 17
# (past-ddo.md): dE 3 pixel -0.012 [-0.052, +0.027], SigLIP -0.009 [-0.017, -0.002], named -0.076 [-0.118, -0.039],
# median colours 48.5 -> 26 (reals 34.5); dE 2 was -0.003 / -0.004 / -0.047. Bench dither rho fell 0.25 -> 0.09, but
# not because dither went: asked-for dither rose, and the unasked rose past the reals' (0.0031 -> 0.0147 vs 0.0042) as
# near-shade checkers already in the drawing became exact ones. Holding dither prompts out took rho to -0.004.
TWIN = float(os.environ.get("TWIN", "0"))
# DITHER_HOLD=1: Potts keeps the drawing's 2x2 checkers on prompts that ask for dither. Its smoothness term
# erases a checker, which disagrees with all four neighbours: deploy on drawn128 draws 0.0016 dither against
# the reals' 0.0052, and 0.0131 without Potts. Held on tagged prompts only, requested dither tripled with
# every critic unmoved (TODO 169); held everywhere, unprompted sky checkers come back.
# DITHER_HOLD=all holds them on every prompt: no scene128 prompt carries the tag (the cut is 0.02), yet its
# reals' dither is 0.0039 against deploy's 0.0009, so the tagged-only hold cannot reach the scene gap.
DITHER_HOLD = os.environ.get("DITHER_HOLD", "")
# SDEdit from the matched bench's own real, noised to t0, sampled down (first-order, deterministic).
# Detail recovered from 0.3 but not 0.7 puts the loss at high t (composition); lost from 0.3 too
# puts it in the low-t field or the projection (docs/generation/detail-without-a-fight.md).
SDEDIT = float(os.environ["SDEDIT"]) if os.environ.get("SDEDIT") else None
# GUIDE=<step>: critic guidance in SigLIP2's own space. Best-of-4 by SigLIP's real/fake head moved the bench only
# 0.820 -> 0.754 (past-ddo.md § (c)), so the gap sits in every seed and has to change along the trajectory. A
# logistic head (GUIDE_HEAD, probes/siglip_head.py, fitted on non-bench reals and fakes) is pushed up on the native
# block image of x0 for GUIDE_T's band, one normalised gradient step of GUIDE (RMS, in [-1, 1] units) per solver call
GUIDE = float(os.environ.get("GUIDE", "0"))
GUIDE_T = tuple(float(v) for v in os.environ.get("GUIDE_T", "0.3,0.9").split(","))
GUIDE_HEAD = os.environ.get("GUIDE_HEAD", "scratchpad/sguide/head.npz")
# SDEDIT_FROM=other starts each job from a training real of its bench real's size instead. Paired, C2ST is
# void (each fake is graded against the real it came from, SigLIP 0.11); unpaired, SigLIP by t0 says which
# half of the trajectory the scene critic's gap is laid down in.
SDEDIT_FROM = os.environ.get("SDEDIT_FROM", "paired")
# SDEDIT_FROM=<picks.json> starts from a retrieved real's SDEDIT_POOL-block layout (docs/generation/plan-compose-paint.md)
SDEDIT_POOL = int(os.environ.get("SDEDIT_POOL", "8"))
# the blocks' hard edges survive t 0.7 as 8 px flat squares (imgplan0.7: pool8 0.790 -> 0.699 but ident 0.971);
# SDEDIT_BLUR=1 hands over the same layout as a Gaussian low-pass (sigma SDEDIT_POOL/2), which has no edge to keep.
# A plan, not a measurement, so a smoothing filter is the point here
SDEDIT_BLUR = os.environ.get("SDEDIT_BLUR") == "1"
SEEDS = int(os.environ.get("SEEDS", "3"))
# REUSE=<an earlier OUT>: its (prompt, seed) jobs are copied, not re-drawn. The 64 bench is bench256's
# prefix (probes/bench256.py) and each job's noise is seeded by (prompt, seed) alone, so a 64 arm run with
# identical settings is a quarter of the certification run already drawn; nothing checks the settings match.
REUSE = os.environ.get("REUSE")
# LIE="lo,hi,d": for lo < t < hi the network is told t (1 - d), so it reads less of x_t as noise and
# commits more of it to the drawing (the "lying sigma" detail trick; Epsilon Scaling's exposure-bias
# fix, Ning et al. 2024, is the same correction made on the output). Luminance hf is 0.099 at CFG 2 +
# Potts against the reals' 0.143, decided above t 0.5: SDEdit from a real at t0 <= 0.7 recovers it.
LIE = tuple(float(v) for v in os.environ["LIE"].split(",")) if os.environ.get("LIE") else None
# CADS="tau1,tau2,s" (Sadat et al. 2024, arXiv 2310.17347): the caption's embedding noised above tau1 and
# pure noise at tau2, rescaled to its own token statistics. Guidance stays on throughout: every interval
# that dropped it above t 0.84 washed the samples out (detail-without-a-fight.md), while CADS keeps a
# guided direction and only loosens what it points at. DDO r1 x0.8's PRDC recall is 0.770, under the
# real-vs-real band [0.793, 0.889].
CADS = tuple(float(v) for v in os.environ["CADS"].split(",")) if os.environ.get("CADS") else None
# The encoder pads every caption to 300 tokens and the trunk's attention takes no mask, so the padding is
# attended to. The base trained that way; the LoRA trained on real tokens only (iris_caption.encode).
TRIM = os.environ.get("TRIM") == "1"
# FDG="lo,hi,sigma" (Sadat et al. 2025, arXiv 2506.19713): the guidance delta split by a Gaussian of
# sigma native pixels, its low band scaled by lo and its high band by hi. Their ablation puts
# saturation and lost recall on the low band's weight and precision on the high band's. Ours has
# both halves: CFG 3 + STYLE_CFG 6 + Potts needs chroma x0.8 (1.27x the reals' without it) while
# luminance hf is 0.109 against 0.143 (its PRDC is inside the real-vs-real band). Guiding v
# bandwise is guiding x0 bandwise, since x0 = x_t - t v and every branch shares x_t.
FDG = tuple(float(v) for v in os.environ["FDG"].split(",")) if os.environ.get("FDG") else None
# APG=eta (Sadat et al. 2025, arXiv 2410.02416): the guidance delta g - c split against the caption's x0
# prediction, its parallel part kept at eta. Their Fig. 2 puts saturation on that part (a gain on the
# image) and the quality gain on the orthogonal one; ours draws 1.4-1.5x the reals' chroma at CFG 3,
# patched after the fact by CHROMA 0.8. Their rescale and reverse momentum are not ported.
APG = float(os.environ["APG"]) if os.environ.get("APG") else None
BATCH = 4
PROMPTS = ["pixel art sprite of a knight in armour", "pixel art forest tile",
           "pixel art icon of a red potion bottle", "pixel art portrait of a girl with long black hair",
           "pixel art cozy bedroom interior at night", "pixel art landscape with mountains and a lake at sunset",
           "pixel art city street in the rain with neon signs", "pixel art cat sitting on a windowsill",
           "pixel art dragon breathing fire", "pixel art spaceship flying over a planet",
           "pixel art treasure chest full of gold coins", "pixel art small house in a snowy village"]
# the same twelve in the shape of the Qwen3-VL captions gate 6's LoRA trained on
# (subject, then view and dominant colours); its prompts are those, not tag soup
QWEN = ["A knight in armour standing with a sword.\n\nSide view, pixel art, with dominant gray, silver, and blue.",
        "A forest floor tile with grass and small stones.\n\nTop-down view, pixel art, with dominant greens and browns.",
        "A red potion in a glass bottle.\n\nFront-facing, pixel art, with dominant red, white, and brown.",
        "A girl with long black hair.\n\nFront-facing, pixel art, with dominant black, beige, and pink.",
        "A cozy bedroom at night with a bed and a lamp.\n\n3/4 view, pixel art, dominated by purple, blue, and yellow.",
        "Mountains above a lake at sunset.\n\nSide view, pixel art, with dominant orange, purple, and blue.",
        "A city street in the rain with neon signs.\n\n3/4 view, pixel art, dominated by blue, pink, and black.",
        "A cat sitting on a windowsill.\n\nSide view, pixel art, with dominant orange, brown, and blue.",
        "A dragon breathing fire.\n\nSide view, pixel art, with dominant green, red, and orange.",
        "A spaceship flying over a planet.\n\nSide view, pixel art, dominated by black, blue, and white.",
        "A treasure chest full of gold coins.\n\nFront-facing, pixel art, with dominant brown, gold, and yellow.",
        "A small house in a snowy village.\n\n3/4 view, pixel art, with dominant white, blue, and brown."]
if os.environ.get("QWEN") == "1":
    PROMPTS = QWEN
SIZES = None
if os.environ.get("PROMPTS_JSON"):  # ad hoc prompts for a look, not a bench
    with open(os.environ["PROMPTS_JSON"]) as fh:
        PROMPTS = json.load(fh)
    # [caption, h, w] entries draw each prompt at its real image's native size, so a
    # critic comparing them with the real images cannot win on the canvas alone
    if PROMPTS and isinstance(PROMPTS[0], list):
        PROMPTS, SIZES = [c for c, _, _ in PROMPTS], [(h, w) for _, h, w in PROMPTS]
        # one prompt's seeds only: they share its canvas and budget (tol: fits k per image, so it stays at 1)
        BATCH = 1 if NCOL.startswith("tol:") else int(os.environ.get("SEED_BATCH", "4"))
# REFS=k (TODO 176, R1): each prompt draws with up to k pool images its head scores >= iris_refs.THRESH shown in
# context. The pool is the LoRA's training set less the bench's reals (BENCH/real_ids.json, in prompt order), their
# dupe_edges and anything at cos >= 0.9 to them; needs a REFS-trained LoRA and SIZES' one prompt per batch.
REFS = int(os.environ.get("REFS", "0"))
ARMS = tuple(os.environ.get("ARMS", "snap,grid,pal,given").split(","))
# a sweep reruns only its arms; snap comes from gate 5's run, which drew the same noise
BASE = "scratchpad/iris_palsample"
LAB = os.environ.get("LAB", "1") == "1"  # cluster and assign in Oklab, where a distance is a seen difference
# GIVEN_REFINE (owner, 2026-11-03): the given arm's palette keeps moving with the drawing until T_FREEZE, as the
# fitted arm's does, instead of freezing at T_FIT. "lloyd": one Lloyd step from the head's colours, so they drift to
# what is drawn; "repick": the n colours are chosen again from PAL_HEAD's candidates, so a detail that needs a new
# colour can take one and every colour stays a head colour. The head's pixel gap to the fit read +0.218, +0.041,
# +0.057, +0.017, +0.176 over hours 26-30, a frozen palette the drawing cannot argue with being one reading.
# Deploy's T_FIT=0.2, T_FREEZE=0.1 holds one solver step at 25 steps (t=0.143, the fit itself), so a refine needs
# T_FIT=0.5 (five steps) to do anything: at 0.2 repick was byte-identical to the frozen head (hour 32).
GIVEN_REFINE = os.environ.get("GIVEN_REFINE", "")
GIVEN = os.environ.get("GIVEN", "donor")  # "real": the given arm takes the SDEDIT real's palette; "head": the LoRA's own
# PAL_SLOTS = RICH: the largest budget a style line asks for. The head orders its slots, so a k-colour prompt takes the
# first k; trained on every budget at once (iris_caption PAL_HEAD), the order is the one that serves all of them.
PAL_SLOTS = 128


def pal_head():
    """(b, 2560) caption vector (token- and layer-mean of Iris's text states) -> (b, PAL_SLOTS, 3) raw; tanh is [-1, 1]
    sRGB. The palette chosen with the drawing (TODO 180): k-means on a smooth draft cut ragged near-identical bands,
    the crop critic's surest tell, and nothing upstream of the snap could learn to avoid it."""
    import torch
    return torch.nn.Sequential(torch.nn.LayerNorm(2560), torch.nn.Linear(2560, 1024), torch.nn.GELU(),
                               torch.nn.Linear(1024, PAL_SLOTS * 3), torch.nn.Unflatten(-1, (PAL_SLOTS, 3)))


# a soft drawing's edges are mixtures of the colours either side; k-means over them
# spends centres on in-between shades. Fitting interiors, then adding the edge colours
# interiors explain worst, recovered blurred real palettes better on all three, paired
# over 143 held-out images at sigma 0.9: true->fit distance -0.0041 [-0.0061, -0.0019]
# of 0.0426, invented colours -0.0054 [-0.0071, -0.0038] of 0.0355, lightness spread
# kept 0.939 against 0.862 (probes/palfit.py)
PALFIT = os.environ.get("PALFIT", "all")


def interior(lab):
    """lab (b, h, w, 3) -> (b, h*w/2, 3), each image's lower-gradient half."""
    import torch
    g = torch.zeros(lab.shape[:3], device=lab.device)
    g[:, 1:-1] += (lab[:, 2:] - lab[:, :-2]).norm(dim=-1) ** 2
    g[:, :, 1:-1] += (lab[:, :, 2:] - lab[:, :, :-2]).norm(dim=-1) ** 2
    b = len(lab)
    keep = g.reshape(b, -1).topk(g[0].numel() // 2, largest=False).indices
    return torch.gather(lab.reshape(b, -1, 3), 1, keep[..., None].expand(-1, -1, 3))


def fit(lab, n):
    """lab (b, h, w, 3) -> (b, n, 3) palette, by PALFIT."""
    import torch
    flat = lab.reshape(len(lab), -1, 3)
    if PALFIT == "all":
        return kmeans(flat, n)
    inner = interior(lab)
    c = kmeans(inner, n - 4)
    for _ in range(4):
        far = torch.cdist(flat, c).min(-1).values.argmax(-1)
        c = torch.cat([c, flat[torch.arange(len(flat)), far][:, None]], 1)
    return lloyd(inner, c)


def budget(prompt):
    """The colour count a style line asks for (iris_caption.tag), else N_COLORS."""
    import re
    m = re.search(r"at most (\d+) colours", prompt)
    # "at most" is a cap and every draw spent all of it (scene128, s128_k2_ddo: reals' medians 7/12/26 under
    # caps 8/16/32, draws 8/16/32), while "rich palette" reals use a median 131 colours against our 64
    return max(2, round(int(m[1]) * NCOL_SCALE)) if m else RICH if "rich palette" in prompt else N_COLORS


TOL_KS = (6, 8, 12, 16, 24, 32, 48, 64)
RESID = []  # NCOL=real: [real k, residual at each TOL_KS] per trajectory


def fit_tol(lab, eps, ks=TOL_KS):
    """The smallest k in ks whose palette leaves a mean Oklab residual under eps."""
    import torch
    flat = lab.reshape(len(lab), -1, 3)
    for k in ks:
        c = fit(lab, k)
        if torch.cdist(flat, c).min(-1).values.mean() <= eps:
            break
    return c


def cads(e, msk, t, gen, tau1, tau2, s):
    """e (b, L, ...) caption tokens, msk (b, L): e at t <= tau1, noise at t >= tau2, each row
    rescaled to the mean and std of its own valid tokens (the paper's psi = 1)."""
    import torch
    g = min(max((tau2 - t) / (tau2 - tau1), 0.0), 1.0)
    if g == 1:
        return e
    x = e.float().flatten(2)  # Iris's captions are (b, L, 12, 2560), one row per encoder layer
    y = g ** 0.5 * x + s * (1 - g) ** 0.5 * torch.randn(x.shape, generator=gen, device=x.device)
    w = msk[..., None].float()
    n = w.sum((1, 2), keepdim=True) * x.shape[-1]

    def stats(a):
        mu = (a * w).sum((1, 2), keepdim=True) / n
        return mu, (((a - mu) ** 2 * w).sum((1, 2), keepdim=True) / n).sqrt()
    (mx, sx), (my, sy) = stats(x), stats(y)
    return ((y - my) / sy * sx + mx).reshape(e.shape).to(e.dtype)


def fdg(d, lo, hi, sigma):
    """Guidance delta d (b, 3, H, W) on the K-upsampled grid -> lo x its low band + hi x the rest."""
    from torchvision.transforms.functional import gaussian_blur
    s = sigma * K
    low = gaussian_blur(d, 2 * round(3 * s) + 1, s)
    return lo * low + hi * (d - low)


def apg(c, g, xt, t, eta):
    """Velocities c (caption) and g (guided), x_t, t (b,) -> g with the part of g - c parallel to the
    caption's x0 = x_t - t c scaled by eta. x0 = x_t - t v for every branch, so the delta in x0 is -t
    times the delta in v and the projection can be taken on v."""
    import torch
    d = (g - c).float()
    x0 = (xt - t.view(-1, 1, 1, 1) * c).float().flatten(1)
    x0 = torch.nn.functional.normalize(x0, dim=1).view_as(d)
    par = (d * x0).sum((1, 2, 3), keepdim=True) * x0
    return (c + d - (1 - eta) * par).to(g.dtype)


def match(own, given):
    """(b, n, 3) own and given Oklab palettes -> (b, n, 3): each own colour
    replaced by the given colour that a one-to-one assignment pairs it with.
    `given`'s nearest-colour assignment sent every mid-tone to the palette's
    nearest grey and cost -0.495 pref (§ 14jw); matched on lightness *rank*
    (each palette's L stretched to [0, 1]), the drawing's shading order
    survives any palette. Repeats in `given` allow a many-to-one map."""
    import torch
    from scipy.optimize import linear_sum_assignment

    def stretch(p):
        lo, hi = p[..., :1].min(1, keepdim=True).values, p[..., :1].max(1, keepdim=True).values
        return torch.cat([(p[..., :1] - lo) / (hi - lo).clamp(min=1e-6), p[..., 1:]], -1)
    a, g = stretch(own), stretch(given)
    cost = ((a[:, :, None, :1] - g[:, None, :, :1]) ** 2).sum(-1) + 0.5 * ((a[:, :, None, 1:] - g[:, None, :, 1:]) ** 2).sum(-1)
    out = torch.empty_like(own)
    for j, c in enumerate(cost.cpu().numpy()):
        r, k = linear_sum_assignment(c)
        out[j, r] = given[j, k]
    return out


def pick(own, given):
    """(b, n, 3) own and (b, m >= n, 3) given Oklab palettes -> (b, n, 3): n distinct given colours, one per own
    colour, by a one-to-one nearest assignment. PAL_HEAD's 128 candidates: cut from the front to the prompt's budget
    they kept the commonest greys and dropped the accents, so hour 25's mushrooms, penguins and octopi drew grey
    (pixel +0.141 [+0.055, +0.223] against the fit). The drawing chooses its hues here; the colours stay the
    head's, and gather keeps their gradient."""
    import torch
    from scipy.optimize import linear_sum_assignment
    cost = torch.cdist(own.float(), given.float()).detach().cpu().numpy()
    idx = torch.stack([torch.from_numpy(linear_sum_assignment(c)[1]) for c in cost]).to(given.device)  # rows come back sorted
    return torch.gather(given, 1, idx[..., None].expand(-1, -1, 3))


# Ordered dither as a projection: a pixel whose tone lies between two palette
# colours of one ramp takes one of the two by a threshold matrix at absolute
# coordinates, so the phase is shared by the whole image and nothing speckles.
# Nearest-colour turned the model's smooth tones into ramps of near-identical
# colours instead - 0.29-0.42 soft steps against real art's 0.025 (§ 14jx).
PATTERNS = {"bayer2": [[0, 2], [3, 1]],
            "bayer4": [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
            "lines": [[0], [1]]}
# real gated art: of 602k mixed two-colour ramp windows the checker is 7.6%, the
# quarter grid 6.8%, stripes 5.4% and their seams most of the rest - bayer2's levels;
# bayer4's in-between levels barely occur (scratchpad/dither_vocab/mine.py)
PATTERN = os.environ.get("PATTERN", "bayer2")
NEAR = float(os.environ.get("DITHER_NEAR", "0.35"))  # Oklab: a pair further apart is two colours, not a ramp
EDGE = float(os.environ.get("DITHER_EDGE", "0.06"))  # 3x3 L std above which a pixel is an edge, never dithered


def ordered(lab, pal, pattern=PATTERN):
    """lab (b, h, w, 3) Oklab, pal (b, n, 3) -> (b, h, w, 3) on the palette, mixed
    pixels ordered-dithered between their bracketing pair."""
    import torch
    import torch.nn.functional as F
    b, h, w, _ = lab.shape
    x = lab.reshape(b, -1, 3)
    ia = torch.cdist(x, pal).argmin(-1)
    a = torch.gather(pal, 1, ia[..., None].expand(-1, -1, 3))
    v = pal[:, None] - a[:, :, None]  # (b, m, n, 3): from each pixel's nearest to every colour
    vv = (v * v).sum(-1)
    al = (((x - a)[:, :, None] * v).sum(-1) / vv.clamp(min=1e-8)).clamp(0, 1)
    d = (x[:, :, None] - (a[:, :, None] + al[..., None] * v)).norm(dim=-1)
    d = torch.where((vv > 1e-8) & (vv <= NEAR ** 2), d, torch.full_like(d, float("inf")))
    db, ib = d.min(-1)
    alpha = torch.gather(al, 2, ib[..., None])[..., 0]
    bb = torch.gather(pal, 1, ib[..., None].expand(-1, -1, 3))
    m = torch.tensor(PATTERNS[pattern], dtype=lab.dtype, device=lab.device)
    thr = ((m + 0.5) / m.numel()).repeat(-(-h // m.shape[0]), -(-w // m.shape[1]))[:h, :w].reshape(1, -1)
    L = lab[..., 0][:, None]
    std = (F.avg_pool2d(L * L, 3, 1, 1, count_include_pad=False) - F.avg_pool2d(L, 3, 1, 1, count_include_pad=False) ** 2)
    flat = std.clamp(min=0).sqrt().reshape(b, -1) < EDGE
    # a mix explains the pixel better than its nearest colour, and it is not on an edge
    mix = flat & (db < 0.5 * (x - a).norm(dim=-1))
    take = mix & (alpha > thr)
    return torch.where(take[..., None], bb, a).reshape(b, h, w, 3)


PROJECTED = ("pal", "given", "match", "dith", "render", "rloop")
RENDER = os.environ.get("RENDER", "scratchpad/pix_render/best.pt")
_refiner = []


def refine(lab, pal):
    """lab (b,h,w,3) Oklab -> (b,h*w,3) palette colours, decoded by probes/pix_render."""
    import torch

    from probes import pix_render
    if not _refiner:
        _refiner.append(pix_render.load(RENDER).to(lab.device))
    b = len(lab)
    with torch.autocast("cuda", enabled=False):
        idx = pix_render.render(_refiner[0], lab.float().permute(0, 3, 1, 2).contiguous(), pal.float())
    return torch.gather(pal, 1, idx.reshape(b, -1, 1).expand(-1, -1, 3))


_HEAD = []


def siglip_guide(x0):
    """x0 moved one normalised step up the SigLIP2 real/fake head, on its native K x K block image.

    The input path is embed's: integer NEAREST to at least 384 (caption.prepare), then the processor's
    bilinear resize to 384 x 384, which in [-1, 1] needs no further normalisation (SigLIP's mean and std are 0.5)."""
    import torch
    import torch.nn.functional as F

    from pad import embed
    if not _HEAD:
        z = np.load(GUIDE_HEAD)
        # the vision tower alone, frozen: the whole model beside Iris's 7.8 GB passed the 12 GB card on its first backward
        vis = embed._load("siglip2")[0]
        embed._loaded.clear()
        vis = vis.vision_model.requires_grad_(False)
        torch.cuda.empty_cache()
        _HEAD.extend([vis, torch.from_numpy(z["w"]).cuda().float(), float(z["b"])])
    model, w, _ = _HEAD
    nat = F.avg_pool2d(x0, K).detach().requires_grad_(True)
    k = max(1, -(-384 // max(nat.shape[2:])))
    with torch.enable_grad():
        im = F.interpolate(nat.repeat_interleave(k, 2).repeat_interleave(k, 3).clamp(-1, 1), (384, 384),
                           mode="bilinear", antialias=True, align_corners=False)
        f = F.normalize(model(pixel_values=im.half()).pooler_output.float(), dim=-1)
        (g,) = torch.autograd.grad((f @ w).sum(), nat)
    g = g / g.flatten(1).pow(2).mean(1).sqrt().clamp_min(1e-12).view(-1, 1, 1, 1)
    return x0 + GUIDE * F.interpolate(g, scale_factor=K, mode="nearest")


def make_solver(fn, arm, given=None, n=N_COLORS):
    import torch
    import torch.nn.functional as F
    from iris3b.flow.solver import FlowDPMSolver

    class Projected(FlowDPMSolver):
        pal = cand = None

        def _pred_x0(self, x, t, cond, uncond):
            return self.project(super()._pred_x0(x, t, cond, uncond).float(), t).to(x.dtype)

        def project(self, x0, t):
            """The model's x0 onto the grid, and from T_FIT onto the palette. Its own method so DUO's rollout
            (iris_caption ADT_DEPLOY) draws through this code and not a copy of it."""
            if GUIDE and GUIDE_T[0] <= float(t) <= GUIDE_T[1]:
                x0 = siglip_guide(x0)
            if arm == "snap":
                return x0
            nat = F.avg_pool2d(x0, K)
            if arm in PROJECTED and t <= T_FIT:
                b, _, nh, nw = nat.shape
                flat = nat.permute(0, 2, 3, 1).reshape(b, -1, 3)
                if LAB:
                    flat = oklab(flat)
                self.raw = flat
                if self.pal is None:
                    if NCOL.startswith("tol:") and arm != "given":
                        assert b == 1, "a per-image k needs BATCH 1"
                        self.pal = fit_tol(flat.reshape(b, nh, nw, 3), float(NCOL[4:]))
                    else:
                        self.pal = fit(flat.reshape(b, nh, nw, 3), n) if arm != "given" else \
                            oklab(given, 1e-6) if LAB else given
                        if arm == "given" and self.pal.shape[1] > n:  # PAL_HEAD's candidates: the drawing picks n
                            self.cand = self.pal
                            self.pal = pick(fit(flat.reshape(b, nh, nw, 3).detach(), n), self.cand)
                    if NCOL == "real":  # the oracle run calibrates tol's eps: each k's residual beside the real's k
                        RESID.append([n] + [float(torch.cdist(flat, fit(flat.reshape(b, nh, nw, 3), k)).min(-1).values.mean())
                                            for k in TOL_KS])
                elif arm == "given" and GIVEN_REFINE == "repick" and self.cand is not None and t > T_FREEZE:
                    self.pal = pick(fit(flat.reshape(b, nh, nw, 3).detach(), n), self.cand)
                elif (arm != "given" or GIVEN_REFINE == "lloyd") and t > T_FREEZE:
                    # straight-through: the rollout projects a detached x0, so a plain Lloyd mean would cut PAL_HEAD
                    # off from the critics' pull after one step; the value is the Lloyd step, the gradient the head's
                    moved = lloyd(flat if PALFIT == "all" else interior(flat.reshape(b, nh, nw, 3)), self.pal)
                    self.pal = self.pal + (moved - self.pal).detach()
                if arm == "match":  # assign to the drawing's own clusters, paint them in the given colours
                    idx = torch.cdist(flat, self.pal).argmin(-1)
                    to = match(self.pal, oklab(given) if LAB else given)
                    got = torch.gather(to, 1, idx[..., None].expand(-1, -1, 3))
                elif arm == "dith":
                    got = ordered(flat.reshape(b, nh, nw, 3), self.pal).reshape(b, -1, 3)
                elif arm == "rloop" and t <= T_FREEZE:  # the refiner decodes once the palette is fixed
                    got = refine(flat.reshape(b, nh, nw, 3), self.pal)
                else:
                    got = nearest(flat, self.pal)
                nat = (from_oklab(got) if LAB else got).reshape(b, nh, nw, 3).permute(0, 3, 1, 2)
            return F.interpolate(nat, scale_factor=K, mode="nearest")
        real = None  # SDEDIT's start, at 4x in [-1, 1]

        def rollout(self, z, cond, uncond, steps, shift):
            """FlowDPMSolver.sample (order 2, lower-order final) without its no_grad, the projection straight-through:
            the value is the projected x0, the gradient the model's own on the grid. DUO's rollout draws through this
            (iris_caption ADT_DEPLOY) and gates the model's gradient in its fn, so its fakes are deploy's draws.
            self.soft is the last call's pooled x0 before the palette, what the orphan and near terms read."""
            grid, x, hist = self.time_grid(steps, shift), z, []
            for i in range(1, steps + 1):
                s, t = grid[i - 1], grid[i]
                x0 = FlowDPMSolver._pred_x0(self, x, s, cond, uncond).float()
                self.soft = F.avg_pool2d(x0, K)
                # a given palette that carries a gradient (PAL_HEAD) keeps hard's graph: the value is still the
                # projection, and each palette colour collects the pull on every pixel painted in it
                with torch.set_grad_enabled(given is not None and given.requires_grad):
                    hard = F.avg_pool2d(self.project(x0.detach(), s), K)
                x0 = F.interpolate(self.soft - self.soft.detach() + hard, scale_factor=K, mode="nearest").to(x.dtype)
                hist.append((s, x0))
                if min(i, 2, steps + 1 - i) == 1:
                    x = self._first_order(x, s, t, x0)
                else:
                    x = self._second_order(x, hist[-2], hist[-1], t)
                hist = hist[-2:]
            return x

        def sample(self, z, cond, uncond=None, steps=50, order=2, shift=1.0):
            if SIGMAS:
                x = z
                for s, t in zip(SIGMAS, SIGMAS[1:] + [0.0]):
                    x0 = self._pred_x0(x, s, cond, uncond)
                    x = x0 if t == 0 else (1 - t) * x0 + t * (x - (1 - s) * x0) / s
                return x
            if arm == "pal" and order == 2 and ETA <= 0 and SDEDIT is None:
                return self.rollout(z, cond, uncond, steps, shift)
            if ETA <= 0 and SDEDIT is None:
                return super().sample(z, cond, uncond, steps=steps, order=order, shift=shift)
            from itertools import pairwise
            grid, x = self.time_grid(steps, shift), z
            if SDEDIT is not None:
                grid = [SDEDIT] + [g for g in grid if g < SDEDIT]
                x = (1 - SDEDIT) * self.real.to(z.dtype) + SDEDIT * z
            g = torch.Generator(z.device).manual_seed(int(z.flatten()[0].abs().item() * 1e6))  # per-job, reproducible
            for s, t in pairwise(grid):
                x0 = self._pred_x0(x, s, cond, uncond)
                eps = (x - (1 - s) * x0) / s
                fresh = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)
                x = (1 - t) * x0 + t * ((1 - ETA ** 2) ** 0.5 * eps + ETA * fresh)
            return x
    return Projected(fn, cfg_scale=CFG, prediction="v", cfg_interval=CFG_T)


def stack(imgs):
    """One array when every image shares a size, else an object array (load with allow_pickle)."""
    if len({a.shape for a in imgs}) == 1:
        return np.stack(imgs)
    out = np.empty(len(imgs), object)
    out[:] = imgs
    return out


def isolated(a):
    """Share of pixels whose colour none of its 8 neighbours has."""
    k = a.astype(np.int32) @ np.array([65536, 256, 1], np.int32)
    p = np.pad(k, 1, mode="edge")
    same = np.zeros(k.shape, bool)
    h, w = k.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                same |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == k
    return float(1 - same.mean())


def finish(im, dither=False):
    """POTTS then CHROMA on a finished uint8 image, through the offline probes' own functions and with
    their rounding between the two, so a run with both set is byte-identical to score_d128's _pc arms."""
    if POTTS:
        from probes.potts_offline import run
        im = run(im, *POTTS, dither)
    if CHROMA != 1:
        from probes.chroma_scale import scale
        im = scale(im, CHROMA)
    return twins(im, TWIN) if TWIN else im


def twins(im, de):
    """Merge colours within `de` of each other (complete linkage in CIELAB) into the commonest; nothing is invented."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from skimage.color import rgb2lab
    from pad.gen.finish import colours
    cols, inv, cnt = colours(im)
    if len(cols) < 2:
        return im
    g = fcluster(linkage(rgb2lab(cols[None] / 255.0)[0], "complete"), de, "distance")
    to = np.arange(len(cols))
    for k in np.unique(g):
        m = np.flatnonzero(g == k)
        to[m] = m[cnt[m].argmax()]
    return cols[to][inv.ravel()].reshape(im.shape).astype(np.uint8)


def settings():
    """What drew a run, as resolved here (defaults included), stored in its samples.npz."""
    keys = ("N_COLORS", "NCOL", "CFG", "SAMPLE_STEPS", "SIGMAS", "K_SIDE", "SHIFT", "T_FIT", "T_FREEZE", "ETA", "AG", "CFG_T", "RESCALE",
            "CHROMA", "TWIN", "STYLE_CFG", "POTTS", "DITHER_HOLD", "SDEDIT", "SDEDIT_FROM", "SDEDIT_POOL", "SDEDIT_BLUR", "GIVEN", "GIVEN_REFINE", "LIE", "CADS", "TRIM", "FDG", "APG", "PALFIT", "LAB", "PATTERN", "SPLIT", "REFS", "GUIDE", "GUIDE_T", "GUIDE_HEAD")
    return {**{k: globals()[k] for k in keys}, "LORA": os.environ.get("LORA", f"{LORA_OUT}/mse/last.pt"),
            "PROMPTS_JSON": os.environ.get("PROMPTS_JSON"),
            **{k: os.environ[k] for k in ("REF_TOKENS", "REF_THRESH") if k in os.environ}}  # iris_refs' own knobs


def generate():
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    cfg = config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cuda")
    # 8 at a time: the matched bench's 64 long captions in one call OOM'd the encoder
    # and held on the CPU in bf16 - 64 x L x 12 x 2560 in fp32 is GBs beside the encoder,
    # so only a batch's rows go to the card
    allp = PROMPTS
    if SPLIT:  # the late set encoded in the same call, so it pads to the same length; prompt p's row is p + off
        assert STYLE_CFG is not None, "SPLIT mixes three rows"
        st, sl, sp, *sg = SPLIT.split(":")
        st, sg = float(st), [float(v) for v in sg] or [CFG, STYLE_CFG]
        late = [c if isinstance(c, str) else c[0] for c in json.load(open(sp))]
        assert len(late) == len(PROMPTS)
        allp = PROMPTS + late
    off = len(PROMPTS)
    texts = allp + ([p.rsplit("\n\n", 1)[0] for p in allp] if STYLE_CFG is not None else [])
    es = [(e.embeddings.to("cpu", torch.bfloat16), e.mask.cpu())
          for e in (enc.encode(texts[i:i + 8]) for i in range(0, len(texts), 8))]
    L = max(m.shape[1] for _, m in es)
    y = torch.cat([F.pad(e, (0, 0) * (e.dim() - 2) + (0, L - m.shape[1])) for e, m in es])
    ym = torch.cat([F.pad(m, (0, L - m.shape[1])) for _, m in es])
    if STYLE_CFG is not None:  # second half: the same captions less their style paragraph
        (y, ys), (ym, yms) = y.chunk(2), ym.chunk(2)
    nl = enc.null("")
    ny, nm = nl.embeddings.cuda().to(torch.bfloat16), nl.mask.cuda()
    del enc, es, nl
    torch.cuda.empty_cache()
    model = load(cfg).requires_grad_(False)
    lora = os.environ.get("LORA", f"{LORA_OUT}/mse/last.pt")  # gate 6 points this at its own; "none" is the base
    ck = {"lora": {}} if lora == "none" else torch.load(lora)
    if ck["lora"]:
        r = next(v.shape[0] for k, v in ck["lora"].items() if "lora_A" in k)  # a LORA_RANK run is read at its own rank
        model = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), model)
        model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}, strict=False)
    model = model.to(torch.bfloat16).eval()
    heads = None
    if GIVEN == "head":  # each prompt's palette, read off the same pooled text states the trainer gave the head
        hd = pal_head().cuda()
        hd.load_state_dict(ck["palhead"])  # raw: under EMA 0.99 the LoRA's average lags it ~100 steps
        with torch.no_grad():
            heads = torch.tanh(hd(torch.stack([y[p][ym[p].bool()].float().mean((0, 1)) for p in range(len(PROMPTS))]).cuda()))
    if AG:  # both adapters on the card, swapped per half-batch: a copy of the LoRA weights is noise next to a 3B forward
        main = {k: v.to("cuda", torch.bfloat16) for k, v in ck["lora"].items()}
        weak = {k: v.to("cuda", torch.bfloat16) for k, v in torch.load(AG)["lora"].items()}
    if SPLIT:
        early = {k: v.to("cuda", torch.bfloat16) for k, v in ck["lora"].items()}
        late_sd = {k: v.to("cuda", torch.bfloat16) for k, v in torch.load(sl)["lora"].items()}
    del ck

    cur, refs = [], {}  # the references the next forward reads; prompt -> its set
    if REFS:
        from probes import iris_caption as ic
        from probes import iris_refs
        from probes.iris_common import up as up1
        from probes.plan_prompts import POOL
        assert SIZES, "a set is one prompt's, so a batch must be too"
        arr = {i: a for i, a, _ in ic.data()}
        sets = iris_refs.retrieve([q.split("\n\n")[0] for q in PROMPTS],
                             json.load(open(f"{os.environ['BENCH']}/real_ids.json")), json.load(open(POOL)), REFS)
        for p, ids in enumerate(sets):
            ids = [i for i in ids if i in arr]
            refs[p] = [up1(iris_refs.fit(arr[i], len(ids), K), 1)[0] for i in ids]
        del arr

    def call(x, tm, yy, ym):
        if REFS:
            return iris_refs.forward(model, x, tm, yy, ym, cur).float()
        return model(x, tm, yy, y_mask=ym).x.float()

    def fwd(x, tm, yy, ym):
        if not TRIM:
            return call(x.to(torch.bfloat16), tm, yy, ym)
        n = ym.sum(1)
        out = torch.empty(x.shape, device=x.device)
        for k in n.unique().tolist():  # one forward per caption length: null, caption, caption less style
            r = n == k
            assert ym[r, :k].all(), "real tokens are a prefix"
            out[r] = call(x[r].to(torch.bfloat16), tm[r], yy[r, :k], ym[r, :k])
        return out

    ev = crops()
    if SDEDIT is not None or NCOL == "real":  # the bench's reals in prompt order, as scratchpad/matched/make.py drew them
        from probes import iris_caption as ic
        ds = [r for r in ic.data() if r[1].shape[0] * r[1].shape[1] <= ic.AREA]
        if SDEDIT_FROM == "other":  # any bench: a training real per canvas, the next unused one of its size
            # from all of the set, not the trainer's AREA cut: 15 of scene128's canvases (to 496x496) are past it
            held = set(json.load(open(os.environ["HOLD"]))) if os.environ.get("HOLD") else set()
            held |= {r[0] for r in ds[:ic.N_EVAL]}
            pool = {}
            for i, a, _ in ic.data():
                if i not in held:
                    pool.setdefault(a.shape[:2], []).append(a)
            seen, reals = {}, []
            for sz in map(tuple, SIZES):
                j = seen[sz] = seen.get(sz, -1) + 1
                if j < len(pool.get(sz, ())):
                    reals.append(pool[sz][j])
                else:  # no unused real of that canvas: centre-crop the smallest that covers it (native pixels)
                    a = min((a for v in pool.values() for a in v if a.shape[0] >= sz[0] and a.shape[1] >= sz[1]),
                            key=lambda a: a.shape[0] * a.shape[1])
                    y0, x0 = (a.shape[0] - sz[0]) // 2, (a.shape[1] - sz[1]) // 2
                    reals.append(a[y0:y0 + sz[0], x0:x0 + sz[1]])
        elif SDEDIT_FROM.endswith(".json"):
            # an image plan: plan_prompts' retrieved pool real per prompt, cut to the aspect, NEAREST to the canvas,
            # then 8x8 Oklab blocks - the layout and tone handoff_level found the coarse tell in, none of its detail
            from probes.handoff_level import fit, pool as coarse
            want = set(picks := json.load(open(SDEDIT_FROM)))
            by = {i: a for i, a, _ in ic.data() if i in want}
            if SDEDIT_BLUR:
                from PIL import Image, ImageFilter
                coarse = lambda a, k: np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(k / 2)))  # noqa: E731
            reals = [coarse(fit(by[i], h, w), SDEDIT_POOL) for i, (h, w) in zip(picks, map(tuple, SIZES))]
        elif SDEDIT_FROM.endswith(".npz"):
            # another arm's seed-0 draws as the start: the PLAN LoRA has the scene content (SigLIP 0.696) and a loose
            # format (pixel +0.20), so the deploy LoRA re-renders it from a low t and keeps the layout
            z = np.load(SDEDIT_FROM, allow_pickle=True)
            arm = next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
            by = {int(p): a for (p, s), a in zip(z["jobs"][:, :2], z[arm]) if s == 0}
            reals = [by[p] for p in range(len(PROMPTS))]
            assert [a.shape[:2] for a in reals] == [tuple(sz) for sz in SIZES], "SDEDIT_FROM npz drawn at other sizes"
        else:
            reals = [a for _, a, _ in ds[:ic.N_EVAL]]
            assert [a.shape[:2] for a in reals] == [tuple(sz) for sz in SIZES], "SDEDIT and NCOL=real need the matched bench"
        ncols = [min(64, len(np.unique(a.reshape(-1, 3), axis=0))) for a in reals]
    donors = [c for c in ev if len(np.unique(c.reshape(-1, 3), axis=0)) <= N_COLORS]
    jobs = [(p, s) for s in range(SEEDS) for p in range(len(PROMPTS))]
    got = {}
    os.makedirs(OUT, exist_ok=True)
    part = f"{OUT}/partial.npz"  # chain-ae's 4-seed run kept nothing on disk for its first hour
    for src in [f"{REUSE}/samples.npz"] * bool(REUSE) + [part] * os.path.exists(part):
        z = np.load(src, allow_pickle=True)
        got.update({tuple(map(int, j)): {arm: z[arm][k] for arm in ARMS} for k, j in enumerate(z["jobs"])})
    todo = [j for j in jobs if j not in got]
    if SIZES:  # canvases differ by prompt, so a batch is one prompt's seeds
        groups = [g[i:i + BATCH] for g in ([j for j in todo if j[0] == p] for p in range(len(PROMPTS)))
                  for i in range(0, len(g), BATCH)]
    else:
        groups = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    t_save = time.time()
    # Iris keeps one position table per canvas size and never drops one: drawn128's 62 sizes at iris_caption's
    # 10-36 MB a table are 0.6-2.2 GB of the card by the end. A batch is one size, so it rebuilds one per batch.
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]
    for js in groups:
        for c in pos:
            c.clear()
        b = len(js)
        cur[:] = refs.get(js[0][0], [])
        nh, nw = SIZES[js[0][0]] if SIZES else (NATIVE, NATIVE)
        if K_SIDE:  # every function here reads the module's K, and a batch is one canvas
            globals()["K"] = max(1, round(K_SIDE / (nh * nw) ** 0.5))
        z = torch.stack([torch.randn(3, nh * K, nw * K, generator=torch.Generator("cuda").manual_seed(1000 * s + p),
                                     device="cuda") for p, s in js])
        cond = y[[p for p, _ in js]].cuda()
        mask = ym[[p for p, _ in js]].cuda()

        def fn(x, tm, yy, mask=mask, b=b, js=js):
            if CADS:  # the caption rows only; the null row is the guidance's anchor
                gen = torch.Generator("cuda").manual_seed(1000 * js[0][1] + js[0][0] + 100000 * int(tm[0]))
                yy = torch.cat([yy[:-b], cads(yy[-b:], mask, float(tm[0]) / 1000, gen, *CADS)])
            if LIE and LIE[0] < float(tm[0]) / 1000 < LIE[1]:
                tm = tm * (1 - LIE[2])
            if x.shape[0] == b:  # guidance off (CFG 1, or t outside CFG_T): the solver sends one half
                if AG:
                    model.load_state_dict(main, strict=False)
                return fwd(x, tm, yy, mask)
            if AG:  # the solver's "uncond" half is the caption again, run through the weak adapter
                halves = []
                for sd, sl in ((weak, slice(0, b)), (main, slice(b, None))):
                    model.load_state_dict(sd, strict=False)
                    halves.append(fwd(x[sl], tm[sl], yy[sl], mask))
                return torch.cat(halves)
            ps, cfg, style = [p for p, _ in js], CFG, STYLE_CFG
            if SPLIT:
                lt = float(tm[0]) / 1000 < st
                model.load_state_dict(late_sd if lt else early, strict=False)
                if lt:
                    ps, (cfg, style) = [p + off for p in ps], sg
                    yy, mask = torch.cat([yy[:b], y[ps].cuda()]), ym[ps].cuda()
            m = torch.cat([nm.expand(b, -1), mask])
            if STYLE_CFG is not None:  # a third row, the caption less its style; the solver still mixes two
                v = fwd(torch.cat([x, x[b:]]), torch.cat([tm, tm[b:]]),
                        torch.cat([yy, ys[ps].cuda()]), torch.cat([m, yms[ps].cuda()]))
                u, c, n = v.chunk(3)
                g = u + cfg * (n - u) + style * (c - n)
            else:
                v = fwd(x, tm, yy, m)
                if not RESCALE and not FDG and APG is None:
                    return v
                u, c = v.chunk(2)
                g = u + CFG * (c - u)
            if FDG:
                g = u + fdg(g - u, *FDG)
            if APG is not None:
                g = apg(c, g, x[b:], tm[b:] / 1000, APG)
            if RESCALE:  # the guided v's std pulled back to the caption's
                dims = tuple(range(1, g.ndim))
                g = RESCALE * g * c.std(dims, keepdim=True) / g.std(dims, keepdim=True) + (1 - RESCALE) * g
            return torch.cat([g, g])  # both rows, so the solver's u + cfg (c - u) returns g
        done = {}  # arm -> (solver, x): render and rgrid decode a trajectory pal or grid already drew
        for arm in ARMS:
            given = None
            if arm == "given" and heads is not None:
                n = budget(PROMPTS[js[0][0]]) if NCOL == "prompt" else N_COLORS
                given = heads[[p for p, _ in js]]  # all PAL_SLOTS; the solver picks n of them
            elif arm in ("given", "match"):
                # GIVEN=real (SDEDIT only): the paired real's whole palette, so a draft is drawn in its target's
                # colours (T8's training pairs); a batch is one prompt, so every row shares its size
                own = GIVEN == "real" and SDEDIT is not None
                nc = len(np.unique(reals[js[0][0]].reshape(-1, 3), axis=0)) if own else N_COLORS
                g = np.zeros((b, nc, 3), np.float32)
                for j, (p, s) in enumerate(js):
                    cols = np.unique((reals[p] if own else donors[(7 * p + s) % len(donors)]).reshape(-1, 3), axis=0)
                    g[j] = cols[np.arange(nc) % len(cols)]  # repeats are harmless centres
                given = torch.from_numpy(g / 127.5 - 1).cuda()
            draw = {"render": "pal", "rgrid": "grid"}.get(arm, arm)
            if draw not in done:
                n = ncols[js[0][0]] if NCOL == "real" else budget(PROMPTS[js[0][0]]) if NCOL == "prompt" else N_COLORS
                assert NCOL not in ("real", "prompt") or len({p for p, _ in js}) == 1, "a per-image k needs one prompt per batch"
                sol = make_solver(fn, draw, given, n=n)
                if SDEDIT is not None:
                    sol.real = torch.stack([torch.from_numpy(reals[p].repeat(K, 0).repeat(K, 1)).permute(2, 0, 1)
                                            for p, _ in js]).cuda().float() / 127.5 - 1
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    done[draw] = sol, sol.sample(z, cond, cond if AG else ny.expand(b, *ny.shape[1:]), steps=SAMPLE_STEPS,
                                                 shift=SHIFT).float()
            sol, x = done[draw]
            if arm == "rgrid":  # the free trajectory's soft blocks, its own palette, decoded by the refiner
                lab = oklab(F.avg_pool2d(x, K).permute(0, 2, 3, 1).reshape(b, -1, 3))
                nat = from_oklab(refine(lab.reshape(b, nh, nw, 3), kmeans(lab, N_COLORS))).reshape(b, nh, nw, 3)
                nat = nat.permute(0, 3, 1, 2)
            elif arm == "render":  # the pal trajectory, its last raw x0 decoded by the refiner
                nat = from_oklab(refine(sol.raw.reshape(b, nh, nw, 3), sol.pal)).reshape(b, nh, nw, 3)
                nat = nat.permute(0, 3, 1, 2)
            elif arm in PROJECTED:
                nat = F.avg_pool2d(x, K)  # x is already the projection; this reads one value per block
            else:
                nat = x.view(b, 3, nh, K, nw, K).median(5).values.median(3).values
                flat = nat.permute(0, 2, 3, 1).reshape(b, -1, 3)
                nat = nearest(flat, kmeans(flat, N_COLORS)).reshape(b, nh, nw, 3).permute(0, 3, 1, 2)
            img = ((nat.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            raw = img
            img = [finish(im, DITHER_HOLD == "all" or DITHER_HOLD == "1" and "dither" in PROMPTS[p].lower()) for im, (p, _) in zip(img, js)]
            for j, im, r in zip(js, img, raw):
                got.setdefault(j, {})[arm] = im
                if POTTS or CHROMA != 1:  # the unfinished image: a finish arm is then CPU on these, not a re-draw
                    got[j][f"raw_{arm}"] = r
        print(f"{len(got)}/{len(jobs)} prompts x seeds  smi {util.smi()}", flush=True)
        if time.time() - t_save > 600:
            done_ = [j for j in jobs if j in got]
            np.savez(part, **{a: stack([got[j][a] for j in done_]) for a in ARMS}, jobs=np.array(done_))
            t_save = time.time()
    out = {arm: [got[j][arm] for j in jobs] for arm in ARMS}
    out |= {f"raw_{a}": [got[j][f"raw_{a}"] for j in jobs] for a in ARMS if all(f"raw_{a}" in got[j] for j in jobs)}
    np.savez_compressed(f"{OUT}/samples.npz", **{a: stack(v) for a, v in out.items()}, jobs=np.array(jobs),
                        cfg=json.dumps(settings()), **({"resid": np.array(RESID)} if RESID else {}))
    if os.path.exists(part):
        os.remove(part)
    if os.environ.get("SCORE") == "1":  # probes/bench.py in its own CPU scope: the next GPU run does not wait on it
        import subprocess
        subprocess.run(["./gpu-job.sh", f"score-{os.path.basename(OUT.rstrip('/'))}-{time.strftime('%m%d%H%M%S')}",
                        "taskset", "-c", "8-19", "env", "-u", "PYTHONPATH", f"PYTHONPATH={os.getcwd()}", "PAD_DEVICE=cpu",
                        "OMP_NUM_THREADS=12", sys.executable, "probes/bench.py", OUT], check=True)
    return out, jobs


def score(out, jobs):
    from PIL import Image

    from pad import db, embed, medium, pref
    paths = {}
    for arm, imgs in out.items():
        for j, im in enumerate(imgs):
            paths[arm, j] = f"{OUT}/{arm}_{j:03d}.png"
            Image.fromarray(im).save(paths[arm, j])
    m = medium.load(medium.models()[-1])
    conn = db.connect()
    X, y, _, _ = pref.data(conn)
    conn.close()
    mdl = pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y))
    text = {"text": np.asarray(m["text"], np.float32)}
    res = {"n_colors": N_COLORS, "t_fit": T_FIT, "t_freeze": T_FREEZE, "jobs": [list(map(int, j)) for j in jobs]}
    vecs = {}
    for arm, imgs in out.items():
        V = vecs[arm] = embed.images([paths[arm, j] for j in range(len(imgs))])
        res[arm] = {"P": medium.predict(m, V)[0].tolist(),
                    "pref": np.clip(mdl.predict(medium._x(text, V)), 1, 5).tolist(),
                    "isolated": [isolated(im) for im in imgs],
                    "colours": [len(np.unique(im.reshape(-1, 3), axis=0)) for im in imgs]}
    np.savez(f"{OUT}/vecs.npz", **vecs)  # for probes/c2st.py --siglip
    if "snap" not in res:
        with open(f"{BASE}/eval.json") as fh:
            base = json.load(fh)
        # paired by (prompt, seed): a sweep with fewer seeds is a prefix of gate 5's jobs,
        # and ad hoc prompts have no snap to pair with
        at = {} if os.environ.get("PROMPTS_JSON") else {tuple(j): i for i, j in enumerate(base["jobs"])}
        res["snap"] = {k: [base["snap"][k][at[tuple(j)]] if tuple(j) in at else float("nan") for j in res["jobs"]]
                       for k in ("pref", "isolated")}
    for arm in ARMS:
        r = res[arm]
        line = f"{arm:6s} P {np.mean(r['P']):.3f}  pref {np.mean(r['pref']):.3f}  isolated {np.mean(r['isolated']):.4f}" \
               f"  colours p50 {np.median(r['colours']):.0f}"
        if arm != "snap":
            for key in ("pref", "isolated"):
                d = np.array(r[key]) - np.array(res["snap"][key])
                lo, hi = util.boot(np.mean, d)
                line += f"  {key} vs snap {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
        print(line, flush=True)
    with open(f"{OUT}/eval.json", "w") as fh:
        json.dump(res, fh)
    sheet(out, jobs)


def sheet(out, jobs, cols=6):
    """Rows: one block per arm for the first seed; columns PROMPTS. 2x NEAREST."""
    from PIL import Image, ImageDraw
    sel = [j for j, (_, s) in enumerate(jobs) if s == 0]
    cell, pad = NATIVE * 2, 14
    rows_per = -(-len(sel) // cols)
    im = Image.new("RGB", (cell * cols, (cell + pad) * rows_per * len(ARMS)), "black")
    d = ImageDraw.Draw(im)
    for a, arm in enumerate(ARMS):
        for n, j in enumerate(sel):
            x, yy = (n % cols) * cell, (a * rows_per + n // cols) * (cell + pad)
            a_ = out[arm][j]
            f = max(1, cell // max(a_.shape[:2]))
            im.paste(Image.fromarray(a_).resize((a_.shape[1] * f, a_.shape[0] * f), Image.NEAREST), (x, yy + pad))
            # one line: a tagged prompt's newline otherwise prints its tags onto the tile, which reads as drawn text
            d.text((x + 2, yy + 1), f"{arm}: {PROMPTS[jobs[j][0]].replace(chr(10), ' ')[10:40]}", fill="white")
    im.save(f"{OUT}/sheet.png")
    print(f"wrote {OUT}/sheet.png", flush=True)


if __name__ == "__main__":
    if "--score" in sys.argv:
        z = np.load(f"{OUT}/samples.npz", allow_pickle=True)
        score({a: list(z[a]) for a in ARMS}, [tuple(j) for j in z["jobs"]])
    else:  # Iris stays on the card until exit, so SigLIP scores in its own process
        generate()
