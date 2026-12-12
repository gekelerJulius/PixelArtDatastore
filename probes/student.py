"""The from-scratch student, shape C of student-architecture.md (owner's pick, 2026-10-23): a coarse transformer
at PATCH 8 that holds the parameters and the global context, and a small per-pixel decoder that decides each
pixel. sprite_gate.py is shape A on the same loss and data, and its chain is the baseline at equal wall-clock.

Why each part, from the papers (student-architecture.md has the citations):
* native grid, so the grid is exact by construction; variable sizes by bucket (pad to a multiple of BUCKET,
  masked out of the loss), with a mask channel in, so the model knows where the picture ends, and axial 2D
  RoPE on the image tokens from the top-left corner, so a size it never saw is still a grid of positions
  (NiT). ponytail: buckets, not NiT's packing; packing is a flex_attention document mask if pad share bites.
* the caption as per-token Qwen3-Embedding states in context with the image tokens and no RoPE on them
  (HDM, DiT-Air), behind one learned null token that is the unconditional branch; TEXT=pooled is the gate's
  one vector through adaLN, for kill-gate 4. adaLN is shared across blocks plus a per-block table (DiT-Air:
  ~= MMDiT at a third of the parameters).
* the decoder is DeCo's per-pixel adaLN MLP with a depthwise 3x3 conv in each block, so the pixels on two
  sides of a token edge talk (the seam risk of a patch-8 transformer); DDT measured the bottleneck is the
  semantic half at high noise, so the parameters sit in the transformer.
* TREAD routes a random TREAD share of image tokens around blocks 2 .. DEPTH-4 in training only (DiT-B: FID
  43.5 -> 21.3, 1.6x it/s); Muon on the blocks' matrices (PixelART: +0.91 dB over AdamW on flat-colour
  content); T_TERM of t near pure noise, where the discrete choices (which colour, which object) are made.
* x-prediction with the loss on v (JiT), as sprite_gate.

The held-out scenes (scene128, which no LoRA trained on) are scored in x0 per t on iris_teacher.noise's draws,
so L_S(t) sits beside the teacher's L_T(t) and the distillation weight w(t) prints from both.

KD=<iris_kd_cache dir> makes a KD_P share of batches out of cached teacher draws: the same t and noise the teacher
saw, and the x0 target mixed (1 - w) real + w Iris, with w(t) from the latest eval (0 where the student already
beats the teacher) or bias.json before the first one.

    ./gpu-job.sh student env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/student.py
"""
import contextlib
import hashlib
import itertools
import json
import math
import os
import pickle
import re
import subprocess
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

DIM, DEPTH, PATCH = (int(os.environ.get(k, d)) for k, d in (("DIM", "768"), ("DEPTH", "12"), ("PATCH", "8")))
DEC, DEC_DEPTH = int(os.environ.get("DEC", "32")), int(os.environ.get("DEC_DEPTH", "3"))  # DeCo's d=32, 3 blocks
TOKENS = int(os.environ.get("BATCH_TOKENS", "8192"))  # sequence tokens per batch (image + text): ~26 sprites of 128^2 at p8
TEXT = os.environ.get("TEXT", "tokens")
TREAD = float(os.environ.get("TREAD", "0.5"))
OPT = os.environ.get("OPT", "muon")
T_MU, T_TERM = float(os.environ.get("T_MU", "0")), float(os.environ.get("T_TERM", "0.1"))
# Each image's logit-t mean rises T_SIZE per e-fold of its side (sqrt(h w)) past T_REF, in training and in generate's
# schedule alike (SD3's shift, LTX-Video's per-sample by token count). On the native corpus a band's logit t* climbs
# 0.7-0.9 per e-fold for the layout bands and ~0 for the 32-128 cycle ones, since a bigger picture adds octaves
# at the top rather than moving the per-pixel ones; the centre of the span rises ~0.3 (student-recipe-review.md).
# 0.5 sits between, and at a 220 px scene it is the +0.39 that the scene LoRA's T_MU 1 at K 2 is on the native grid.
T_SIZE, T_REF = float(os.environ.get("T_SIZE", "0.5")), 100.0
LR = float(os.environ.get("LR", "2e-4"))
# WSD's decay: LR falls linearly to 0 over the last COOL_S of TRAIN_S. The constant-LR loss sits on the noise floor
# its step size sets, which a cooldown removes; 0 keeps LR constant so a branch can be cooled while the trunk is not
COOL_S = float(os.environ.get("COOL_S", "0"))
# 1: 1 - sqrt(progress) instead of linear, Hagele et al. 2024's (2405.18392) better shape for a short cooldown. Asked
# for by the eval-cooldown gate: can 1,800 s of decay stand in for 5,400 s as the trunk's metric (2026-10-25)
COOL_SQRT = os.environ.get("COOL_SQRT") == "1"
# WSD-S (Wen et al. 2024, 2410.05192): resume the trunk from a cooled release instead of throwing the decay away.
# The warmup reads the step count, so a resume would jump from ~0 straight to LR; this ramps it back over REWARM_S
# of train time from the resume (2026-10-25)
REWARM_S = float(os.environ.get("REWARM_S", "0"))
DATA = os.environ.get("DATA", "sprites")  # sprites: sprite_gate's rows (<= 128); all: + the 128-512 scenes;
# corpus: the whole gated corpus at 16-512 px (`corpus`), sprite_gate's eval rows still first
MAX_SIDE = int(os.environ.get("MAX_SIDE", "128" if DATA == "sprites" else "512"))
LOOK_N = int(os.environ.get("LOOK_N", "8"))  # held-out scenes each eval draws into OUT/evals/<train_s>.png
TRAIN_S, EVAL_S, CKPT_S = float(os.environ.get("TRAIN_S", "1500")), float(os.environ.get("EVAL_S", "300")), 1800
COMPILE = os.environ.get("COMPILE", "blocks")  # blocks: per block, symbolic shapes; 1: the whole net, dynamo's default
BENCH_SIDE = int(os.environ.get("BENCH_SIDE", "0"))  # kill-gate 1: synthetic batches at one side, price only
SYNC = os.environ.get("SYNC", "0") == "1"
BENCH_N = int(os.environ.get("BENCH_N", "0"))  # price only on the real buckets: BENCH_N steps from last.pt, nothing saved
# BATCH_TOKENS 8192 is about two 512 px scenes, and the trunk stalled at its noise floor (student-recipe-review.md).
# ACCUM micro-batches make one optimizer step. GNS=K takes K micro-batches at frozen weights and prints McCandlish
# et al.'s simple noise scale (1812.06162), the batch past which more samples stop buying progress, then exits.
ACCUM = int(os.environ.get("ACCUM", "1"))
GNS = int(os.environ.get("GNS", "0"))
GNS_T = float(os.environ.get("GNS_T", "0"))
# DUO_GNS=K (2026-11-09): K DUO steps at frozen weights and frozen critics; prints each term's gradient cosine between
# consecutive steps' independent sub-batches, then exits. The critics' pull is read from 1-4 draws a step and lam
# rescales it whatever its noise, so a low cosine is the case for accumulating draws (owner's batch-size question).
# At the end it also prints the cosine between the even and the odd steps' summed gradients: if the noise is what hides
# the signal, that half-split cosine climbs with K as K*r/(2+(K-2)*r) does, and if it stays put, accumulating buys nothing.
DUO_GNS = int(os.environ.get("DUO_GNS", "0"))
# CFM_W=lambda: contrastive flow matching (Stoica et al. 2025, arXiv 2506.05350, eq. 6): the flow loss less lambda x the
# distance from the predicted velocity to another row's target velocity (the batch rolled by one, contrasted only where
# both pictures are), so a velocity that ignores its caption pays. No extra forward. The paper's lambda is 0.05.
# todo/188: v1-v3 showed the critics' gradients are noise or drift, and this needs no critic and no reward.
CFM_W = float(os.environ.get("CFM_W", "0"))
# DUO_EMA=K: each critic term's generator gradient is an EMA over ~K steps of its unit direction before lam rescales
# it. DUO_GNS=32 on v2/h1 (2026-11-09): one step's pull agrees with the next at cos 0.07 (pix), 0.015 (sig), 0.009
# (mat) against flow's 0.19, so lam was rescaling mostly noise to 0.3x the flow norm; 16 steps summed agree at 0.50
# (pix, flow's own 0.55) but 0.08 / -0.10 (sig / mat), so only the pixel critic has a direction to recover.
# Not checkpointed: a resume re-warms it in ~K steps.
DUO_EMA = float(os.environ.get("DUO_EMA", "0"))
OUT = os.environ.get("STUDENT_OUT", f"scratchpad/student/{DATA}_d{DIM}x{DEPTH}p{PATCH}_{TEXT}")
N_EVAL, DROP, T_MIN, BUCKET = 256, 0.1, 0.05, 32  # N_EVAL, DROP, T_MIN, EVAL_T: sprite_gate's, so the losses compare
# Training's buckets only; evals and samples keep BUCKET's canvases so L_S stays comparable across the change. Draws
# are uniform per image at fixed tokens per batch, so the useful share of compute is the mean of real / canvas px:
# 0.819 at 32 and 0.965 at 8 on the corpus (2026-10-25). PATCH and REPA's 2x grid of 16 both divide 8.
TRAIN_BUCKET = int(os.environ.get("TRAIN_BUCKET", "8"))
LEN_BINS = int(os.environ.get("LEN_BINS", "8"))  # caption-length bins per training bucket; 1 is the old draw
EVAL_T = (0.1, 0.3, 0.5, 0.7, 0.9)
TEACHER, TEACHER_K = os.environ.get("TEACHER_BIAS", "scratchpad/iris_teacher/bias.json"), 2
# T_FLOOR > 0 trains a high-t expert: every t is squeezed into [T_FLOOR, 1] (eDiff-I's split, time-budget.md § B),
# drawn by student_swap.py's HI+LO@TAU with TAU = T_FLOOR
T_FLOOR = float(os.environ.get("T_FLOOR", "0"))
KD, KD_P = os.environ.get("KD", ""), float(os.environ.get("KD_P", "0.3"))  # iris_kd_cache's dir; share of KD batches
# SYN=npz (layout_gate.py's ids + ims, a DUMP_ROWS list): SYN_P of batches take SANA ft8615's draw of the row's caption
# as x0, at t >= SYN_T only. The student's coarse layout is Iris's but its objects are not (R@1 0.41 alone against 0.91
# on SANA's t 0.6 state, layout_metrics), and a teacher's draw is a cleaner caption -> picture pairing than a real
# (2608.16887 takeaway 3, ARIA): above SYN_T the fine detail SANA renders badly is noise anyway (TODO 184, G2)
SYN, SYN_P, SYN_T = os.environ.get("SYN", ""), float(os.environ.get("SYN_P", "0.5")), float(os.environ.get("SYN_T", "0.6"))
# REPA (kill-gate 2 kept it: 4% lower held-out loss at 1500 s on sprites): block REPA_AT's image tokens, through a
# projector, pulled toward a frozen encoder's patch tokens of the clean canvas (§ 14kd's pick: DINOv3-B,
# facebook/dinov3-vitb16-pretrain-lvd1689m). The canvas goes in at 16 // PATCH x NEAREST, so the encoder's
# patch 16 is our token one for one at the picture's own aspect - no resize to a square, which sprite_gate's
# fixed 128 canvas could afford and packed native sizes cannot. Off unless REPA names the encoder.
REPA, REPA_W = os.environ.get("REPA", ""), float(os.environ.get("REPA_W", "0.5"))
REPA_AT = int(os.environ.get("REPA_AT", str(DEPTH // 3)))
# REG (2507.01467): REPA's encoder's CLS, scaled to unit RMS, noised on the image's t and denoised as one more prefix
# token, so the sampler carries a global semantic state from pure noise down. SiT-B/2 at 400K: 15.2 FID against
# REPA's 24.4, for <0.5% FLOPs; the CLS comes free with REPA's target. REG_W is the paper's beta. A resume off a
# checkpoint without it starts the token's layers fresh (strict=False, their own AdamW, EMAs from their init).
REG, REG_W = int(os.environ.get("REG", "0")), float(os.environ.get("REG_W", "0.03"))
# HASTE (2505.16792): REPA's gradient turns from aligned to orthogonal to opposed to the denoising one as the model
# matures, and switching it off there beats keeping it; PixelREPA (2603.14366) saw plain REPA degrade pixel-space JiT
# late in training. So each eval reads cos(grad L_diff, grad L_REPA) on the blocks REPA reaches, and REPA stops for
# good the first eval it falls below REPA_RHO. On the corpus run that fired at rho -0.008 (step 115,442, 28,802 s)
# and was wrong for us: 7,200 s on, pixel_ens was 0.734 against 0.726, R@1 0.406 against 0.461 and L_S flat for
# 4 h, after REPA's 5.5 h had taken pixel_ens from 0.829 to 0.726. REPA_RHO=-inf never stops it, and a resume under
# it turns a stopped REPA back on.
REPA_RHO = float(os.environ.get("REPA_RHO", "0"))
WD = float(os.environ.get("WD", "0.1"))  # Muon's matrices only: Moonlight (2502.16982) with match_rms, as here
# EDM2's (2312.02696) two power-function averages, sigma_rel 0.05 and 0.10; evals, best.pt's choice and the samples
# read the 0.10 one, the centre of the optima EDM2 measured (0.075-0.145 on its non-XS configs)
EMA_GAMMA = (16.97, 6.94)
TEXT_MODEL, TEXT_LAYERS, N_TXT, TXT_DIM = "Qwen/Qwen3-Embedding-0.6B", (14, 21), 128, 1024
# TEXT_ENC=iris reads captions through Iris's Qwen3-VL-4B instead (its template, layer 32 alone, layer-normed), cast
# to TXT_DIM by a fixed random projection so the net keeps its shape and the cache its 145 GB. probes/text_probe.py:
# caption -> SigLIP2-image retrieval R@1 0.146 for the student's two layers, 0.217 for the 0.6B's best single one,
# 0.346 for the 4B's L32 and 0.328 for it projected to 1,024 (2026-10-27)
TEXT_ENC = os.environ.get("TEXT_ENC", "")
# ROWS_N > 0 keeps the first ROWS_N rows: corpus rows come in pg.draw order, so it is a fair sample, and a text cache
# over it is the prefix of the full one (the encoder gate: a re-cache of 150k captions, not 1.36M)
ROWS_N = int(os.environ.get("ROWS_N", "0"))
# TXT_RESET=1 re-initialises the text input layer (net.txt, its moments and averages) once after the resume: the
# encoder gate's two arms both re-learn it, so the one that keeps its encoder has no head start
TXT_RESET = os.environ.get("TXT_RESET", "") == "1"
SPRITES, SCENES, HOLD = ("scratchpad/iris_caption/data.pkl", "scratchpad/iris_caption/data_128_512_4.pkl",
                         "scratchpad/scene128")
CORPUS, PART = os.environ.get("CORPUS", "scratchpad/student/corpus"), 50_000
# Emu's quality-tuning (2309.15807) and MiniCPM's decay-stage mix (2404.06395, § 5): with PREF_SCORES (pref_bench.py's
# scores; not PREF, which iris_caption reads as its own float) a PREF_P share of draws comes from rows the head puts
# at >= PREF_CUT, meant for a COOL_S branch.
# PREF_HOLD's bench rows (pref128) and their copies leave the buckets, as scene128's do.
PREF, PREF_CUT, PREF_P = os.environ.get("PREF_SCORES"), float(os.environ.get("PREF_CUT", "3.5")), float(os.environ.get("PREF_P", "0.5"))
PREF_HOLD = os.environ.get("PREF_HOLD")
BIG = int(os.environ.get("BIG", "0"))  # 1: DATA=corpus + the pictures past 512 px as 512 crops (corpus(big=True));
# off since 2026-11-10, when its 171 GB of crops were deleted for disk: no ROWS_N run had reached past the <= 512 rows
# ADV=1 is adversarial post-training after ADT (2504.11423), for the stall three WSD-S releases tied on
# (student-recipe-review.md, 2026-10-26): SigLIP still separates 0.996 of the samples, and their objects do not hold
# together. Per step, a sub-batch of ADV_TOKENS sequence tokens is sampled along the deploy path (ADV_STEPS Euler
# steps at CFG ADV_CFG), from a start uniform on it noised off the batch's own reals (ADT's image-to-image start,
# which keeps early fakes in reach). The critic is DINOv3 frozen (REPA's encoder, so REPA must be on) with a small
# head on each of ADV_LAYERS' patch tokens, hinge loss. The flow loss stays, against discriminator hacking (ADT).
# DINOv3 is not either bench critic (SigLIP2's probe, the pixel CNN), so the bench does not grade its own signal.
# ADV_W is the adversarial gradient's norm as a fraction of the flow loss's (VQGAN's adaptive weight, over all params).
# As a plain loss weight, 0.1 collapsed the 16-step samples to stripes in 1 h (adv1: pixel_ens 0.999) while held-out
# loss moved 0.1365 -> 0.1382: DINOv3's gradient dwarfs the flow loss's, and clipping the sum to 1 hands it the step
ADV, ADV_W = os.environ.get("ADV") == "1", float(os.environ.get("ADV_W", "0.1"))
ADV_STEPS, ADV_CFG = int(os.environ.get("ADV_STEPS", "16")), float(os.environ.get("ADV_CFG", "3"))
ADV_TOKENS, ADV_LAYERS = int(os.environ.get("ADV_TOKENS", "2048")), (3, 6, 9, 12)
# DMD=1: DMD2 (Yin et al. 2405.14867) with Iris-LoRA as the real score, since the frozen-DINOv3 critic was ruled out
# and Iris already knows what a scene is, which is the student's whole gap (SigLIP 1.000, pixel 0.77). Per step one
# picture from a pool of DMD_N training captions (max side <= DMD_SIDE: Iris's guided forward is 0.30 s at 256
# native and 0.73 s at 384, dmd_gate) is sampled along the deploy path from pure noise (DMD2's backward simulation,
# through ADV's unroll), noised to a uniform t, and pushed by (fake x0 - Iris x0) / mean |x - Iris x0|. Iris sees it
# through iris_teacher's K = 2 bridge at CFG DMD_CFG. The fake score is a copy of the student trained by the flow loss
# on its samples, DMD_FAKE_N updates per generator one (DMD2's TTUR, § 4.2), and for DMD_WARM steps alone first: it
# starts at the student's conditional prediction, not at its CFG-3 samples. DMD_W is ADV_W's adaptive weight, and
# the flow loss on the reals stays, as the regression term DMD2 dropped (we have no GAN to stand in for it).
DMD, DMD_W = os.environ.get("DMD") == "1", float(os.environ.get("DMD_W", "0.5"))
DMD_N, DMD_SIDE = int(os.environ.get("DMD_N", "1024")), int(os.environ.get("DMD_SIDE", "256"))
DMD_CFG, DMD_FAKE_N = float(os.environ.get("DMD_CFG", "3")), int(os.environ.get("DMD_FAKE_N", "5"))
DMD_WARM, DMD_FAKE_LR = int(os.environ.get("DMD_WARM", "200")), float(os.environ.get("DMD_FAKE_LR", "1e-4"))
# Recompute each block's and decoder block's activations in the backward. DMD's default: with Iris, both nets and
# their moments resident (8.7 GB), one 512 px picture's flow step (4,096 tokens, ~0.54 MB each) OOMed at 2,048 tokens
DMD_DUMP = int(os.environ.get("DMD_DUMP", "0"))
# OPKD=1: on-policy distillation from Iris (DAgger, Ross et al. 1011.0686, for a sampler). The offline cache taught
# the student Iris's x0 on noised reals, where it already matched (hi_kd tied its control, time-budget.md); its gap
# is on its own path (self draws R@1 -0.406 against Iris's layouts, student-duo.md), and an off-policy learner's
# error compounds quadratically along the path, an on-policy one's linearly. Each step the student rolls OPKD_NEW
# training captions out from noise on its own OPKD_STEPS deploy path (CFG ADV_CFG, no grad, no snap or finish:
# todo/180's finish was the tell critics read), each stopped at a t uniform in OPKD_T; Iris answers each state
# through the exact K bridge with deploy's guidance (null, style-less, full; 3 / 6), and the student's own guided
# x0, both branches with grad, regresses on it (v-loss). Every carry is a state, not a graph, so no gradient is cut
# or explodes along the path. The answers go into a buffer of the last OPKD_BUF (DAgger's aggregate), from which
# OPKD_B are trained per step, so the step's KD batch is not one picture's noise while Iris's three forwards stay
# off most of them. OPKD_T starts at 0.6: below it the x0 is mostly set, MSE learns its mean, and the detail is the
# flow loss's and DUO's. The flow loss on reals stays: OPKD_W is a plain weight, the two being v-losses in one
# unit; an adaptive one (DMD_W's) would scale KD's noise up as its loss falls.
OPKD = os.environ.get("OPKD") == "1"
OPKD_W, OPKD_STEPS = float(os.environ.get("OPKD_W", "1")), int(os.environ.get("OPKD_STEPS", "8"))  # 8: the path sduo4 was DUO-trained and benched on
OPKD_N, OPKD_SIDE = int(os.environ.get("OPKD_N", "1024")), int(os.environ.get("OPKD_SIDE", "256"))
OPKD_NEW, OPKD_B, OPKD_BUF = (int(os.environ.get(k, v)) for k, v in (("OPKD_NEW", "4"), ("OPKD_B", "16"), ("OPKD_BUF", "256")))
OPKD_T = tuple(float(v) for v in os.environ.get("OPKD_T", "0.6,0.98").split(","))
OPKD_LORA = os.environ.get("OPKD_LORA", "scratchpad/iris_scene_k2_fullonly/last.pt")  # the deployed Iris
OPKD_EVAL = 16  # pool rows kept out of KD, whose on-policy gap at fixed noise is each eval's "kd" and picks best.pt
OPKD_GATE = int(os.environ.get("OPKD_GATE", "0"))  # N states: the kill-gate's numbers, then exit (op_gate)
OPKD_FLOOR = int(os.environ.get("OPKD_FLOOR", "0"))  # N states: the KD target's own noise against the learnable rest (op_floor)
ACT_CKPT = os.environ.get("ACT_CKPT", "1" if DMD or OPKD else "0") == "1"
# DDO=dir: Direct Discriminative Optimization (Zheng et al. 2503.01103), the method that took Iris from KID 0.07 to
# 0.03 (past-ddo.md), on the student. Iris KD's expert gate bought only -0.014 KID over its control (time-budget.md),
# and DMD and ADV's frozen critics drifted (student-recipe-review.md); DDO needs neither a teacher nor a critic: the
# discriminator is the likelihood ratio of this net against a frozen DDO_REF copy, read off their flow errors on one
# shared x_t, loss -log s(d) on reals and -DDO_ALPHA log(1 - s(d)) on DDO_REF's own samples, d = (err_ref - err) /
# DDO_TAU (iris_caption's, which also says why TAU replaces beta). The samples are a pool of DDO_N training captions
# with max side >= DDO_MIN, drawn once at CFG DDO_CFG (1 is the paper's: the optimum is p_data only against the
# reference's own distribution) into DDO/pool.npz. Both nets run without TREAD routing, so the ratio is not routing noise.
DDO, DDO_REF = os.environ.get("DDO", ""), os.environ.get("DDO_REF", "")
DDO_ALPHA, DDO_TAU = float(os.environ.get("DDO_ALPHA", "4")), float(os.environ.get("DDO_TAU", "1e-3"))
DDO_N, DDO_MIN, DDO_CFG = int(os.environ.get("DDO_N", "2048")), int(os.environ.get("DDO_MIN", "128")), float(os.environ.get("DDO_CFG", "1"))
# Online rounds (2026-10-27): ddo1 and ddo_hi saturated the same way Iris's round 2 did - d_fake -5 to -11 against
# d_real ~0, so the fake term's gradient is ~e^-9 and the run is MSE on reals tethered to the reference. A fixed pool
# can be told apart by memorising it, and it never gets harder as the net improves. DDO_ROUND_S > 0 makes rounds
# short: every DDO_ROUND_S of train time the reference becomes the current raw net and the pool is redrawn from it
# (DDO_N fakes at DDO_STEPS, a fresh caption pick per round), the paper's multi-round DDO at minutes instead of a
# day. DDO_P > 0 is ADA's controller on the critic's confidence: tau moves by exp(DDO_K * (p - DDO_P)) per step,
# p = mean s(-d_fake), so a critic that gets too sure is softened before its fake term goes flat.
# It does not work, and cannot (ddo-on, ddo-onhi): tau rose 1e-3 -> 7.6e3 in 1,600 steps with d still -3 to -5, on
# reals as on fakes, so err - err_ref grew with tau to ~1e3 per pixel. The critic is the generator, and a larger
# error on fakes is free and unbounded: softening it only lets the fake term win and the net degrades to match.
# Balancing a critic needs a critic that is not the generator (probes/dg_gate.py).
DDO_ROUND_S, DDO_STEPS = float(os.environ.get("DDO_ROUND_S", "0")), int(os.environ.get("DDO_STEPS", "50"))
DDO_P, DDO_K = float(os.environ.get("DDO_P", "0")), float(os.environ.get("DDO_K", "0.01"))
# DUO=1: Iris's working recipe (iris_caption DUO, past-ddo.md) on the student, to buy its throughput: Iris pays a
# 25-step deploy draw per step, ~20 s, so 90 generator updates an hour. Here every step draws DUO_TOKENS of the batch's
# captions from pure noise in DUO_STEPS guided Euler steps (one kept with grad, ADT's unroll), snaps them to their
# caption's colour budget and runs deploy's finish (Potts, chroma, twins) straight-through, and pushes them up two
# critics: SigLIP2 patch-token heads and the ResNet-18 crop critic with R1, each held near chance by DUO's accuracy
# controller and weighted to DUO_W x the flow loss's gradient norm. ADV's frozen-DINOv3 heads separated everything in
# 100 steps (adv1-3); DUO's controller and R1 are what kept Iris's critics honest for 18 hours.
DUO = os.environ.get("DUO") == "1"
DUO_STEPS, DUO_TOKENS = int(os.environ.get("DUO_STEPS", "8")), int(os.environ.get("DUO_TOKENS", "4096"))
DUO_W = tuple(float(v) for v in os.environ.get("DUO_W", "1,1").split(","))  # sig, pix: Iris's W_SIG, W_PIX
DUO_DWARM = int(os.environ.get("DUO_DWARM", "200"))  # critic steps before the generator feels them (ADT_DWARM)
# critic steps per step even above DUO_ACC's ceiling: sduo1's critics passed it inside 20 steps on w3's raw draws, froze,
# and the generator spent an hour collapsing every prompt to one picture that fooled the frozen pixel critic
DUO_FLOOR = int(os.environ.get("DUO_FLOOR", "0"))
# iris_caption's W_TXT: sduo3's unconditional critics bought KID -0.039 with R@1 0.406 -> 0.164, the caption dropped for
# "looks real"; this hinge on SigLIP2's title cosine pays only while the fake trails its own real
DUO_TXT = float(os.environ.get("DUO_TXT", "0"))
# DUO_MAT: iris_caption's W_MAT, the live critic that sees the prompt. v1 (pixel critic alone) drew every prompt as one
# tiled motif and turned night to day; v1b slowed that, not stopped it (todo/189). Both critics score an image without
# its caption, one at a time, so a look shared by every prompt is free to them. This one scores SigLIP2's pooled image
# against the student's own caption tokens, relative to a wrong caption, so whatever ignores the prompt cancels.
DUO_MAT = float(os.environ.get("DUO_MAT", "0"))
# DUO_SCHED=nmin,nmax,lr_lo,lr_hi (owner, 2026-11-09): each critic's steps and LR (a multiple of its own) follow its
# accuracy instead of DUO_ACC's three bands. Effort is full at chance, falls fast to 0.6, slowly to 0.85, then fast to
# nothing by 0.95, so a critic the generator has caught learns hard and one that is winning nearly waits. Steps
# interpolate linearly in effort, LR geometrically. Empty = the bands and DUO_FLOOR.
DUO_SCHED = tuple(float(v) for v in os.environ["DUO_SCHED"].split(",")) if os.environ.get("DUO_SCHED") else ()


def duo_effort(acc):
    """A critic's accuracy -> its effort in [0, 1] under DUO_SCHED."""
    return float(np.interp(acc, (0.5, 0.6, 0.85, 0.95), (1.0, 0.6, 0.3, 0.0)))
# DUO_START=npz (layout_gate.py on a DUMP_ROWS list): the rollout starts from SANA ft8615's draw of the row's caption
# renoised to DUO_T_START, as generate's START path deploys it. sduo4-6 plateaued at KID ~0.12 on the student's own
# layout, which DUO only polishes; ft8615's layout finished by w3 is KID 0.102 and R@1 0.875 (student-duo.md)
DUO_START, DUO_T_START = os.environ.get("DUO_START", ""), float(os.environ.get("DUO_T_START", "0.6"))
# DUO_SOFT=tau: the critics' gradient reaches the rollout through a softmax over the finished draw's own colours
# (tau x the image's median squared gap to its second-nearest colour), not straight-through the hard snap. The value is
# still the finished draw. Straight-through, a pull smaller than one palette step is erased by the next snap:
# head_adversarial.py's +10.8 r was +1.3 once re-finished, and sduo4's critics sat at 0.98-1.00 for an hour (todo/189)
DUO_SOFT = float(os.environ.get("DUO_SOFT", "0"))
DUMP_ROWS = int(os.environ.get("DUMP_ROWS", "0"))  # N random train rows -> OUT/rows.json [[k, id, caption, h, w]]
DUO_PEEK = int(os.environ.get("DUO_PEEK", "50"))  # every N steps the first rollout lands in OUT/fakes, to date a collapse
MIN_SIDE = int(os.environ.get("MIN_SIDE", "0"))  # train buckets whose sides are both at least this: DUO's scenes


def size_text(a, crop):
    """The size line, and for a crop where it sits in the whole: SDXL's (2307.01952) size and crop conditioning,
    said in the caption because the student's only conditioning is text. A sample asked for without a crop line is
    a whole picture, as SDXL asks for crop (0, 0) at inference."""
    from probes import iris_caption
    if crop is None:
        return iris_caption.size_line(*a.shape[:2])
    # written whatever iris_caption.SIZE says: the corpus run has it off, and a crop the caption does not admit to
    # is SDXL's cut-off-head failure taught on purpose
    h, w, top, left = crop
    return f" A {a.shape[1]}x{a.shape[0]} crop at x {left}, y {top} of a picture drawn at {w}x{h} pixels."


def rows():
    """-> [(id, native rgb, caption)], sprite_gate's 256 eval rows first, the held-out scenes out of training."""
    from probes import iris_caption
    with open(SPRITES, "rb") as fh:
        rs = [r for r in pickle.load(fh) if max(r[1].shape[:2]) <= 128]
    if DATA == "all":
        seen = {r[0] for r in rs}
        with open(SCENES, "rb") as fh:
            rs += [r for r in pickle.load(fh) if r[0] not in seen and max(r[1].shape[:2]) <= MAX_SIDE]
    rs = iris_caption.tagged(rs)
    with open(f"{HOLD}/real_ids.json") as fh:
        hold = set(json.load(fh))
    if DATA == "corpus":
        hold |= {r[0] for r in rs[:N_EVAL]}
        cr = corpus()
        cuts, ecuts = (np.percentile([r[3][k] for r in cr], [100 / 3, 200 / 3]) for k in (2, 3))
        if BIG:  # after the <= 512 rows, so a text cache built without them is a prefix that text_cache extends
            cr += corpus(big=True)
        out = rs[:N_EVAL] + [(i, a, f"{c}\n\n{iris_caption.tag(st, cuts, ecuts)}{size_text(a, crop)}")
                             for i, a, c, st, crop in cr if i not in hold]
        return out[:ROWS_N] if ROWS_N else out
    return rs[:N_EVAL] + [r for r in rs[N_EVAL:] if r[0] not in hold]


def near_hold(ids):
    """-> ids with a dupe_edges row to a held-out scene or an eval row. An id test is not enough: 15 of scene128's
    128 had a suspected copy, recolour or frame among the corpus's training rows (2026-10-24), so the bench scored
    pictures the student had trained on. Dropped from the buckets, not from rows(), whose order the text cache keys."""
    from pad import db
    with open(f"{HOLD}/real_ids.json") as fh:
        hold = set(json.load(fh)) | set(ids)
    q = ",".join(map(str, hold))
    conn = db.connect()
    got = conn.execute(f"SELECT a_id, b_id FROM dupe_edges WHERE a_id IN ({q}) OR b_id IN ({q})").fetchall()
    conn.close()
    return {i for e in got for i in e} - hold


KEYS = ("magenta", "green", "cyan", "yellow", "red", "blue", "violet", "orange")  # klein_vae_roundtrip.BGS's order
SAID_BG = re.compile(r"\b(black|white) background\b", re.I)


def composite(im, cap):
    """-> (native rgb, caption, key named?). klein_vae_roundtrip.composite keyed every clear pixel to an unnamed
    saturated colour, so 5.8% of rows taught a figure on magenta nobody asked for, and the 13% of opaque pictures
    with a few unpainted pixels (1-60 px, none on the border) carried key-coloured specks inside the drawing
    (docs/generation/student-data-review.md). Clear pixels connected to the border, if they are >= 1% of the
    picture, are a backdrop: the key, said in the caption, unless the caption already names the black or white the
    captioner saw. Every other clear pixel is a pinhole and takes its nearest painted pixel, so it adds no colour."""
    from scipy import ndimage

    from probes.klein_vae_roundtrip import BGS
    a = np.asarray(im.convert("RGBA")).astype(np.float32)
    al = a[..., 3:] / 255
    clear = al[..., 0] < 1
    if not clear.any():
        return a[..., :3].astype(np.uint8), cap, False
    if clear.all():
        return np.zeros(a.shape[:2] + (3,), np.uint8), cap, False
    lab, _ = ndimage.label(clear)
    back = np.isin(lab, np.setdiff1d(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]], 0))
    if back.mean() < 0.01:
        back[:] = False
    idx = ndimage.distance_transform_edt(clear, return_distances=False, return_indices=True)
    under = a[idx[0], idx[1], :3]
    keyed = False
    if back.any():
        said = SAID_BG.search(cap)
        if said:
            bg = np.full(3, 0 if said[1].lower() == "black" else 255, np.float32)
        else:
            pal = np.unique(a[~clear][:, :3].astype(np.int16), axis=0)
            k = int(np.abs(BGS[:, None, :] - pal[None]).max(-1).min(-1).argmax())
            bg, keyed = BGS[k].astype(np.float32), True
            cap = f"{cap.rstrip()} Transparent background, shown as flat {KEYS[k]}."
        under[back] = bg
    return np.rint(a[..., :3] * al + under * (1 - al)).astype(np.uint8), cap, keyed


def _decode(job):
    """-> (id, native rgb, caption, style, crop). A picture past MAX_SIDE is one MAX_SIDE crop at a uniform offset
    seeded by its id, and crop is (H, W, top, left) of the whole, which the caption states; None otherwise."""
    from PIL import Image

    from pad import features
    from probes import iris_caption
    try:
        im = features.fit(Image.open(job[1]))
        w, h = im.size
        crop = None
        if max(h, w) > MAX_SIDE:
            # cut before compositing: its palette scan over a whole 1,558 px picture was 1.97 s of a 2.2 s decode
            rng = np.random.default_rng(job[0])
            top, left = int(rng.integers(0, max(1, h - MAX_SIDE + 1))), int(rng.integers(0, max(1, w - MAX_SIDE + 1)))
            im, crop = im.crop((left, top, min(w, left + MAX_SIDE), min(h, top + MAX_SIDE))), (h, w, top, left)
        a, cap, keyed = composite(im, job[2])
    except Exception:  # noqa: BLE001  (an unreadable file is a dropped row; the count says how many)
        return None
    if min(h, w) < 16:  # native_w/h can predate a re-clean
        return None
    st = iris_caption.style(a)
    if keyed:  # the key stands for "clear", which the palette line does not count
        st = (st[0], st[1] - 1, *st[2:])
    return job[0], a, cap, st, crop


def corpus(big=False):
    """-> [(id, native rgb, qwen3-vl caption, iris_caption.style, crop)] over every live, gated, lossless captioned
    image of 16-512 px (1.12M on 2026-10-23, 20x the 51k scenes), or with `big` the 247k past 512 px as one 512
    crop each (_decode). Those are 34% of the owner's 5s and 21% of the 4s (2026-10-24): a 512 cap left out a third
    of what the generator is for. Stored whole they are 658 Gpx, about 2 TB, so one fixed crop each is decoded once
    (~190 GB) rather than random crops online. Decoded into flat uint8 parts of PART rows that the batches read
    through a memmap: ~100 GB, which no pickle holds in RAM, and no decode in the training loop. A part is done when
    its pkl exists, so the build resumes."""
    import torch

    from pad import db, pg, util
    root = f"{CORPUS}_big" if big else CORPUS
    os.makedirs(root, exist_ok=True)
    if not os.path.exists(f"{root}/rows.pkl"):
        conn = db.connect()
        got = conn.execute(f"""
            SELECT i.id, i.clean_path, c.text FROM images i
            JOIN captions c ON c.image_id = i.id AND c.model = 'qwen3-vl'
            WHERE i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false AND i.clean_path IS NOT NULL
              AND least(i.native_w, i.native_h) >= 16 AND greatest(i.native_w, i.native_h) {'>' if big else '<='} 512
            ORDER BY {pg.draw('i.id')}""").fetchall()
        conn.close()
        with open(f"{root}/rows.pkl", "wb") as fh:
            pickle.dump([tuple(r) for r in got], fh)
    with open(f"{root}/rows.pkl", "rb") as fh:
        jobs = pickle.load(fh)
    out, t0 = [], time.time()
    for k in range(0, len(jobs), PART):
        name = f"{root}/part{k // PART:03d}"
        if not os.path.exists(f"{name}.pkl"):
            meta, off = [], 0
            # style is torch per image: one thread a worker, or 12 workers fight over every core (iris_caption.tagged)
            with open(f"{name}.bin", "wb") as fh, ProcessPoolExecutor(util.cores(), initializer=torch.set_num_threads,
                                                                      initargs=(1,)) as ex:
                for r in ex.map(_decode, jobs[k:k + PART], chunksize=64):
                    if r is not None:
                        fh.write(np.ascontiguousarray(r[1]).tobytes())
                        meta.append((r[0], off, *r[1].shape[:2], r[2], r[3], r[4]))
                        off += r[1].size
            with open(f"{name}.pkl.tmp", "wb") as fh:
                pickle.dump(meta, fh)
            os.replace(f"{name}.pkl.tmp", f"{name}.pkl")
            print(f"corpus{'_big' if big else ''} part {k // PART}: {len(meta)} of {len(jobs[k:k + PART])} rows, "
                  f"{k + PART} done, {time.time() - t0:.0f}s", flush=True)
        with open(f"{name}.pkl", "rb") as fh:
            meta = pickle.load(fh)
        flat = np.memmap(f"{name}.bin", np.uint8, "r")
        # parts built before crops existed carry no crop field, and none of their rows was cropped
        out += [(m[0], flat[m[1]:m[1] + m[2] * m[3] * 3].reshape(m[2], m[3], 3), m[4], m[5], (m[6:] or (None,))[0])
                for m in meta]
    return out


def _redecode(job):
    from PIL import Image
    with Image.open(job[1]) as im:
        if not (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
            return None
    return _decode(job)


def repair(root=CORPUS):
    """Re-composite a built part's rows whose file has alpha through `composite`, in place: the shape is the old
    decode's, so the bytes go back where they were and rows() keeps its order. Caption and style in the part's pkl
    follow, from rows.pkl's caption so a re-run cannot append twice. The text cache is keyed by order and not by
    words, so it is stale until rebuilt. A part is done when its .alpha file exists."""
    import torch

    from pad import util
    with open(f"{root}/rows.pkl", "rb") as fh:
        jobs = {r[0]: r for r in pickle.load(fh)}
    t0 = time.time()
    for k in itertools.count():
        name = f"{root}/part{k:03d}"
        if not os.path.exists(f"{name}.pkl"):
            break
        if os.path.exists(f"{name}.alpha"):
            continue
        with open(f"{name}.pkl", "rb") as fh:
            meta = pickle.load(fh)
        flat, n, keyed = np.memmap(f"{name}.bin", np.uint8, "r+"), 0, 0
        with ProcessPoolExecutor(util.cores(), initializer=torch.set_num_threads, initargs=(1,)) as ex:
            for i, r in enumerate(ex.map(_redecode, [jobs[m[0]] for m in meta], chunksize=64)):
                m = meta[i]
                if r is None or r[1].shape[:2] != (m[2], m[3]):
                    continue
                flat[m[1]:m[1] + r[1].size] = r[1].ravel()
                meta[i] = (*m[:4], r[2], r[3], *m[6:])
                n, keyed = n + 1, keyed + (r[2] != m[4])
        flat.flush()
        with open(f"{name}.pkl.tmp", "wb") as fh:
            pickle.dump(meta, fh)
        os.replace(f"{name}.pkl.tmp", f"{name}.pkl")
        open(f"{name}.alpha", "w").close()
        print(f"repair {name}: {n} of {len(meta)} rows had alpha, {keyed} keyed captions, {time.time() - t0:.0f}s",
              flush=True)


def _hashes(caps):
    return np.array([int.from_bytes(hashlib.blake2b(c.encode(), digest_size=8).digest(), "little", signed=True)
                     for c in caps], np.int64)


def text_cache(caps, path):
    """-> (fp16 (n_tok, TXT_DIM) memmap, offsets (n + 1,)). The two layers DiT-Air found best (the middle and
    ~3/4 depth), each layer-normed and averaged rather than concatenated: half the cache (~5 GB a 26k set).
    A cache over fewer captions is extended (a longer one is refused, not served as a prefix): rows() puts the big crops after the <= 512
    rows for this, so adding them cost 247k captions and not 1.36M. Each row's words are hashed beside it, and a
    row whose words changed is re-encoded and merged in: the order-only key served every caption `repair` rewrote
    the old row's tokens without a word of complaint. A cache that predates the hashes takes the words it is
    first given as its own."""
    h = _hashes(caps)
    path += f"_{TEXT_ENC}" if TEXT_ENC else ""
    old = np.load(f"{path}.off.npy") if os.path.exists(f"{path}.off.npy") else np.zeros(1, np.int64)
    n_old = min(len(old) - 1, len(caps))
    oldh = np.load(f"{path}.hash.npy") if os.path.exists(f"{path}.hash.npy") else h[:n_old]
    stale = np.flatnonzero(oldh[:n_old] != h[:n_old])
    if len(old) - 1 < len(caps) or len(stale):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        from pad import util
        dev = util.device()
        if TEXT_ENC == "iris":
            import iris3b.text  # noqa: F401  (registers the encoder)
            from iris3b.registry import TEXT_ENCODERS

            from probes import iris_caption
            cfg = iris_caption.config().text_encoder
            # the encoder pads every row to max_length: N_TXT caption tokens plus the template's ~10 is the 0.6B's cut
            cfg.hidden_layers, cfg.max_length, cfg.dtype = [32], N_TXT + 16, "bfloat16" if dev == "cuda" else "float32"
            m = TEXT_ENCODERS.build(cfg.name, cfg, device=dev)
            proj = torch.randn((cfg.dim, TXT_DIM), generator=torch.Generator().manual_seed(0)) / cfg.dim ** 0.5
            proj = proj.to(dev)

            @torch.no_grad()
            def enc(cs, fh, off, ck=None, chunk=4096, tok=4096):
                """Each chunk length-sorted and every batch cut to its longest caption: the encoder pads to
                max_length (144 + template) and the decoder is causal with the padding on the right, so the cut
                changes no real token's state. Uncut it ran 31 rows/s on the gate's 150k (2026-10-27), cut 66.
                Batches are filled to tok padded tokens, not a row count: 64 rows of the sorted chunk's longest
                captions OOM'd 37 returned hidden layers at 11.6 GB, 38 minutes in. ck(off) after each chunk
                makes the pass resumable."""
                t0, full = time.time(), m.max_length
                for c in range(0, len(cs), chunk):
                    cc = cs[c:c + chunk]
                    n = [min(len(t), m.caption_budget) for t in m.tokenizer(cc, add_special_tokens=False)["input_ids"]]
                    o, out, i = np.argsort(n, kind="stable"), [None] * len(cc), 0
                    while i < len(o):
                        k = i + 1  # sorted ascending, so the batch's last row sets its length
                        while k < len(o) and (k + 1 - i) * (n[o[k]] + m._suffix_len) <= tok:
                            k += 1
                        b, i = o[i:k], k
                        m.max_length = n[b[-1]] + m._suffix_len
                        e = m.encode([cc[j] for j in b])
                        x = F.layer_norm(e.embeddings[:, :, 0].float(), (cfg.dim,)) @ proj
                        for j, xr, mk in zip(b, x, e.mask.bool()):
                            out[j] = xr[mk].half().cpu().numpy()
                    m.max_length = full
                    for a in out:
                        fh.write(a.tobytes())
                        off.append(off[-1] + len(a))
                    if ck:
                        ck(off)
                    print(f"text {c + len(cc)}/{len(cs)} {time.time() - t0:.0f}s", flush=True)
        else:
            tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
            m = AutoModel.from_pretrained(TEXT_MODEL, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

        @torch.no_grad()
        def enc0(cs, fh, off):
            t0 = time.time()
            for i in range(0, len(cs), 32):
                b = tok(cs[i:i + 32], padding=True, truncation=True, max_length=N_TXT, return_tensors="pt").to(dev)
                hs = m(**b, output_hidden_states=True).hidden_states
                e = sum(F.layer_norm(hs[k].float(), (TXT_DIM,)) for k in TEXT_LAYERS) / len(TEXT_LAYERS)
                for x, mk in zip(e, b["attention_mask"].bool()):
                    fh.write(x[mk].half().cpu().numpy().tobytes())
                    off.append(off[-1] + int(mk.sum()))
                if i % 3200 == 0:
                    print(f"text {i}/{len(cs)} {time.time() - t0:.0f}s", flush=True)

        enc = enc if TEXT_ENC == "iris" else enc0
        if len(stale):
            print(f"text: {len(stale)} of {n_old} cached rows changed words", flush=True)
            soff = [0]
            with open(f"{path}.stale.bin", "wb") as fh:
                enc([caps[i] for i in stale], fh, soff)
            src = np.memmap(f"{path}.bin", np.float16, "r", shape=(int(old[-1]), TXT_DIM))
            new = np.memmap(f"{path}.stale.bin", np.float16, "r", shape=(soff[-1], TXT_DIM))
            off, prev = [0], 0
            with open(f"{path}.tmp.bin", "wb") as fh:
                for j, i in enumerate([*stale, n_old]):  # runs of unchanged rows copied whole, then the new row
                    for k in range(old[prev], old[i], 1 << 18):  # 512 MB a write: a run can be most of 154 GB
                        fh.write(src[k:min(old[i], k + (1 << 18))].tobytes())
                    off += list(off[-1] + old[prev + 1:i + 1] - old[prev])
                    if i < n_old:
                        fh.write(new[soff[j]:soff[j + 1]].tobytes())
                        off.append(off[-1] + soff[j + 1] - soff[j])
                    prev = i + 1
            del src, new
            os.replace(f"{path}.tmp.bin", f"{path}.bin")
            os.remove(f"{path}.stale.bin")
            old = np.array(off, np.int64)
            np.save(f"{path}.off.npy", old)
            np.save(f"{path}.hash.npy", h[:n_old])
        off = list(old)
        with open(f"{path}.bin", "ab" if len(old) > 1 else "wb") as fh:
            fh.truncate(int(old[-1]) * TXT_DIM * 2)  # an extension that died midway left tokens no offset names
            def ck(off):  # what a resume needs: the bytes on disk, their offsets and the rows' words
                fh.flush()
                np.save(f"{path}.off.npy", np.array(off))
                np.save(f"{path}.hash.npy", h[:len(off) - 1])
            enc(caps[len(old) - 1:], fh, off, ck) if TEXT_ENC == "iris" else enc(caps[len(old) - 1:], fh, off)
        np.save(f"{path}.off.npy", np.array(off))
        del m
    off = np.load(f"{path}.off.npy")
    assert len(off) == len(caps) + 1, f"{path} was built over {len(off) - 1} captions, not {len(caps)}"
    if not os.path.exists(f"{path}.hash.npy") or len(stale) or len(old) - 1 < len(caps):
        np.save(f"{path}.hash.npy", h)
    return np.memmap(f"{path}.bin", np.float16, "r", shape=(int(off[-1]), TXT_DIM)), off


LR_WORDS = re.compile(r"\b(left|right)\b", re.I)  # 2.5% of corpus captions: a mirrored picture would contradict them


def noise_scale(sq, big, k):
    """-> unbiased (|G|^2, tr(Σ)) per micro-batch, from k micro-batch gradients' squared norms and their mean's."""
    small = float(np.mean(sq))
    return (k * big - small) / (k - 1), (small - big) * k / (k - 1)


def rewarm(train_s, start):
    """WSD-S's ramp back to LR over REWARM_S after a resume at start; 1 when off."""
    return min(1.0, (train_s - start) / REWARM_S + 1e-3) if REWARM_S else 1.0


def cool(train_s):
    """The WSD decay's LR factor at train_s: 1 before the last COOL_S of TRAIN_S, then down to 0."""
    if not COOL_S:
        return 1.0
    left = min(1.0, max(0.0, (TRAIN_S - train_s) / COOL_S))
    return 1 - (1 - left) ** 0.5 if COOL_SQRT else left


def side(n, b=BUCKET):
    return -(-n // b) * b


def mirror(v, w, flip):
    """v (B, C, H, W) mirrored within each flipped row's picture width w (B,), its padding kept on the right. A mirror
    of the whole canvas put the picture at x = W - w: off RoPE's origin, where sampling always puts it, and by a
    sub-patch phase whenever w is not a multiple of 8 (TRAIN_BUCKET 8, so 7 in 8 flipped scenes; found 2026-10-26)."""
    import torch
    ar = torch.arange(v.shape[-1], device=v.device)
    ix = torch.where(flip[:, None], (w[:, None] - 1 - ar) % v.shape[-1], ar)  # the padding maps onto itself
    return v.gather(3, ix[:, None, None].expand_as(v))


def build(enc_dim=0):
    import torch
    import torch.utils.checkpoint
    import torch.nn.functional as F
    from torch import nn
    H = DIM // 64

    from torch.nn.attention.varlen import varlen_attn

    def packed(ym, n):
        """make() left-pads the text and the null token follows it, so a row of n tokens is [pads | text, null,
        image]: two contiguous runs, which flash's varlen takes as two sequences (the pads see only each other and
        nothing reads them). A boolean key mask kept SDPA off flash: 13.2 against 7.5 ms fwd+bwd at 2 x 4160
        tokens, and the arm without it was 0.216 against 0.225 s/step on the corpus draws (2026-10-25).
        -> (cu_seq (2B + 1,) int32, n)."""
        B, L = ym.shape
        st = torch.arange(B, device=ym.device) * n
        cu = torch.stack([st, st + L - ym.sum(1)], 1).flatten()
        return torch.cat([cu, cu.new_full((1,), B * n)]).int(), n

    def mod(x, shift, scale):
        return x * (1 + scale[:, None]) + shift[:, None]

    def rope(x, cs, sn):
        """x (B, H, N, 64), cs/sn (B, 1, N, 32): rotate pairs; the first 16 frequencies are y, the rest x."""
        x1, x2 = x.unflatten(-1, (32, 2)).unbind(-1)
        return torch.stack([x1 * cs - x2 * sn, x1 * sn + x2 * cs], -1).flatten(-2)

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2 = nn.LayerNorm(DIM, elementwise_affine=False), nn.LayerNorm(DIM, elementwise_affine=False)
            s.qkv, s.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
            s.qn, s.kn = nn.RMSNorm(64), nn.RMSNorm(64)
            s.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(approximate="tanh"), nn.Linear(4 * DIM, DIM))
            s.table = nn.Parameter(torch.zeros(6, DIM))  # adaLN-single's per-block part; zero, so blocks start as identity

        def forward(s, x, c6, pe, nt, am):
            a, b, g1, d, e, g2 = (c6 + s.table).unbind(1)
            q, k, v = s.qkv(mod(s.n1(x), a, b)).unflatten(-1, (3, H, 64)).permute(2, 0, 3, 1, 4)
            q, k = s.qn(q), s.kn(k)
            q = torch.cat([q[:, :, :nt], rope(q[:, :, nt:], *pe)], 2)
            k = torch.cat([k[:, :, :nt], rope(k[:, :, nt:], *pe)], 2)
            if isinstance(am, tuple):  # (cu_seq, row length) from packed()
                qf, kf, vf = (u.transpose(1, 2).reshape(-1, H, 64).to(v.dtype) for u in (q, k, v))
                h = varlen_attn(qf, kf, vf, am[0], am[0], am[1], am[1]).reshape(x.shape)
            else:
                h = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).flatten(2)
            x = x + g1[:, None] * s.proj(h)
            return x + g2[:, None] * s.mlp(mod(s.n2(x), d, e))

    class DecBlock(nn.Module):
        def __init__(s):
            super().__init__()
            s.dw = nn.Conv2d(DEC, DEC, 3, padding=1, groups=DEC)
            s.n = nn.LayerNorm(DEC, elementwise_affine=False)
            s.ada = nn.Linear(DEC, 3 * DEC)
            s.mlp = nn.Sequential(nn.Linear(DEC, 4 * DEC), nn.GELU(approximate="tanh"), nn.Linear(4 * DEC, DEC))
            nn.init.zeros_(s.ada.weight), nn.init.zeros_(s.ada.bias)

        def forward(s, h, cp):  # h, cp: (B, H, W, DEC)
            return s.mix(h + s.dw(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1), cp)

        def mix(s, h, cp):  # apart from the conv, which pins dynamo to one picture size per graph
            sh, sc, g = s.ada(cp).chunk(3, -1)
            return h + g * s.mlp(s.n(h) * (1 + sc) + sh)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(4 * PATCH * PATCH, DIM)  # RGB + the mask channel
            s.temb = nn.Sequential(nn.Linear(256, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
            s.ada = nn.Linear(DIM, 6 * DIM)
            if TEXT == "pooled":
                s.cemb = nn.Sequential(nn.Linear(TXT_DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
            else:
                s.txt = nn.Sequential(nn.Linear(TXT_DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
                s.null = nn.Parameter(torch.randn(1, 1, DIM) * 0.02)
            s.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
            s.fn, s.fada = nn.LayerNorm(DIM, elementwise_affine=False), nn.Linear(DIM, 2 * DIM)
            s.cond = nn.Linear(DIM, DEC * PATCH * PATCH)  # one token -> a distinct condition per pixel it covers
            s.dinp = nn.Conv2d(4, DEC, 3, padding=1)
            s.dec = nn.ModuleList(DecBlock() for _ in range(DEC_DEPTH))
            s.dn, s.dada = nn.LayerNorm(DEC, elementwise_affine=False), nn.Linear(DEC, 2 * DEC)
            s.out = nn.Linear(DEC, 3)
            s.rp = nn.Sequential(nn.Linear(DIM, 2048), nn.SiLU(), nn.Linear(2048, enc_dim)) if enc_dim else None
            if REG:  # registered last, so a pre-REG checkpoint's parameter list (and EMAs) is this one's prefix
                assert enc_dim and TEXT == "tokens", "REG's token is REPA's CLS, in the tokens text's prefix"
                s.reg_in, s.reg_out = nn.Linear(enc_dim, DIM), nn.Linear(DIM, enc_dim)
            f = torch.exp(-math.log(1e4) * torch.arange(16) / 16)
            s.register_buffer("freq", f, persistent=False)
            for m in (s.ada, s.fada, s.dada, s.out):
                nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

        def pe(s, gh, gw, dev):
            yx = torch.stack(torch.meshgrid(torch.arange(gh, device=dev), torch.arange(gw, device=dev), indexing="ij"), -1)
            ang = torch.cat([yx[..., :1] * s.freq, yx[..., 1:] * s.freq], -1).reshape(1, gh * gw, 32)
            return ang.cos()[:, None], ang.sin()[:, None]

        def forward(s, z, m, t, y, ym, route=0.0, want=False, zc=None):
            """z (B, 3, H, W) noisy, m (B, 1, H, W) the picture's extent, t (B,), y (B, L, TXT_DIM) text tokens and
            ym (B, L) their mask (pooled: y (B, TXT_DIM)). -> x0 (B, 3, H, W); want: and (REPA features, the
            token indices TREAD routed through block REPA_AT or None). zc (B, enc_dim): REG's noisy CLS (None: pure
            noise); its x-prediction is left in s.reg_pred."""
            B, _, Hh, Ww = z.shape
            gh, gw = Hh // PATCH, Ww // PATCH
            f = torch.exp(-math.log(1e4) * torch.arange(128, device=t.device) / 128) * t[:, None] * 1000
            c = s.temb(torch.cat([f.sin(), f.cos()], 1))
            if TEXT == "pooled":
                c = c + s.cemb(y)
            c6 = s.ada(F.silu(c)).unflatten(1, (6, DIM))
            zm = torch.cat([z, m], 1)
            x = s.inp(F.pixel_unshuffle(zm, PATCH).flatten(2).transpose(1, 2))
            cs, sn = (p.expand(B, -1, -1, -1) for p in s.pe(gh, gw, z.device))
            if TEXT == "pooled":
                nt, am = 0, None
            else:
                pre = [s.txt(y), s.null.expand(B, -1, -1)]
                if REG:  # after the null token, in packed()'s second run, and outside TREAD's routing
                    zc = torch.randn(B, s.reg_in.in_features, device=z.device) if zc is None else zc
                    pre.append(s.reg_in(zc.to(x.dtype))[:, None])
                x = torch.cat([*pre, x], 1)
                nt = len(pre) - 1 + y.shape[1]
                keep = torch.cat([ym, torch.ones(B, nt - y.shape[1] + gh * gw, dtype=torch.bool, device=z.device)], 1)
                am = packed(ym, nt + gh * gw) if z.is_cuda else keep[:, None, None]  # varlen is CUDA only
            r0, r1 = 2, DEPTH - 4

            def ck(f, *a):
                if ACT_CKPT and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(f, *a, use_reentrant=False)
                return f(*a)
            for i, b in enumerate(s.blocks):
                if route and i == r0:  # TREAD: a random subset of image tokens through r0 .. r1-1, the rest wait
                    full, n = x, gh * gw
                    idx = torch.rand(B, n, device=z.device).argsort(1)[:, :max(1, round(n * (1 - route)))]
                    gi = idx[..., None].expand(-1, -1, DIM)
                    x = torch.cat([full[:, :nt], full[:, nt:].gather(1, gi)], 1)
                    pe = tuple(p.gather(2, idx[:, None, :, None].expand(-1, 1, -1, 32)) for p in (cs, sn))
                    am_i = None if am is None else packed(ym, x.shape[1]) if z.is_cuda else torch.cat(
                        [am[..., :nt], am[..., nt:].gather(3, idx[:, None, None])], 3)
                if route and i == r1:
                    x = torch.cat([x[:, :nt], full[:, nt:].scatter(1, gi, x[:, nt:])], 1)
                routed = route and r0 <= i < r1
                x = ck(b, x, c6, pe if routed else (cs, sn), nt, am_i if routed else am)
                if want and i == REPA_AT - 1:
                    feats = s.rp(x[:, nt:]), idx if routed else None
            sh, sc = s.fada(c).chunk(2, -1)
            if REG:  # ponytail: a side channel rather than a third return shape for every caller
                s.reg_pred = s.reg_out(mod(s.fn(x[:, nt - 1:nt]), sh, sc))[:, 0]
            tok = mod(s.fn(x[:, nt:]), sh, sc)
            cp = F.pixel_shuffle(s.cond(tok).transpose(1, 2).reshape(B, -1, gh, gw), PATCH).permute(0, 2, 3, 1)
            cp = F.silu(cp)
            h = s.dinp(zm).permute(0, 2, 3, 1)
            for b in s.dec:
                h = ck(b, h, cp)
            sh, sc = s.dada(cp).chunk(2, -1)
            out = s.out(s.dn(h) * (1 + sc) + sh).permute(0, 3, 1, 2)
            return (out, feats) if want else out

    return Net()


def repa_cos(feat, idx, h, m):
    """Mean cosine of the projected tokens feat (B, n, D) to the encoder's patch tokens h (B, N, D) over the tokens
    inside the picture (m (B, 1, H, W)); idx (B, n) is TREAD's routed subset of the N, or None for all of them."""
    import torch.nn.functional as F
    keep = F.avg_pool2d(m, PATCH).flatten(1) > 0.5  # the padding has nothing to align to
    if idx is not None:
        h, keep = h.gather(1, idx[..., None].expand(-1, -1, h.shape[-1])), keep.gather(1, idx)
    cos = F.cosine_similarity(feat.float(), h.float(), -1)
    return (cos * keep).sum() / keep.sum().clamp(min=1)


def unroll(f, z, ts, k):
    """Euler from z along ts with f(z, t) -> the guided x-prediction, without grad, then step k's x again with grad,
    entering the output at its Euler coefficient. Every carry is detached (ADT's eq. 11), so the gradient reaching
    step k is the output's own, neither exploding nor vanishing with the path's length, and the graph is one forward."""
    import torch
    with torch.no_grad():
        for i, (t0, t1) in enumerate(itertools.pairwise(ts)):
            if i == k:
                zk = z
            z = z + (t1 - t0) * (z - f(z, t0)) / t0
    t0 = ts[k]
    x = f(zk, ts[k])
    return z + (ts[k] - ts[k + 1]) / t0 * (x - x.detach())


def stops(f, z, ts, tq):
    """Euler along each row's schedule ts (n, steps + 1) from z with f(z, t (n,)) -> the guided x-prediction, no
    grad -> each row's state at its own tq (n,), off the step that crosses it. Per row because generate shifts the
    schedule by the picture's own size, not its canvas's. Between two steps the Euler path is linear in t, so the
    state at any tq is one the sampler passes through. Stops once every row is past."""
    import torch
    out = torch.empty_like(z)
    with torch.no_grad():
        for i in range(ts.shape[1] - 1):
            t0, t1 = ts[:, i], ts[:, i + 1]
            x = f(z, t0)
            hit = (tq <= t0) & (tq > t1)
            if hit.any():
                tt, th = tq[hit].view(-1, 1, 1, 1), t0[hit].view(-1, 1, 1, 1)
                out[hit] = z[hit] + (tt - th) * (z[hit] - x[hit]) / th
            if (tq > t1).all():
                break
            z = z + (t1 - t0).view(-1, 1, 1, 1) * (z - x) / t0.view(-1, 1, 1, 1)
    return out


def bridge(z, t, k, ed):
    """A native state z (1, 3, h, w) at t -> Iris's display state at t_display(t, k), exact in distribution.
    With native noise avg_pool(ed, k) k, display noise ed and t_display's equal SNR, the native state upsampled and
    scaled by (1 - td) / (1 - t) carries the display state's low-frequency half; ed less its block means is the
    within-block half, which no native state holds, so it is drawn fresh."""
    import torch.nn.functional as F
    from probes.iris_teacher import t_display
    td = t_display(t, k)
    up = lambda a: a.repeat_interleave(k, 2).repeat_interleave(k, 3)
    return up(z) * (1 - td) / (1 - t) + td * (ed - up(F.avg_pool2d(ed, k)))


def snap(nat, n):
    """(3, h, w) [-1, 1] -> the same on n k-means colours in Oklab, iris_caption.snap's palette, no grad."""
    from probes.pixcolor import from_oklab, kmeans, nearest, oklab
    lab = oklab(nat.detach().permute(1, 2, 0).reshape(1, -1, 3))
    return from_oklab(nearest(lab, kmeans(lab, n))).reshape(*nat.shape[1:], 3).permute(2, 0, 1)


def smi():
    q = "--query-gpu=utilization.gpu,power.draw,memory.used"
    return subprocess.run(["nvidia-smi", q, "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True).stdout.strip()


def optimizer(net):
    import torch
    mat = [p for n, p in net.named_parameters() if p.ndim == 2 and ("blocks." in n or "dec." in n) and "table" not in n]
    ids = {id(p) for p in mat}
    rest = [p for p in net.parameters() if id(p) not in ids]
    reg = [p for n, p in net.named_parameters() if n.startswith("reg_")]  # its own, last: a pre-REG resume loads the rest
    rest = [p for p in rest if all(p is not q for q in reg)]
    adam = torch.optim.AdamW(rest if OPT == "muon" else [p for p in net.parameters() if all(p is not q for q in reg)],
                             lr=LR, betas=(0.9, 0.95), weight_decay=0)
    extra = [torch.optim.AdamW(reg, lr=LR, betas=(0.9, 0.95), weight_decay=0)] if reg else []
    if OPT != "muon":
        return [adam, *extra]
    # match_rms_adamw scales the orthogonalised update to AdamW's RMS, so one LR serves both groups
    return [adam, torch.optim.Muon(mat, lr=LR, weight_decay=WD, adjust_lr_fn="match_rms_adamw"), *extra]


def dmd_teacher(rs, buckets, dev):
    """-> (Iris-LoRA on the card, its null text, the pool's row indices, {row: Iris text}, the position caches).
    The pool's Iris text is encoded once into a file beside OUT: the 8 GB encoder and the 6 GB DiT do not share the
    card (iris_kd_cache), and a caption's layerwise states are ~6 MB, so the pool lives on the CPU."""
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    from probes.iris_lora import TARGETS
    from probes.iris_roundtrip import config
    from probes.iris_roundtrip import load as load_iris
    from probes.iris_teacher import LORA
    cand = sorted(k for v in buckets.values() for k in v if 64 <= min(rs[k][1].shape[:2])
                  and max(rs[k][1].shape[:2]) <= DMD_SIDE)
    path = f"{os.path.dirname(OUT)}/dmd_pool_{DMD_N}_{DMD_SIDE}.pt"
    cfg = config()
    if not os.path.exists(path):
        pick = sorted(np.random.default_rng(3).choice(cand, min(DMD_N, len(cand)), replace=False).tolist())
        enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device=dev)
        ys = []
        with torch.no_grad():
            for i in range(0, len(pick), 4):  # iris_caption: more than 4 long captions OOM beside the encoder
                e = enc.encode([rs[k][2] for k in pick[i:i + 4]])
                ys += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
                if i % 256 == 0:
                    print(f"DMD pool: {i + 4}/{len(pick)} captions encoded", flush=True)
            nl = enc.null("")
        torch.save({"ids": [rs[k][0] for k in pick], "y": ys,
                    "null": nl.embeddings[0][nl.mask[0].bool()].to(torch.bfloat16).cpu()}, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)
        del enc, nl
        torch.cuda.empty_cache()
    pool = torch.load(path)
    at = {rs[k][0]: k for k in cand}
    rows_ = [at[i] for i in pool["ids"] if i in at]
    ys = {at[i]: y for i, y in zip(pool["ids"], pool["y"]) if i in at}
    print(f"DMD pool: {len(rows_)} of {len(pool['ids'])} captions are training rows here", flush=True)
    model = load_iris(cfg).requires_grad_(False)
    ck = torch.load(LORA)
    r = next(v.shape[0] for k, v in ck["lora"].items() if "lora_A" in k)
    model = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), model)
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}, strict=False)
    model = model.to(torch.bfloat16).eval().to(dev)
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]  # see iris_caption.forward
    return model, pool["null"].to(dev), rows_, ys, pos


def opkd_teacher(rs, buckets, dev):
    """-> (the deployed Iris on the card, deploy's sampler, the null text, {canvas: [row]}, the held-out rows,
    row -> {"c": caption, "n": style-less} text on the card). A caption's tokens are (L, 12, 2560) bf16, ~9 MB, so a
    1,024-row pool's two sets would be 19 GB of RAM beside the 10 GB data pickle: one file per row, mmapped per use.
    They are encoded before the student is on the card (the encoder is 8 GB) and kept, so a resume encodes nothing."""
    import torch

    from pad.gen import config, iris
    s = config.load("pad/gen/recipes/deploy.toml", config.Draw).sampler
    cand = sorted(k for v in buckets.values() for k in v if 64 <= min(rs[k][1].shape[:2])
                  and max(rs[k][1].shape[:2]) <= OPKD_SIDE)
    pick = np.random.default_rng(5).permutation(cand)[:OPKD_N].tolist()
    d = f"{os.path.dirname(OUT)}/opkd_pool"
    os.makedirs(d, exist_ok=True)
    cfg = iris.config()
    # a row's caption differs by DATA (corpus tags and size line), so the file names the caption, not the id alone
    name = lambda k: f"{d}/{rs[k][0]}_{zlib.crc32(rs[k][2].encode()):08x}"
    todo = [k for k in pick if not os.path.exists(f"{name(k)}.pt")]
    if todo or not os.path.exists(f"{d}/null.pt"):
        enc = iris.encoder(cfg, dev)
        for i in range(0, len(todo), 32):
            ks = todo[i:i + 32]
            caps = [rs[k][2] for k in ks]
            ys = iris.real_tokens(enc, caps + [c.rsplit("\n\n", 1)[0] for c in caps])
            for j, k in enumerate(ks):  # tmp + replace: a truncated file would fail the run at its first use
                torch.save({"c": ys[j], "n": ys[len(ks) + j]}, f"{name(k)}.tmp")
                os.replace(f"{name(k)}.tmp", f"{name(k)}.pt")
            print(f"OPKD pool: {i + len(ks)}/{len(todo)} captions encoded", flush=True)
        nl = enc.null("")
        torch.save(nl.embeddings[0][nl.mask[0].bool()].to(torch.bfloat16).cpu(), f"{d}/null.pt")
        del enc, nl
        torch.cuda.empty_cache()
    ck = torch.load(OPKD_LORA)
    model = iris.add_lora(iris.load(cfg, "int8"), iris.rank_of(ck["lora"]),  # int8: deploy's, so the target is what draws
                          {k: v.to(torch.bfloat16) for k, v in ck["lora"].items()}).to(torch.bfloat16).eval()
    model.requires_grad_(False)
    groups = {}
    for k in pick[OPKD_EVAL:]:
        h, w = rs[k][1].shape[:2]
        groups.setdefault((side(h, TRAIN_BUCKET), side(w, TRAIN_BUCKET)), []).append(k)
    print(f"OPKD pool: {len(pick)} rows of {len(cand)}, {len(groups)} canvases, teacher {OPKD_LORA}", flush=True)

    def tokens(k):
        return {n: v.to(dev) for n, v in torch.load(f"{name(k)}.pt", mmap=True).items()}
    return model, s, torch.load(f"{d}/null.pt").to(dev), groups, pick[:OPKD_EVAL], tokens


def main():
    import torch
    import torch.nn.functional as F
    torch.set_float32_matmul_precision("high")
    from pad import util
    os.makedirs(OUT, exist_ok=True)
    dev = util.device(fallback=False)  # PAD_DEVICE=cpu is the smoke run
    if BENCH_SIDE:
        rs = [(i, np.random.default_rng(i).integers(0, 256, (BENCH_SIDE, BENCH_SIDE, 3), dtype=np.uint8), "a")
              for i in range(N_EVAL + 64)]
        tv, toff = np.zeros((len(rs) * 8, TXT_DIM), np.float16), np.arange(0, len(rs) * 8 + 1, 8)
    else:
        rs = rows()
        # a ROWS_N run keeps its own cache: text_cache extends a shorter cache but does not serve a longer one's prefix,
        # and its stale-row merge would cut the full 145 GB file down to the subset
        tv, toff = text_cache([r[2] for r in rs], f"{os.path.dirname(OUT)}/text_{DATA}_{MAX_SIDE}"
                              + (f"_n{ROWS_N}" if ROWS_N else ""))
    sr = None
    if not BENCH_SIDE and DATA != "sprites":  # encoded before any net is on the card: TEXT_ENC=iris's 4B OOM'd
        with open(f"{HOLD}/data.pkl", "rb") as fh:  # beside the student, its optimizer and DINOv3 (2026-10-27)
            sr = pickle.load(fh)
        sv, soff = text_cache([c for _, _, c in sr], f"{os.path.dirname(OUT)}/text_scene128")
    print(f"{len(rs)} rows, {len(rs) - N_EVAL} train", flush=True)
    # A sequence is 1 + text + image tokens. Counting only the image ones made a 16 px bucket 2,048 sprites x ~47
    # text tokens and OOM'd the tokens arm at step 22. Both arms count text, so kill-gate 4 differs only in the path.
    n_txt = 1 + int(np.percentile(np.diff(toff), 90))

    def per(hw, lt=n_txt):
        return max(1, TOKENS // (hw[0] * hw[1] // PATCH ** 2 + lt))
    # A batch pads its text to its longest caption, which was 8.3% of the corpus run's tokens (p10 36, p90 86
    # tokens). Bucketing by caption-length octile as well cuts that to 1.0% and sizes each batch by its bin's
    # longest: +6.1% real pixels per token on a simulated 20k draws, at the price of length-homogeneous batches.
    lens = np.diff(toff)
    edges = np.quantile(lens[N_EVAL:len(rs)], np.linspace(0, 1, LEN_BINS + 1)[1:-1])
    extra = set(json.load(open(f"{PREF_HOLD}/real_ids.json"))) if PREF_HOLD else set()
    buckets, near = {}, set() if BENCH_SIDE else near_hold([r[0] for r in rs[:N_EVAL]] + sorted(extra)) | extra
    for k in (k for k in range(N_EVAL, len(rs)) if rs[k][0] not in near and min(rs[k][1].shape[:2]) >= MIN_SIDE):
        buckets.setdefault((side(rs[k][1].shape[0], TRAIN_BUCKET), side(rs[k][1].shape[1], TRAIN_BUCKET),
                            int(np.searchsorted(edges, lens[k], "right"))), []).append(k)
    lmax = {key: 1 + int(lens[v].max()) for key, v in buckets.items()}
    print(f"{len(rs) - N_EVAL - sum(map(len, buckets.values()))} train rows dropped as near a held-out one"
          + (f" or under {MIN_SIDE} px" if MIN_SIDE else ""), flush=True)
    keys = list(buckets)
    if DUMP_ROWS:
        pool = [k for v in buckets.values() for k in v]
        pick = np.random.default_rng(0).choice(pool, min(DUMP_ROWS, len(pool)), replace=False)
        json.dump([[int(k), int(rs[k][0]), rs[k][2], *map(int, rs[k][1].shape[:2])] for k in pick], open(f"{OUT}/rows.json", "w"))
        print(f"DUMP_ROWS: {len(pick)} of {len(pool)} train rows -> {OUT}/rows.json", flush=True)
        return
    hib = {}
    if PREF:
        z = np.load(PREF)
        hi = set(z["ids"][z["scores"] >= PREF_CUT].tolist())
        hib = {key: g for key, v in buckets.items() if (g := [k for k in v if rs[k][0] in hi])}
        print(f"PREF: {sum(map(len, hib.values()))} rows at >= {PREF_CUT}, {PREF_P} of draws", flush=True)
    hkeys = list(hib)
    hpr = np.array([len(hib[k]) for k in hkeys], float) / max(1, sum(map(len, hib.values())))
    pr = np.array([len(buckets[k]) for k in keys], float)
    pr /= pr.sum()

    def make(idx, hw, ims=None):
        """-> pinned CPU tensors: x0 uint8 (B, 3, H, W), mask (B, 1, H, W), text (B, L, TXT_DIM) + mask (B, L),
        whether each may be flipped (B,) and the rows (B,). ims in place of the rows' pictures (DDO's samples of their captions)."""
        hh, ww = hw
        x = np.full((len(idx), hh, ww, 3), 128, np.uint8)
        m = np.zeros((len(idx), 1, hh, ww), np.float32)
        lens = [int(toff[k + 1] - toff[k]) for k in idx]
        y = np.zeros((len(idx), max(lens), TXT_DIM), np.float16)
        ym = np.zeros((len(idx), max(lens)), bool)
        for j, k in enumerate(idx):
            a = rs[k][1] if ims is None else ims[j]
            x[j, :a.shape[0], :a.shape[1]] = a  # top-left: RoPE's origin is the picture's corner
            m[j, 0, :a.shape[0], :a.shape[1]] = 1
            y[j, y.shape[1] - lens[j]:] = tv[toff[k]:toff[k + 1]]  # left-padded: packed() needs the pads first
            ym[j, y.shape[1] - lens[j]:] = True
        # may flip; a crop's caption names its x offset, which a mirror would make wrong
        ok = np.array([not LR_WORDS.search(rs[k][2]) and " crop at x " not in rs[k][2] for k in idx])
        return tuple(torch.from_numpy(v).pin_memory() for v in (x.transpose(0, 3, 1, 2), m, y, ym, ok, np.asarray(idx)))

    kd = None
    if KD:
        from probes import iris_kd_cache, iris_teacher
        meta, flat = iris_kd_cache.load(KD)
        at = {rs[k][0]: k for k in range(N_EVAL, len(rs))}
        kd = {}
        for (rid, d), (t, *_rest, h, w) in meta.items():
            if rid in at:
                kd.setdefault((side(h), side(w)), []).append((at[rid], d, t))
        kd_keys = list(kd)
        kd_pr = np.array([len(kd[k]) for k in kd_keys], float)
        kd_pr /= kd_pr.sum()
        with open(TEACHER) as fh:
            bias = json.load(fh)
        kd_w = {t: bias[str(t)]["w"] for t in iris_teacher.TS}
        if os.environ.get("KD_W"):  # a fixed mix: GNS compares KD_W=1 (the teacher's x0) against 0 on the same draws
            kd_w = {t: float(os.environ["KD_W"]) for t in iris_teacher.TS}
        print(f"KD: {sum(map(len, kd.values()))} cached draws, w {kd_w}", flush=True)

    if SYN:  # 32 px canvases as DUO_START groups them: at TRAIN_BUCKET 8, 3k draws would be mostly batches of one
        zs = np.load(SYN, allow_pickle=True)
        k_of = {int(r[0]): k for k, r in enumerate(rs)}
        syn, syn_g = {}, {}
        for i, a in zip(zs["ids"], zs["ims"]):
            k = k_of.get(int(i))
            if k is not None and k >= N_EVAL and a.shape[:2] == rs[k][1].shape[:2]:
                syn[k] = a[..., :3]
                syn_g.setdefault((side(a.shape[0], 32), side(a.shape[1], 32)), []).append(k)
        syn_keys = list(syn_g)
        syn_pr = np.array([len(syn_g[q]) for q in syn_keys], float) / len(syn)
        print(f"SYN: {len(syn)} of {len(zs['ids'])} draws matched train rows, {len(syn_keys)} canvases, p {SYN_P}, t >= {SYN_T}", flush=True)

    def draw(step):
        if DDO:  # a real batch and a pool batch of the same token budget
            rng = np.random.default_rng(5 * 10 ** 7 + step)
            hw = f_keys[rng.choice(len(f_keys), p=f_pr)]
            pick = [fpool[hw][i] for i in rng.choice(len(fpool[hw]), per(hw))]
            return draw_real(step)[0], make([p[0] for p in pick], hw, [p[1] for p in pick])
        return draw_real(step)

    def draw_real(step):
        rng = np.random.default_rng(10 ** 7 + step)
        if SYN and rng.random() < SYN_P:
            hw = syn_keys[rng.choice(len(syn_keys), p=syn_pr)]
            ks = rng.choice(syn_g[hw], min(len(syn_g[hw]), per(hw)), replace=False).tolist()
            return make(ks, hw, [syn[k] for k in ks]), "syn"
        if kd and rng.random() < KD_P:
            hw = kd_keys[rng.choice(len(kd_keys), p=kd_pr)]
            n = per(hw)
            pick = [kd[hw][i] for i in rng.choice(len(kd[hw]), n)]
            tg = np.zeros((n, hw[0], hw[1], 3), np.float32)
            for j, (k, d, _) in enumerate(pick):
                a = iris_kd_cache.target(meta, flat, rs[k][0], d)
                tg[j, :a.shape[0], :a.shape[1]] = a
            return make([p[0] for p in pick], hw), (torch.from_numpy(tg.transpose(0, 3, 1, 2)).pin_memory(), pick)
        if hib and rng.random() < PREF_P:
            key = hkeys[rng.choice(len(hkeys), p=hpr)]
            return make(rng.choice(hib[key], per(key[:2], lmax[key])), key[:2]), None
        key = keys[rng.choice(len(keys), p=pr)]
        return make(rng.choice(buckets[key], per(key[:2], lmax[key])), key[:2]), None

    def kd_batch(x0, tk):
        """-> (t, eps, x0 target) for a KD batch: the teacher's draw re-made from its seed, the target mixed per t."""
        tg, pick = tk
        tg = tg.to(dev, non_blocking=True)
        t = torch.tensor([p[2] for p in pick], device=dev)
        ws = torch.tensor([float(np.interp(p[2], iris_teacher.TS, [kd_w[s] for s in iris_teacher.TS])) for p in pick],
                          device=dev)[:, None, None, None]
        eps = torch.randn_like(x0)
        for j, (k, d, _) in enumerate(pick):
            h, w = rs[k][1].shape[:2]
            eps[j, :, :h, :w] = iris_teacher.noise(iris_kd_cache.seed(rs[k][0]), d, h, w, k=TEACHER_K, device=dev)[1][0]
        return t, eps, (1 - ws) * x0 + ws * tg

    def gpu(b):
        x, m, y, ym = (v.to(dev, non_blocking=True) for v in b[:4])
        x = x.float() / 127.5 - 1
        if TEXT == "pooled":  # the masked mean of the same tokens: kill-gate 4 differs in the path, not the text
            y = (y.float() * ym[..., None]).sum(1) / ym.sum(1, keepdim=True)
        return x, m, y.float() if TEXT == "pooled" or dev != "cuda" else y.to(torch.bfloat16), ym

    if DMD:
        iris, iris_null, dmd_rows, iris_y, iris_pos = dmd_teacher(rs, buckets, dev)
    if OPKD:
        op_iris, op_s, op_null, op_groups, op_hold, op_tok = opkd_teacher(rs, buckets, dev)
    enc = None
    if REPA:
        from transformers import AutoImageProcessor, AutoModel
        assert 16 % PATCH == 0, "REPA lays a patch-16 encoder's grid on ours"
        enc = AutoModel.from_pretrained(REPA, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
        enc = enc.to(dev).eval().requires_grad_(False)
        if COMPILE == "blocks":
            enc.compile(dynamic=True)
        pp = AutoImageProcessor.from_pretrained(REPA)
        e_mean, e_std = (torch.tensor(v, device=dev)[:, None, None] for v in (pp.image_mean, pp.image_std))
        skip = 1 + getattr(enc.config, "num_register_tokens", 0)  # v3's registers sit after CLS

    def target(x0):
        """-> the encoder's patch tokens of the clean (flipped) canvas, which is why they are not cached, and its CLS
        at unit RMS (REG's clean token)."""
        u = F.interpolate((x0 + 1) / 2, scale_factor=16 // PATCH, mode="nearest")
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            h = enc(pixel_values=(u - e_mean) / e_std).last_hidden_state
        c = h[:, 0].float()
        return h[:, skip:], c / c.pow(2).mean(-1, keepdim=True).sqrt()

    net = build(enc.config.hidden_size if enc else 0).to(dev)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"{n_par / 1e6:.0f}M params ({sum(p.numel() for n, p in net.named_parameters() if n.startswith(('d', 'cond', 'out'))) / 1e6:.1f}M decoder)", flush=True)
    # COMPILE=1 specialises on shape, and the 16-512 px buckets (x text length x batch) hit dynamo's recompile_limit
    # of 8 in the first 40 s of the corpus run (2026-10-24), so every later bucket ran eager. The whole forward
    # with dynamic shapes dies in Inductor (cannot determine truth value of Relational), so blocks: each block and
    # the decoder's elementwise half compile alone with symbolic sizes; the glue between them stays eager
    fwd = net if COMPILE == "0" else torch.compile(net) if COMPILE == "1" else net
    if COMPILE == "blocks":
        # Inductor 2.14's mix-order reduction raised CantSplit on a symbolic (s16 + s84) range at the first new
        # bucket of a resumed run (2026-10-25, the WSD-S cycle 2 trunk), which bucket comes first is the draw
        import torch._inductor.config as ic
        ic.triton.mix_order_reduction = False
        for b in net.blocks:
            b.compile(dynamic=True)
        for b in net.dec:
            b.mix = torch.compile(b.mix, dynamic=True)
    opts = optimizer(net)
    params = list(net.parameters())
    if ADV:
        assert enc is not None and TEXT == "tokens", "ADV's critic is REPA's encoder, its path the tokens text"
        d = enc.config.hidden_size
        # LayerNorm in and spectral norm on each Linear, as Projected GAN / StyleGAN-T's heads have. Bare heads on raw
        # hidden states separated every fake within 100 steps and handed G a gradient ~960x the flow loss's (adv1,
        # adv2): intermediate ViT layers carry a few huge channels, and the heads read those instead of the picture
        sn = torch.nn.utils.parametrizations.spectral_norm
        heads = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.LayerNorm(d, elementwise_affine=False),
                                                        sn(torch.nn.Linear(d, 256)), torch.nn.LeakyReLU(0.2),
                                                        sn(torch.nn.Linear(256, 1))) for _ in ADV_LAYERS).to(dev)
        d_opt = torch.optim.AdamW(heads.parameters(), lr=1e-4, betas=(0.0, 0.99), weight_decay=0)

    def critic(x, m):
        """-> one logit per picture: each head's mean over the patch tokens inside it, summed. In at an integer
        NEAREST factor to >= 256 px (a 16 px sprite would be one token), padded to the encoder's patch 16, and
        rolled by a random whole-pixel shift and mirrored - the augmentations that keep pixel art pixel art."""
        k = max(1, 256 // max(x.shape[-2:]))
        u = F.interpolate(torch.cat([x * m, m], 1), scale_factor=k, mode="nearest")
        u = F.pad(u, (0, -u.shape[-1] % 16, 0, -u.shape[-2] % 16))
        sh = [int(v) for v in torch.randint(-(u.shape[-1] // 8), u.shape[-1] // 8 + 1, (2,))]
        u = u.roll(sh, (-2, -1))
        if torch.rand(()) < 0.5:
            u = u.flip(-1)
        u, um = u[:, :3], u[:, 3:]
        keep = (F.avg_pool2d(um, 16).flatten(1) > 0.5).float()
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            hs = enc(pixel_values=((u + 1) / 2 - e_mean) / e_std, output_hidden_states=True).hidden_states
            out = sum(((h(hs[li][:, skip:]).squeeze(-1).float() * keep).sum(1) / keep.sum(1).clamp(min=1))
                      for h, li in zip(heads, ADV_LAYERS))
        return out

    def adv_fake(x0, m, y, ym, step):
        """The sub-batch's samples along the deploy path from a start drawn uniformly on it (ADT's image-to-image)."""
        rng = np.random.default_rng(2 * 10 ** 7 + step)
        s = int(rng.integers(0, ADV_STEPS))
        ts = schedule(ADV_STEPS, x0.shape[-2], x0.shape[-1], dev)
        z = (1 - ts[s]) * x0 + ts[s] * torch.randn_like(x0)
        m2, y2, ym2 = torch.cat([m, m]), torch.cat([y, y]), torch.cat([ym, torch.zeros_like(ym)])

        def f(z, t):
            xc, xu = predict(torch.cat([z, z]), m2, t.expand(len(m2)), y2, ym2).chunk(2)
            return xu + ADV_CFG * (xc - xu)
        return unroll(f, z, ts[s:], int(rng.integers(0, ADV_STEPS - s))) * m

    if DUO:  # iris_caption's DUO critics and controller, its W_MAT, W_TXT and W_NEAR terms left out
        assert not ADV and dev == "cuda", "DUO is its own critic, on the card"
        os.environ.setdefault("PRESET", "deploy")
        # each adversarial term backs through the shared graph with retain_graph so its own norm can be weighed,
        # and a compiled backward that donates its buffers refuses that outright
        torch._functorch.config.donated_buffer = False
        from probes import iris_palsample as ps  # deploy's colour budget and finish, as Iris's rollout ends
        from probes.iris_caption import (D_LR, DUO_ACC, DUO_B, DUO_CROP, DUO_DSTEPS, DUO_REPLAY, NCOL_CAP, PIX_CHUNK,
                                         PIX_LR, R1_PIX, SIG_LAYERS, Up4)
        from probes.pix_adv import Sig
        sn = torch.nn.utils.parametrizations.spectral_norm
        sig = Sig(dev)
        disc = torch.nn.ModuleDict({"sig": torch.nn.ModuleList(torch.nn.Sequential(
            sn(torch.nn.Conv1d(1152, 128, 1)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 128, 9, padding=4)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 1, 1))) for _ in SIG_LAYERS), "pix": Up4("resnet18.tv_in1k")}).to(dev)
        # one group per critic so DUO_SCHED can set each one's LR; the same parameter order as the two-group layout
        # older checkpoints carry (sig heads, pix head, pix backbone), which d_load splits on resume
        d_opt = torch.optim.Adam([{"params": list(disc["sig"].parameters())},
                                  {"params": [p for k, p in disc["pix"].named_parameters() if not k.startswith("m.")]},
                                  {"params": [p for k, p in disc["pix"].named_parameters() if k.startswith("m.")],
                                   "lr": PIX_LR}], lr=D_LR, betas=(0.5, 0.999))
        d_base, d_crit = [D_LR, D_LR, PIX_LR], ["sig", "pix", "pix"]

        def d_load(sd):
            if len(sd["param_groups"]) == 2:
                g0, g1 = sd["param_groups"]
                n_s = len(d_opt.param_groups[0]["params"])
                sd = {**sd, "param_groups": [{**g0, "params": g0["params"][:n_s]}, {**g0, "params": g0["params"][n_s:]}, g1]}
            d_opt.load_state_dict(sd)
        mat = m_opt = None
        if DUO_MAT:  # iris_caption's head shapes; its text side reads the student's caption tokens, masked-mean
            mat = torch.nn.ModuleDict({k: torch.nn.Sequential(
                torch.nn.LayerNorm(d), torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, 256))
                for k, d in (("img", 1152), ("txt", TXT_DIM))}).to(dev)
            mat.scale = torch.nn.Parameter(torch.tensor(10.0, device=dev))
            m_opt = torch.optim.Adam(mat.parameters(), lr=D_LR, betas=(0.5, 0.999))

            def mat_logit(pooled, t, tw):
                """(b, 1152) pooled image, (b, TXT_DIM) own and wrong caption vectors -> (b,) logits, positive = real."""
                i = F.normalize(mat["img"](pooled), dim=-1)
                return mat.scale * ((i * F.normalize(mat["txt"](t), dim=-1)).sum(-1)
                                    - (i * F.normalize(mat["txt"](tw), dim=-1)).sum(-1))

        def cap_vec(y, ym):
            return ((y.float() * ym[..., None]).sum(1) / ym.sum(1, keepdim=True).clamp(min=1)).detach()
        # fp16 on the host: 512 fakes and 512 reals of up to 512^2 are 1.6 GB so; the critic draws from both
        replay, rreplay, finq = [], [], ThreadPoolExecutor(8)  # deploy's finish is 0.03-0.6 s of CPU an image
        replay_t, rreplay_t = [], []  # DUO_MAT: each replayed picture's caption vector, index for index
        if DUO_START:  # grouped by a 32 px canvas so a sub-batch shares one; the mask covers the rest
            zs = np.load(DUO_START, allow_pickle=True)
            k_of = {int(r[0]): k for k, r in enumerate(rs)}
            starts, sgroups = {}, {}
            for i, a in zip(zs["ids"], zs["ims"]):
                k = k_of.get(int(i))
                if k is not None and a.shape[:2] == rs[k][1].shape[:2]:
                    starts[k] = a
                    sgroups.setdefault((side(a.shape[0], 32), side(a.shape[1], 32)), []).append(k)
            skeys = list(sgroups)
            spr = np.array([len(sgroups[q]) for q in skeys], float) / len(starts)
            print(f"DUO_START: {len(starts)} of {len(zs['ids'])} layouts matched rows, {len(skeys)} canvases", flush=True)
        if DUO_TXT:  # the text tower on the CPU, as iris_caption keeps it: one title is ~0.1 s there
            from functools import lru_cache

            from transformers import AutoModel, AutoTokenizer

            from probes.pix_adv import REPO
            txt_m = AutoModel.from_pretrained(REPO).text_model.eval().requires_grad_(False)
            txt_tok = AutoTokenizer.from_pretrained(REPO)

            @lru_cache(4096)
            def title_vec(title):  # no_grad, not inference_mode: the hinge's backward saves this vector
                with torch.no_grad():
                    t = txt_tok([title], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                    return F.normalize(txt_m(**t).pooler_output.float(), dim=-1)[0].to(dev)

            def sig_emb(nats, grad):  # SigLIP2's pooled embedding, as emb_image stores it
                px = torch.cat([sig.prep(q.permute(1, 2, 0)) for q in nats])
                with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
                    return F.normalize(sig.m(pixel_values=px).pooler_output.float(), dim=-1)

    def sig_logit(nats, grad, pooled=False):
        """[(3, h, w)] -> (b,) logits, positive = real; grad=False keeps SigLIP out of the graph, the heads train.
        pooled=True also returns the same forward's (b, 1152) pooled vector, which DUO_MAT reads."""
        px = torch.cat([sig.prep(q.permute(1, 2, 0)) for q in nats])
        with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
            o = sig.m(pixel_values=px, output_hidden_states=True)
        with torch.autocast("cuda", torch.bfloat16):
            ls = sum(h(o.hidden_states[i].transpose(1, 2)).float().mean((1, 2)) for h, i in zip(disc["sig"], SIG_LAYERS))
        return (ls, o.pooler_output.float()) if pooled else ls

    def pix_crops(nats, rng, n):
        """n random DUO_CROP crops per image, each turned and flipped in-medium."""
        out = []
        for q in nats:
            c = min(DUO_CROP, *q.shape[1:])
            for _ in range(n):
                y0, x0_ = rng.integers(q.shape[1] - c + 1), rng.integers(q.shape[2] - c + 1)
                r = torch.rot90(q[:, y0:y0 + c, x0_:x0_ + c], int(rng.integers(4)), (1, 2))
                out.append(r.flip(2) if rng.random() < 0.5 else r)
        return out

    def pix_logit(crops):
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([disc["pix"](q[None]) for q in crops]).float()[:, 0] if len({q.shape for q in crops}) > 1 \
                else disc["pix"](torch.stack(crops)).float()[:, 0]

    def duo_n(k):
        a = state["duo_acc"][k]
        if DUO_SCHED:
            return round(DUO_SCHED[0] + duo_effort(a) * (DUO_SCHED[1] - DUO_SCHED[0]))
        return DUO_FLOOR if a > DUO_ACC[1] else 2 * DUO_DSTEPS if a < DUO_ACC[0] else DUO_DSTEPS

    def duo_lr(k):  # a multiple of the critic's own LR
        return DUO_SCHED[2] * (DUO_SCHED[3] / DUO_SCHED[2]) ** duo_effort(state["duo_acc"][k]) if DUO_SCHED else 1.0

    def duo_gate(k):
        return min(max((state["duo_acc"][k] - 0.5) / (DUO_ACC[0] - 0.5), 0.0), 1.0)

    def pictures(x, m):
        return [v[:, :int(mm[0, :, 0].sum()), :int(mm[0, 0].sum())] for v, mm in zip(x, m)]

    def duo_fake(x0, m, y, ym, idx, step):
        """The sub-batch's captions drawn from pure noise (or DUO_START's layouts at DUO_T_START) in DUO_STEPS guided
        Euler steps, one kept with grad -> [(3, h, w)] each snapped to its caption's colour budget and finished as
        deploy finishes, straight-through."""
        g = torch.Generator(device=dev).manual_seed(3 * 10 ** 7 + step)
        ts = schedule(DUO_STEPS, x0.shape[-2], x0.shape[-1], dev)
        z = torch.randn(x0.shape, generator=g, device=dev)
        if DUO_START:
            ts = torch.cat([ts.new_tensor([DUO_T_START]), ts[ts < DUO_T_START]])
            for j, k in enumerate(idx):
                a = torch.from_numpy(starts[int(k)]).to(dev).permute(2, 0, 1).float() / 127.5 - 1
                h, w = a.shape[1:]
                z[j, :, :h, :w] = (1 - DUO_T_START) * a + DUO_T_START * z[j, :, :h, :w]
        m2, y2, ym2 = torch.cat([m, m]), torch.cat([y, y]), torch.cat([ym, torch.zeros_like(ym)])

        def f(z, t):
            xc, xu = predict(torch.cat([z, z]), m2, t.expand(len(m2)), y2, ym2).chunk(2)
            return xu + ADV_CFG * (xc - xu)
        nats = pictures(unroll(f, z, ts, int(torch.randint(len(ts) - 1, (1,), generator=g, device=dev))).clamp(-1, 1), m)
        caps = [rs[int(k)][2] for k in idx]
        u8 = [((snap(q, ps.budget(c)) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy() for q, c in zip(nats, caps)]
        hold = [ps.DITHER_HOLD == "all" or ps.DITHER_HOLD == "1" and "dither" in c.lower() for c in caps]
        fins = [torch.from_numpy(a).to(dev).permute(2, 0, 1).float() / 127.5 - 1 for a in finq.map(ps.finish, u8, hold)]
        soft = [soft_snap(q, a) if DUO_SOFT else q for q, a in zip(nats, fins)]
        return [s + (a - s).detach() for s, a in zip(soft, fins)]

    def soft_snap(q, a):
        """(3, h, w) rollout Q -> its softmax mix of A's colours, so a pull moves a pixel's weight between colours."""
        P = torch.unique(a.flatten(1), dim=1).T                                        # (k, 3)
        d = torch.cdist(q.float().flatten(1).T, P) ** 2                               # (hw, k)
        tau = DUO_SOFT * (d.topk(2, largest=False).values[:, 1].median().clamp(min=1e-6) if len(P) > 1 else 1.0)
        return (torch.softmax(-d / tau, -1) @ P).T.reshape(q.shape).to(q.dtype)

    def duo_d(fakes, rng, tv=None):
        """iris_caption.duo_d: each critic's duo_n steps on the newest fakes plus replay against replayed reals, R1 on
        the pixel reals; the controller reads the first pass on the newest fakes only. tv: the fakes' caption vectors
        (DUO_MAT), kept beside them in the replay."""
        acc, nf = state["duo_acc"], len(fakes)
        replay.extend(f.detach().half().cpu() for f in fakes)
        del replay[:-DUO_REPLAY]
        if DUO_MAT:
            replay_t.extend(tv)
            del replay_t[:-DUO_REPLAY]
        n = {k: duo_n(k) for k in acc}
        out = {f"n_{k}": v for k, v in n.items()}
        for g, b_, c in zip(d_opt.param_groups, d_base, d_crit):
            g["lr"] = b_ * duo_lr(c)
        if DUO_MAT:
            m_opt.param_groups[0]["lr"] = D_LR * duo_lr("mat")
        if DUO_SCHED:
            out.update({f"lr_{k}": round(duo_lr(k), 3) for k in acc})
        for j in range(max(1, *n.values())):
            old = rng.choice(len(replay) - nf, min(len(replay) - nf, max(0, DUO_B - nf)), replace=False)
            fs = [f.detach() for f in fakes] + [replay[i].to(dev).float() for i in old]
            ri = rng.choice(len(rreplay), len(fs), replace=len(rreplay) < len(fs))
            rr = [rreplay[i].to(dev).float() for i in ri]
            d_opt.zero_grad(set_to_none=True)
            if j < n["pix"] or j == 0:
                cf, cr = pix_crops(fs, rng, 4), pix_crops(rr, rng, 4)  # the newest fakes' crops come first
                lf, lr_ = [], []
                for s in range(0, len(cf), PIX_CHUNK):
                    qf, qr = cf[s:s + PIX_CHUNK], [q.detach().requires_grad_(j < n["pix"]) for q in cr[s:s + PIX_CHUNK]]
                    a_f, a_r = pix_logit(qf), pix_logit(qr)
                    lf.append(a_f.detach())
                    lr_.append(a_r.detach())
                    if j < n["pix"]:
                        r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)
                        (len(qf) / len(cf) * (F.softplus(-a_r).mean() + F.softplus(a_f).mean()
                                              + R1_PIX / 2 * sum(q.pow(2).sum() for q in r1) / len(qr))).backward()
                if j == 0:
                    lp_f, lp_r = torch.cat(lf), torch.cat(lr_)
                    acc["pix"] = 0.95 * acc["pix"] + 0.05 * float(((lp_r > 0).float().mean() + (lp_f[:4 * nf] < 0).float().mean()) / 2)
            if j < n["sig"] or j == 0 or DUO_MAT and j < n["mat"]:
                (ls_f, p_f), (ls_r, p_r) = sig_logit(fs, False, True), sig_logit(rr, False, True)
                if j == 0:
                    acc["sig"] = 0.95 * acc["sig"] + 0.05 * float(((ls_r > 0).float().mean() + (ls_f[:nf] < 0).float().mean()) / 2)
                if j < n["sig"]:
                    (F.softplus(-ls_r).mean() + F.softplus(ls_f).mean()).backward()
                if DUO_MAT:  # wrong captions from the reals' pool; a draw from 512 rows is its own ~0.2% of the time
                    tf = torch.stack(list(tv) + [replay_t[i] for i in old])
                    wrong = lambda: torch.stack([rreplay_t[i] for i in rng.integers(len(rreplay_t), size=len(fs))])
                    lm_f = mat_logit(p_f, tf, wrong())
                    lm_r = mat_logit(p_r, torch.stack([rreplay_t[i] for i in ri]), wrong())
                    if j == 0:
                        acc["mat"] = 0.95 * acc["mat"] + 0.05 * float(((lm_r > 0).float().mean() + (lm_f[:nf] < 0).float().mean()) / 2)
                        out["mat_r"] = round(float((lm_r > 0).float().mean()), 3)  # reals beating a wrong caption
                    if j < n["mat"]:
                        m_opt.zero_grad(set_to_none=True)
                        (F.softplus(-lm_r).mean() + F.softplus(lm_f).mean()).backward()
                        m_opt.step()
            if j < n["sig"] or j < n["pix"]:
                d_opt.step()
        out.update({f"acc_{k}": v for k, v in acc.items()})
        return out
    # DMD's averages live on the CPU: beside Iris (6.2 GB) and the fake score's net and moments, their 0.78 GB is
    # what OOMed the first flow step (2026-10-26)
    ema_dev = "cpu" if DMD or OPKD else dev
    emas = [[p.detach().to(ema_dev, copy=True) for p in params] for _ in EMA_GAMMA]
    state = {"step": 0, "train_s": 0.0, "best": float("inf"), "evals": [], "smi": []}
    if os.path.exists(f"{OUT}/last.pt"):
        # onto the CPU: on the card it stayed referenced for the whole run, net + moments + averages (~2 GB) idle
        ck = torch.load(f"{OUT}/last.pt", map_location="cpu")
        missing, _ = net.load_state_dict(ck["net"], strict=not REG)
        assert all(k.startswith("reg_") for k in missing), missing
        for o, s in zip(opts, ck["opt"]):
            o.load_state_dict(s)
        for o in opts:  # load_state_dict restores the saved groups' hyperparameters, and the pre-review run had wd 0
            for gr in o.param_groups:
                gr["weight_decay"] = WD if isinstance(o, torch.optim.Muon) else 0
        state = ck["state"]
        if ADV and "heads" in ck:  # a run's first resume is off a release, which has no critic yet
            heads.load_state_dict(ck["heads"])
            d_opt.load_state_dict(ck["d_opt"])
        if DUO and "disc" in ck:
            disc.load_state_dict(ck["disc"])
            d_load(ck["d_opt"])
        if DUO_MAT and "mat" in ck:  # absent on the first resume: the critic starts fresh at chance, its gate shut
            mat.load_state_dict(ck["mat"])
            m_opt.load_state_dict(ck["m_opt"])
        if REPA_RHO == float("-inf"):
            state.pop("repa_off", None)
        if "ema" in ck:  # a checkpoint from before the averages starts them at its weights (below)
            emas = [[e.to(ema_dev) for e in es] + [p.detach().to(ema_dev, copy=True) for p in params[len(es):]]
                    for es in ck["ema"]]
        else:  # the averages above were cloned before the load, i.e. from the random init (eval loss 8.9 at the
            # first resume, 2026-10-24); its best was raw weights on sprite loss, which no L_S of them compares to
            emas = [[p.detach().to(ema_dev, copy=True) for p in params] for _ in EMA_GAMMA]
            state["best"] = float("inf")
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)
    if TXT_RESET and not state.get("txt_reset"):  # once: the flag rides in the checkpoint, so a resume keeps it
        with torch.no_grad():
            for mod in net.txt.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.reset_parameters()
            tp = {id(p) for p in net.txt.parameters()}
            for o in opts:
                for p in net.txt.parameters():
                    o.state.pop(p, None)
            for es in emas:
                for e, p in zip(es, params):
                    if id(p) in tp:
                        e.copy_(p.detach())
        state["txt_reset"] = True
        print("TXT_RESET: text input layer re-initialised", flush=True)
    rewarm0 = state["train_s"]
    if DUO:  # in state, so a resume keeps the controller's reading instead of reopening at chance
        state.setdefault("duo_acc", {"sig": 0.5, "pix": 0.5})
        if DUO_MAT:
            state["duo_acc"].setdefault("mat", 0.5)
        state.setdefault("duo_d", 0)
    if DMD:
        from probes import iris_teacher
        fnet = build(enc.config.hidden_size if enc else 0).to(dev)
        fck = ck if os.path.exists(f"{OUT}/last.pt") else {}
        fnet.load_state_dict(fck["fake"] if "fake" in fck else net.state_dict())
        if COMPILE == "blocks":
            for b in fnet.blocks:
                b.compile(dynamic=True)
            for b in fnet.dec:
                b.mix = torch.compile(b.mix, dynamic=True)
        f_opts = optimizer(fnet)
        for o in f_opts:
            if "f_opt" in fck:
                o.load_state_dict(fck["f_opt"][f_opts.index(o)])
            for gr in o.param_groups:
                gr["lr"] = DMD_FAKE_LR
        state.setdefault("dmd", 0)
        del fck
        last_hw = [None]

        def dmd_step(step):
            """-> (the generator's DMD loss, its sample detached, mask, text, text mask) for one pool picture."""
            rng = np.random.default_rng(3 * 10 ** 7 + step)
            k = dmd_rows[int(rng.integers(len(dmd_rows)))]
            h, w = rs[k][1].shape[:2]
            xr, md, yd, ymd = gpu(make([k], (side(h), side(w))))
            ts = schedule(ADV_STEPS, h, w, dev)
            m2, y2, ym2 = torch.cat([md, md]), torch.cat([yd, yd]), torch.cat([ymd, torch.zeros_like(ymd)])

            def f(z, t):
                xc, xu = predict(torch.cat([z, z]), m2, t.expand(2), y2, ym2).chunk(2)
                return xu + ADV_CFG * (xc - xu)
            xg = unroll(f, torch.randn_like(xr), ts, int(rng.integers(0, ADV_STEPS))) * md
            h, w = h // 8 * 8, w // 8 * 8  # Iris patches its 2x display by 16; the DMD push skips the last < 8 px
            t = float(rng.uniform(0.02, 0.98))
            td, K = iris_teacher.t_display(t, TEACHER_K), TEACHER_K
            ed = torch.randn((1, 3, K * h, K * w), device=dev)
            if (h, w) != last_hw[0]:  # one position table per size, as iris_kd_cache
                last_hw[0] = (h, w)
                for c in iris_pos:
                    c.clear()
            with torch.no_grad():
                xp = xg.detach()[:, :, :h, :w]
                zd = (1 - td) * xp.repeat_interleave(K, 2).repeat_interleave(K, 3) + td * ed
                with torch.autocast(dev, torch.bfloat16):
                    vc, vu = (iris(zd, torch.full((1,), td * 1000, device=dev), e[None].to(dev),
                                   y_mask=torch.ones(1, len(e), dtype=torch.long, device=dev)).x.float()
                              for e in (iris_y[k], iris_null))
                real = F.avg_pool2d(zd - td * (vu + DMD_CFG * (vc - vu)), K)
                e = F.pad(F.avg_pool2d(ed, K) * K, (0, xg.shape[-1] - w, 0, xg.shape[-2] - h))
                xf = predict((1 - t) * xg.detach() + t * e, md, torch.full((1,), t, device=dev), yd, ymd, fn=fnet)
                g = (xf[:, :, :h, :w] - real) / (xp - real).abs().mean().clamp(min=1e-3)  # DMD's per-sample norm
                g = F.pad(g, (0, xg.shape[-1] - w, 0, xg.shape[-2] - h))
            if DMD_DUMP:  # the sample, Iris's x0 and the fake's x0 side by side, to see what the push points at
                from PIL import Image
                os.makedirs(f"{OUT}/dump", exist_ok=True)
                row = torch.cat([xp, real, xf[:, :, :h, :w], (zd[:, :, ::K, ::K])], -1)[0].float()
                Image.fromarray(((row.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()).save(
                    f"{OUT}/dump/{step}_t{t:.2f}.png")
                if len(os.listdir(f"{OUT}/dump")) >= DMD_DUMP:
                    raise SystemExit
            lg = 0.5 * (((xg - (xg - g).detach()) ** 2) * md).sum() / (3 * md.sum())
            return lg, xg.detach(), md, yd, ymd
    if OPKD:
        assert not REG, "op_guided draws without REG's token"
        from pad import util
        from pad.gen.iris import forward as iris_fwd
        from probes import iris_teacher
        from pad.gen.solver import guide as iris_guide
        op_keys = list(op_groups)
        op_pr = np.array([len(op_groups[q]) for q in op_keys], float) / sum(map(len, op_groups.values()))
        op_items = []  # DAgger's aggregate, newest last: (canvas, row, t, native state, Iris's native x0), fp16 CPU

        def op_guided(z, m, t, y, ym):
            """The student's deploy prediction, CFG ADV_CFG on x off one doubled forward; with grad when enabled."""
            xc, xu = predict(torch.cat([z, z]), torch.cat([m, m]), torch.cat([t, t]), torch.cat([y, y]),
                             torch.cat([ym, torch.zeros_like(ym)])).chunk(2)
            return xu + ADV_CFG * (xc - xu)

        def op_mask(ks, q):
            """The picture cropped to whole display patches: Iris patches its K x display by 16."""
            mk = torch.zeros((len(ks), 1, *q), device=dev)
            for j, k in enumerate(ks):
                mk[j, :, :rs[k][1].shape[0] // 8 * 8, :rs[k][1].shape[1] // 8 * 8] = 1
            return mk

        def op_states(ks, q, t, g, real=False):
            """-> (native states at t (n,), Iris's deploy-guided native x0 for each, mask, text, text mask). The
            states are the student's own path from noise (stops), or with real the rows' reals noised to t, the
            off-policy states the gate compares them to."""
            x0, m, y, ym = gpu(make(ks, q))
            e = torch.randn(x0.shape, generator=g, device=dev)
            if real:
                z = (1 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * e
            else:
                ts = torch.stack([schedule(OPKD_STEPS, *rs[k][1].shape[:2], dev) for k in ks])  # generate's path
                z = stops(lambda z_, t0: op_guided(z_, m, t0, y, ym), e, ts, t)
            return z, op_target(z, ks, t, g), op_mask(ks, q), m, y, ym

        def op_target(z, ks, t, g):
            """Iris's deploy-guided native x0 for each state; g draws the bridge's within-block noise."""
            tgt, K = torch.zeros_like(z), TEACHER_K
            with torch.no_grad():
                for j, k in enumerate(ks):
                    h, w = rs[k][1].shape[0] // 8 * 8, rs[k][1].shape[1] // 8 * 8
                    tj = float(t[j])
                    td = iris_teacher.t_display(tj, K)
                    zd = bridge(z[j:j + 1, :, :h, :w], tj, K, torch.randn((1, 3, K * h, K * w), generator=g, device=dev))
                    tok, tt = op_tok(k), torch.full((1,), td, device=dev)
                    vc = iris_fwd(op_iris, zd, tt, tok["c"]).float()
                    if op_s.cfg_t[0] < td < op_s.cfg_t[1]:  # the solver's interval, strict at both ends
                        vc = iris_guide(iris_fwd(op_iris, zd, tt, op_null).float(), vc,
                                        iris_fwd(op_iris, zd, tt, tok["n"]).float(), op_s)
                    tgt[j, :, :h, :w] = F.avg_pool2d(zd - td * vc, K)[0]
            return tgt

        def op_fresh(step):
            """OPKD_NEW new states and Iris's answers into the buffer, one canvas's rows (repeated, on fresh noise,
            when it has fewer)."""
            rng = np.random.default_rng(5 * 10 ** 7 + step)
            q = op_keys[rng.choice(len(op_keys), p=op_pr)]
            ks = rng.choice(op_groups[q], OPKD_NEW).tolist()
            t = torch.from_numpy(rng.uniform(*OPKD_T, OPKD_NEW)).float().to(dev)
            g = torch.Generator(device=dev).manual_seed(5 * 10 ** 7 + step)
            z, tgt = op_states(ks, q, t, g)[:2]
            op_items.extend((q, k, float(t[j]), z[j].half().cpu(), tgt[j].half().cpu()) for j, k in enumerate(ks))
            del op_items[:-OPKD_BUF]

        def op_loss(step):
            """The KD v-loss on up to OPKD_B buffered states of one canvas, the student's guided x0 with grad."""
            rng = np.random.default_rng(6 * 10 ** 7 + step)
            q = op_items[int(rng.integers(len(op_items)))][0]
            same = [j for j, it in enumerate(op_items) if it[0] == q]
            got = [op_items[j] for j in rng.choice(same, min(OPKD_B, len(same)), replace=False)]
            ks = [it[1] for it in got]
            t = torch.tensor([it[2] for it in got], device=dev)
            z, tgt = (torch.stack([it[i] for it in got]).to(dev).float() for i in (3, 4))
            _, m, y, ym = gpu(make(ks, q))
            mk = op_mask(ks, q)
            err = (op_guided(z, m, t, y, ym) - tgt) / t.view(-1, 1, 1, 1)
            return (err ** 2 * mk).sum() / (3 * mk.sum())

        def op_eval():
            """The held-out rows' on-policy gap: the same noise and t each eval, the student's state its own."""
            out = []
            with torch.no_grad():
                for j, k in enumerate(op_hold):
                    h, w = rs[k][1].shape[:2]
                    t = torch.full((1,), OPKD_T[0] + (OPKD_T[1] - OPKD_T[0]) * j / (len(op_hold) - 1), device=dev)
                    z, tgt, mk, m, y, ym = op_states([k], (side(h, TRAIN_BUCKET), side(w, TRAIN_BUCKET)), t,
                                                     torch.Generator(device=dev).manual_seed(7 * 10 ** 7 + j))
                    out.append(float(((((op_guided(z, m, t, y, ym) - tgt) / t) ** 2 * mk).sum() / (3 * mk.sum()))))
            return round(float(np.mean(out)), 5)

        def op_floor(n):
            """How much of the KD loss is learnable. The target is one draw of Iris's answer (the bridge's
            within-block noise is fresh), so a perfect student still pays its variance: two draws a and b on the
            same state give var = |a - b|^2 / 2 and the learnable part, the distance to their mean, d2 =
            |x - (a + b) / 2|^2 - var / 2. Both weighted as the loss (/ t^2), on the held-out rows (op_eval's
            states) and on n pool states, on-policy and noised reals: the gate's on-off gap is only the student's if
            var does not differ between the two."""
            rows = {"on": [], "off": []}
            rng = np.random.default_rng(8 * 10 ** 7)
            with torch.no_grad():
                for i in range(n):
                    q = op_keys[rng.choice(len(op_keys), p=op_pr)]
                    k = int(rng.choice(op_groups[q]))
                    t = torch.full((1,), float(rng.uniform(*OPKD_T)), device=dev)
                    for real in (False, True):
                        z, a, mk, m, y, ym = op_states([k], q, t, torch.Generator(device=dev).manual_seed(i), real)
                        b = op_target(z, [k], t, torch.Generator(device=dev).manual_seed(9 * 10 ** 7 + i))
                        xs = op_guided(z, m, t, y, ym)
                        sq = lambda u: float((((u / t) ** 2) * mk).sum() / (3 * mk.sum()))
                        var = sq(a - b) / 2
                        rows["off" if real else "on"].append((float(t), sq(xs - a), var, sq(xs - (a + b) / 2) - var / 2))
                    if (i + 1) % 8 == 0:
                        print(f"OPKD floor: {i + 1}/{n}", flush=True)
            out = {}
            for kind, r in rows.items():
                r = np.array(r)
                out[kind] = {"kd": r[:, 1].mean(), "var": r[:, 2].mean(), "d2": [r[:, 3].mean(), *util.boot(np.mean, r[:, 3])],
                             "var_share": r[:, 2].mean() / r[:, 1].mean(),
                             **{f"d2_t{a}": r[sel, 3].mean() for a, sel in (("<0.8", r[:, 0] < 0.8), (">=0.8", r[:, 0] >= 0.8))}}
            dv = np.array(rows["on"])[:, 2] - np.array(rows["off"])[:, 2]
            dd = np.array(rows["on"])[:, 3] - np.array(rows["off"])[:, 3]
            out["var_on_minus_off"] = [dv.mean(), *util.boot(np.mean, dv)]
            out["d2_on_minus_off"] = [dd.mean(), *util.boot(np.mean, dd)]
            r = lambda v: [round(float(x), 5) for x in v] if isinstance(v, list) else round(float(v), 5)
            print("OPKD FLOOR " + json.dumps({k: ({a: r(b) for a, b in v.items()} if isinstance(v, dict) else r(v))
                                             for k, v in out.items()}), flush=True)

        def op_gate(n):
            """The kill-gate, before any training. hi_kd's lesson (time-budget.md): on noised reals Iris's guided
            target sat mostly a guidance gap from the student, which its own CFG already supplies, so it taught
            nothing. KD here pays only if (a) the guided student is further from guided Iris on its own states than
            on noised reals at the same t, (b) the KD gradient is not noise at the batch it trains on (GNS: per-state
            gradients' tr(Sigma) / |G|^2, the states a step needs) and (c) it is not the flow loss's gradient again
            (their cosine). n states of each kind, one per row, on the same noise seeds."""
            rng = np.random.default_rng(8 * 10 ** 7)
            tp = [p for p in params if p.requires_grad]
            gsum, sq, gap, ts_ = None, [], {"on": [], "off": [], "real_x0": []}, []
            for i in range(n):
                q = op_keys[rng.choice(len(op_keys), p=op_pr)]
                k = int(rng.choice(op_groups[q]))
                t = torch.full((1,), float(rng.uniform(*OPKD_T)), device=dev)
                ts_.append(float(t))
                for real in (False, True):
                    z, tgt, mk, m, y, ym = op_states([k], q, t, torch.Generator(device=dev).manual_seed(i), real)
                    with torch.set_grad_enabled(not real):
                        xs = op_guided(z, m, t, y, ym)
                        lk = (((xs - tgt) / t) ** 2 * mk).sum() / (3 * mk.sum())
                    gap["off" if real else "on"].append(float(((xs.detach() - tgt) ** 2 * mk).sum() / (3 * mk.sum())))
                    if real:  # the flow loss's own target on the same state, for scale
                        x0 = gpu(make([k], q))[0]
                        gap["real_x0"].append(float(((xs - x0) ** 2 * mk).sum() / (3 * mk.sum())))
                    else:
                        for p in tp:
                            p.grad = None
                        lk.backward()
                        gv = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=dev) for p in tp])
                        gsum = gv if gsum is None else gsum + gv
                        sq.append(float(gv.pow(2).sum()))
                if (i + 1) % 8 == 0:
                    print(f"OPKD gate: {i + 1}/{n} on {np.mean(gap['on']):.4f} off {np.mean(gap['off']):.4f}", flush=True)
            g2, tr = noise_scale(sq, float((gsum / n).pow(2).sum()), n)
            gf = None
            for j in range(8):  # the flow loss's gradient, eight training batches
                x0, m, y, ym = gpu(draw(10 ** 6 + j)[0])
                for p in tp:
                    p.grad = None
                loss_of(x0, m, y, ym, sample_t(m), torch.randn_like(x0)).mean().backward()
                gv = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=dev) for p in tp])
                gf = gv if gf is None else gf + gv
            for p in tp:
                p.grad = None
            G, gf = gsum / n, gf / 8
            dif = np.array(gap["on"]) - np.array(gap["off"])
            lo, hi = util.boot(np.mean, dif)
            out = {"n": n, "t": OPKD_T, "gap_on": np.mean(gap["on"]), "gap_off": np.mean(gap["off"]),
                   "gap_on_minus_off": [round(float(v), 5) for v in (dif.mean(), lo, hi)],
                   # where on the path: a layout committed early shows at the low end, a mean at the high end
                   **{f"on_minus_off_t{a}": [round(float(v), 5) for v in (dif[sel].mean(), *util.boot(np.mean, dif[sel]))]
                      for a, sel in (("<0.8", np.array(ts_) < 0.8), (">=0.8", np.array(ts_) >= 0.8)) if sel.sum() > 4},
                   "real_x0_off": np.mean(gap["real_x0"]), "gns_states": tr / max(g2, 1e-30),
                   "cos_kd_flow": float(F.cosine_similarity(G, gf, dim=0)), "kd_over_flow_norm": float(G.norm() / gf.norm())}
            print("OPKD GATE " + json.dumps({k: (round(float(v), 5) if np.isscalar(v) else v) for k, v in out.items()}), flush=True)
    ck = None
    if DDO:
        assert not (KD or DMD or ADV), "DDO's loss replaces the flow loss these add to"
        rnet = build(enc.config.hidden_size if enc else 0).to(dev).requires_grad_(False)
        rnet.load_state_dict(torch.load(DDO_REF, map_location="cpu")["net"])
        if COMPILE == "blocks":
            for b in rnet.blocks:
                b.compile(dynamic=True)
            for b in rnet.dec:
                b.mix = torch.compile(b.mix, dynamic=True)
        os.makedirs(DDO, exist_ok=True)
        at = {rs[k][0]: k for k in range(N_EVAL, len(rs))}
        fpool, f_keys, f_pr = {}, [], []  # mutated in place by ddo_pool, so draw() sees each round's pool

        def ddo_pool(rnd):
            """Draw (or load) round rnd's pool from rnet and make it the one draw() serves."""
            path = f"{DDO}/pool.npz" if rnd == 0 else f"{DDO}/pool_r{rnd}.npz"
            if not os.path.exists(path):
                cand = [k for v in buckets.values() for k in v if max(rs[k][1].shape[:2]) >= DDO_MIN]
                pick = np.random.default_rng(4 + rnd).choice(cand, min(DDO_N, len(cand)), replace=False).tolist()
                pims, t1 = [], time.time()
                for i in range(0, len(pick), 64):
                    jobs = []
                    for k in pick[i:i + 64]:
                        h, w = rs[k][1].shape[:2]
                        jobs.append(((side(h), side(w)), (h, w), *gpu(make([k], (side(h), side(w))))[2:]))
                    pims += generate(rnet, jobs, dev, steps=DDO_STEPS, cfg=DDO_CFG, seed=i + 10 ** 6 * rnd)
                    print(f"DDO pool r{rnd}: {len(pims)}/{len(pick)} samples, {(time.time() - t1) / len(pims):.2f} s each", flush=True)
                np.savez(path, ids=np.array([rs[k][0] for k in pick]), ims=np.array(pims + [None], object)[:-1])
            zp, new = np.load(path, allow_pickle=True), {}
            for rid, a in zip(zp["ids"], zp["ims"]):
                if rid in at:
                    new.setdefault((side(a.shape[0], TRAIN_BUCKET), side(a.shape[1], TRAIN_BUCKET)), []).append((at[rid], a))
            fpool.clear(), fpool.update(new)
            f_keys[:] = list(fpool)
            f_pr[:] = (np.array([len(fpool[k]) for k in f_keys], float) / sum(map(len, fpool.values()))).tolist()

        state.setdefault("ddo_round", 0)
        state.setdefault("ddo_tau", DDO_TAU)
        if state["ddo_round"]:  # a resumed run's reference is the net its round started from
            rnet.load_state_dict(torch.load(f"{DDO}/ref.pt", map_location="cpu"))
        ddo_pool(state["ddo_round"])
        ddo_t0 = state["train_s"]
        print(f"DDO: {sum(map(len, fpool.values()))} pool samples, alpha {DDO_ALPHA}, tau {state['ddo_tau']:.2e}, "
              f"round {state['ddo_round']} every {DDO_ROUND_S:.0f}s, target p {DDO_P}", flush=True)
    if DMD:
        print(f"DMD: {torch.cuda.memory_allocated() / 1e9:.2f} GB resident before the first step", flush=True)

    def ema_update():
        with torch.no_grad():
            ps = [p.detach().to(ema_dev) for p in params]
            for es, g in zip(emas, EMA_GAMMA):  # EDM2 eq. 2: beta = (1 - 1/t)^(gamma + 1)
                torch._foreach_lerp_(es, ps, 1 - (1 - 1 / state["step"]) ** (g + 1))

    @contextlib.contextmanager
    def averaged():
        """The sigma_rel 0.10 average in the net's place, the trained weights back after."""
        with torch.no_grad():
            keep = [p.detach().clone() for p in params]
            for p, e in zip(params, emas[1]):
                p.copy_(e)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, k in zip(params, keep):
                    p.copy_(k)

    def sample_t(m):
        """Logit-normal t around each picture's own mean (T_SIZE), plus T_TERM of t near pure noise."""
        B = len(m)
        mu = T_MU + T_SIZE * 0.5 * torch.log(m.sum((1, 2, 3)) / T_REF ** 2)
        t = torch.sigmoid(torch.randn(B, device=dev) + mu)
        t = torch.where(torch.rand(B, device=dev) < T_TERM, 1 - 0.05 * torch.rand(B, device=dev), t)
        if GNS_T:  # GNS at one t: which band's targets carry the gradient noise
            return torch.full((B,), GNS_T, device=dev)
        return T_FLOOR + (1 - T_FLOOR) * t

    def predict(z, m, t, y, ym, route=0.0, want=False, fn=None, zc=None):
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):  # oneDNN has no bf16 backward on this CPU
            out = (fn or fwd)(z, m, t, y, ym, route, want, zc)
        return (out[0].float(), out[1]) if want else out.float()

    def loss_of(x0, m, y, ym, t, eps, route=0.0, tgt=None, want=False, fn=None, zc=None, cfm=0.0):
        z = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        xh = predict(z, m, t, y, ym, route, want, fn, zc)
        if want:
            xh, feats = xh
        tt = t.clamp(min=T_MIN)[:, None, None, None]
        err = (z - xh) / tt - (eps - x0)  # sprite_gate's v-loss from the x-prediction: (x0 - xh) / t
        if tgt is not None:  # KD: the same loss toward the mixed x0, (tgt - xh) / t
            err = err + (x0 - tgt) / tt
        if cfm and len(x0) > 1:
            v = eps - x0
            mm = m * m.roll(1, 0)
            neg = ((err + v - v.roll(1, 0)) ** 2 * mm).sum((1, 2, 3)) / (3 * mm.sum((1, 2, 3))).clamp(min=1)
        err = err ** 2 * m
        err = err.sum((1, 2, 3)) / (3 * m.sum((1, 2, 3)))
        if cfm and len(x0) > 1:
            err = err - cfm * neg
        return (err, feats) if want else err

    def evaluate():
        """sprite_gate's number on its eval rows, one image per forward (its sizes vary). With the held-out scenes
        and the teacher's bias.json present, also x0 error per teacher t on iris_teacher's draws, and w(t)."""
        out, g = [], torch.Generator(device=dev).manual_seed(0)
        with torch.no_grad():
            for k in range(N_EVAL):
                x0, m, y, ym = gpu(make([k], (side(rs[k][1].shape[0]), side(rs[k][1].shape[1]))))
                for t in EVAL_T:
                    eps = torch.randn(x0.shape, generator=g, device=dev)
                    out.append(loss_of(x0, m, y, ym, torch.full((1,), t, device=dev), eps).item())
        rep = {"loss": float(np.mean(out))}
        if scenes is not None:
            from probes import iris_teacher
            ls = {t: [] for t in iris_teacher.TS}
            with torch.no_grad():
                for j, (a, yj) in enumerate(scenes):
                    x0 = torch.from_numpy(a).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
                    hh, ww = side(a.shape[0]), side(a.shape[1])
                    x0p = F.pad(x0, (0, ww - a.shape[1], 0, hh - a.shape[0]))
                    m = F.pad(torch.ones_like(x0[:, :1]), (0, ww - a.shape[1], 0, hh - a.shape[0]))
                    for i, t in enumerate(iris_teacher.TS):
                        _, en = iris_teacher.noise(j, i, *a.shape[:2], k=TEACHER_K, device=dev)
                        z = (1 - t) * x0p + t * F.pad(en, (0, ww - a.shape[1], 0, hh - a.shape[0]))
                        xh = predict(z, m, torch.full((1,), t, device=dev), *yj)[..., :a.shape[0], :a.shape[1]]
                        ls[t].append(float(F.mse_loss(xh.clamp(-1, 1), x0)))
            rep["L_S"] = {str(t): round(float(np.mean(v)), 5) for t, v in ls.items()}
            if os.path.exists(TEACHER):
                with open(TEACHER) as fh:
                    rep["w"] = iris_teacher.weight(json.load(fh), {t: float(np.mean(v)) for t, v in ls.items()})
        return rep

    scenes = None
    if sr is not None:
        scenes = []
        for j, (_, a, _) in enumerate(sr):
            y = torch.from_numpy(np.array(sv[soff[j]:soff[j + 1]]))[None].to(dev)
            ym = torch.ones(y.shape[:2], dtype=torch.bool, device=dev)
            scenes.append((a, (y.float().mean(1), ym) if TEXT == "pooled" else (y.to(torch.bfloat16 if dev == "cuda" else torch.float), ym)))

    def repa_angle(n=16):
        """HASTE's rho: cos(grad L_diff, grad L_REPA) on the blocks REPA reaches, each summed over n training
        batches that are the same every eval (draw's seeds below 10**7 are never a training step's)."""
        ps = [p for b in net.blocks[:REPA_AT] for p in b.parameters()]
        gd, gr = [torch.zeros_like(p) for p in ps], [torch.zeros_like(p) for p in ps]
        with torch.random.fork_rng():  # a fixed seed here, not a training stream that restarts every eval
            for i in range(n):
                x0, m, y, ym = gpu(draw(-1 - i)[0])
                # one forward per loss: retain_graph across the two grads held a 512 px batch's graph past its
                # backward and OOM'd where a training step fits (2026-10-24); the reseed makes both passes one draw
                for acc, repa in ((gd, False), (gr, True)):
                    torch.manual_seed(i)
                    ld, feats = loss_of(x0, m, y, ym, sample_t(m), torch.randn_like(x0), TREAD, want=True)
                    torch._foreach_add_(acc, torch.autograd.grad(1 - repa_cos(*feats, target(x0)[0], m) if repa else ld.mean(), ps))
                    del ld, feats
        dot = sum((a * b).sum() for a, b in zip(gd, gr))
        return float(dot / (sum(a.square().sum() for a in gd).sqrt() * sum(b.square().sum() for b in gr).sqrt()))

    def save(name):
        torch.save({"net": net.state_dict(), "opt": [o.state_dict() for o in opts], "ema": emas, "state": state}
                   | ({"heads": heads.state_dict(), "d_opt": d_opt.state_dict()} if ADV else {})
                   | ({"disc": disc.state_dict(), "d_opt": d_opt.state_dict()} if DUO else {})
                   | ({"mat": mat.state_dict(), "m_opt": m_opt.state_dict()} if DUO_MAT else {})
                   | ({"fake": fnet.state_dict(), "f_opt": [o.state_dict() for o in f_opts]} if DMD else {}), f"{OUT}/{name}.pt.tmp")
        os.replace(f"{OUT}/{name}.pt.tmp", f"{OUT}/{name}.pt")

    if OPKD_GATE:
        op_gate(OPKD_GATE)
    if OPKD_FLOOR:
        op_floor(OPKD_FLOOR)
        return
    last_eval, last_ck, t_step, n_img, step0 = state["train_s"], state["train_s"], [], [], state["step"]
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(1) as ex:  # the next batch is built on the CPU while this one trains
        nxt = ex.submit(draw, state["step"])
        assert ACCUM == 1 or not (DDO or ADV or DMD or DUO or OPKD), "ACCUM is for the flow loss alone"
        gns_sq, gns_sum, dlog = [], None, {}
        gq, gq_prev, gns_cos, gns_half, gema = {}, {}, [], {}, {}
        t0 = time.time()
        while state["train_s"] < TRAIN_S:
            b, tk = nxt.result()
            if DDO:
                fb, tk = tk, None
            x0, m, y, ym = gpu(b)
            nxt = ex.submit(draw, state["step"] + 1)
            B = len(x0)
            t, eps, tgt = sample_t(m), torch.randn_like(x0), None
            if isinstance(tk, str):  # a SYN batch
                t, tk = SYN_T + (1 - SYN_T) * torch.rand(B, device=dev), None
            if tk is not None:
                t, eps, tgt = kd_batch(x0, tk)
            # the noise and the teacher's target flip with their image; a caption naming a side keeps it
            flip = (torch.rand(B, device=dev) < 0.5) & b[4].to(dev, non_blocking=True)  # blocking would sync
            pw = m[:, 0, 0].sum(-1).long()  # the picture's width: it sits top-left, so its top row is inside it
            x0, m, eps = (mirror(v, pw, flip) for v in (x0, m, eps))
            if tgt is not None:
                tgt = mirror(tgt, pw, flip)
            drop, ymf = torch.rand(B, device=dev) < DROP, ym
            if TEXT == "pooled":
                y = y * ~drop[:, None]
            else:
                ym = ym & ~drop[:, None]  # the null token alone is the unconditional branch
            if DDO:  # iris_caption's step on a batch: the pool's captions undropped, as there
                xf, mf, yf, ymf2 = gpu(fb)
                tf, ef = sample_t(mf), torch.randn_like(xf)
                err, ferr = loss_of(x0, m, y, ym, t, eps), loss_of(xf, mf, yf, ymf2, tf, ef)
                with torch.no_grad():
                    r_err, r_ferr = loss_of(x0, m, y, ym, t, eps, fn=rnet), loss_of(xf, mf, yf, ymf2, tf, ef, fn=rnet)
                tau = state["ddo_tau"]
                d_r, d_f = (r_err - err) / tau, (r_ferr - ferr) / tau
                loss = F.softplus(-d_r).mean() + DDO_ALPHA * F.softplus(d_f).mean()
                if DDO_P:
                    p_f = torch.sigmoid(-d_f.detach()).mean().item()  # one sync a step, 0.3 s steps
                    state["ddo_tau"] = tau * math.exp(DDO_K * (p_f - DDO_P))
            elif enc is not None and "repa_off" not in state:
                h, cls = target(x0)
                ec = torch.randn_like(cls)
                zc = (1 - t[:, None]) * cls + t[:, None] * ec if REG else None
                loss, feats = loss_of(x0, m, y, ym, t, eps, TREAD, tgt, want=True, zc=zc, cfm=CFM_W)
                cos = repa_cos(*feats, h, m)
                loss = loss.mean() + REPA_W * (1 - cos)
                if REG:  # the image's v-loss from the x-prediction, on the token
                    lc = (((zc - net.reg_pred.float()) / t.clamp(min=T_MIN)[:, None] - (ec - cls)) ** 2).mean()
                    loss = loss + REG_W * lc
            else:
                loss = loss_of(x0, m, y, ym, t, eps, TREAD, tgt, cfm=CFM_W).mean()
            for o in opts:
                for gr in o.param_groups:  # 500 steps of linear warmup, from the step count so a resume keeps it
                    gr["lr"] = LR * min(1.0, (state["step"] + 1) / 500,
                                        cool(state["train_s"]), rewarm(state["train_s"], rewarm0))
                if state["step"] % ACCUM == 0:
                    o.zero_grad(set_to_none=True)
            (loss / ACCUM).backward()
            if GNS:
                g = torch.cat([q.grad.flatten().float() for q in params if q.grad is not None])
                gns_sum = g if not gns_sq else gns_sum + g
                gns_sq.append(float(g.pow(2).sum()))
                for q in params:
                    q.grad = None
                state["step"] += 1  # the next batch is drawn from the step's seed
                if len(gns_sq) == GNS:
                    k = GNS
                    g2, tr = noise_scale(gns_sq, float((gns_sum / k).pow(2).sum()), k)
                    print(json.dumps({"gns_batches": tr / g2, "gns_tokens": tr / g2 * TOKENS, "g2": g2, "tr": tr,
                                      "k": k, "loss_last": loss.item()}), flush=True)
                    return
                continue
            if (state["step"] + 1) % ACCUM:  # mid-accumulation: no step, no EMA; the clock still runs
                dt = time.time() - t0
                t0 += dt
                state["step"] += 1
                state["train_s"] += dt
                continue
            if DMD:
                warm = state["dmd"] < DMD_WARM
                with torch.set_grad_enabled(not warm):
                    lg, xgd, md, yd, ymd = dmd_step(state["step"])
                state["dmd"] += 1
            # the adversarial half backwards on its own, after the flow loss's graph is freed: unrolled beside it,
            # the first ADV run OOMed at 10.9 GB in the no-grad sampler (2026-10-26). The grads sum the same
            if ADV:  # the captions undropped: the path is the deploy one, CFG and all
                nb = min(B, max(1, ADV_TOKENS // (x0.shape[-2] * x0.shape[-1] // PATCH ** 2 + y.shape[1])))
                xa, ma = x0[:nb], m[:nb]
                fake = adv_fake(xa, ma, y[:nb], ymf[:nb], state["step"])
                lg = -critic(fake, ma).mean()
            advs = {}
            if DUO:  # the captions undropped, as in ADV
                dlog = {}
                nb = min(B, 4, max(1, DUO_TOKENS // (x0.shape[-2] * x0.shape[-1] // PATCH ** 2 + y.shape[1])))
                drng = np.random.default_rng(4 * 10 ** 7 + state["step"])
                for r in pictures(x0, m):  # the critics' reals, snapped as Iris's are (iris_caption.real_nat)
                    if torch.unique(r.flatten(1), dim=1).shape[1] > NCOL_CAP:
                        r = snap(r, NCOL_CAP)
                    rreplay.append(r.half().cpu())
                del rreplay[:-DUO_REPLAY]
                if DUO_MAT:
                    rreplay_t.extend(cap_vec(y, ymf))
                    del rreplay_t[:-DUO_REPLAY]
                gen = state["duo_d"] >= DUO_DWARM
                xd, md_, yd_, ymd_, kd_ = x0[:nb], m[:nb], y[:nb], ymf[:nb], b[5][:nb]
                if DUO_START:  # its own sub-batch of cached rows; the critics' reals stay the training batch's
                    q = skeys[drng.choice(len(skeys), p=spr)]
                    ks = drng.choice(sgroups[q], min(len(sgroups[q]), max(1, DUO_TOKENS // (q[0] * q[1] // PATCH ** 2 + y.shape[1])), 4),
                                     replace=False).tolist()
                    xd, md_, yd_, ymd_ = gpu(make(ks, q))
                    kd_ = torch.tensor(ks)
                with torch.set_grad_enabled(gen):
                    fakes = duo_fake(xd, md_, yd_, ymd_, kd_, state["step"])
                if DUO_PEEK and state["step"] % DUO_PEEK == 0:
                    from PIL import Image
                    os.makedirs(f"{OUT}/fakes", exist_ok=True)
                    Image.fromarray(((fakes[0].detach().float().clamp(-1, 1) + 1) * 127.5).round().byte()
                                    .permute(1, 2, 0).cpu().numpy()).save(f"{OUT}/fakes/{state['step']}.png")
                if gen:  # each critic's gradient on a detached leaf, so its graph is gone before the unroll's backward
                    leaf = [f.detach().requires_grad_(True) for f in fakes]
                    for k, w in zip(("sig", "pix"), DUO_W):
                        mat_on = k == "sig" and DUO_MAT and duo_gate("mat") > 0
                        if w > 0 and duo_gate(k) > 0 or mat_on:  # non-saturating, so a critic that is sure still ranks
                            # w = 0 skips the forward: v3's DUO_W=0,0.3 OOMed at step 0 on a SigLIP graph weighted 0
                            if k == "sig":  # one SigLIP forward serves both, a backward each
                                lk, pooled = sig_logit(leaf, True, True)
                            else:
                                lk = pix_logit(pix_crops(leaf, drng, 4))
                            ks = [(k, w, lk)] if w > 0 and duo_gate(k) > 0 else []
                            if mat_on:
                                tw = torch.stack([rreplay_t[i] for i in drng.integers(len(rreplay_t), size=len(leaf))])
                                ks.append(("mat", DUO_MAT, mat_logit(pooled, cap_vec(yd_, ymd_), tw)))
                            for i_, (kk, ww, l_) in enumerate(ks):
                                term = F.softplus(-l_).mean()
                                gx = torch.autograd.grad(term, leaf, retain_graph=i_ < len(ks) - 1)
                                advs[kk] = (ww * duo_gate(kk), sum((f * q).sum() for f, q in zip(fakes, gx)))
                                dlog[f"g_{kk}"] = float(term.detach())
                            pooled = ks = None
                    if DUO_TXT:
                        t_vec = torch.stack([title_vec(rs[int(k)][2].split("\n\n")[0]) for k in kd_])
                        with torch.no_grad():
                            c_r = (sig_emb(pictures(xd, md_), False) * t_vec).sum(-1)
                        gap = (c_r - (sig_emb(leaf, True) * t_vec).sum(-1)).relu()  # level with the real costs nothing
                        dlog["txt_gap"] = float(gap.mean())
                        if float(gap.max()) > 0:
                            gx = torch.autograd.grad(gap.mean(), leaf)
                            advs["txt"] = (DUO_TXT, sum((f * q).sum() for f, q in zip(fakes, gx)))
                        t_vec = c_r = gap = None
                    leaf = gx = lk = term = None
            if OPKD:  # the buffer's newest states first, so a step trains on at least its own
                op_fresh(state["step"])
                lg = op_loss(state["step"])
            if ADV or DMD and not warm or OPKD:
                tp = [q for q in params if q.requires_grad]
                gf = [q.grad for q in tp]
                for q in tp:
                    q.grad = None
                lg.backward()
                ga = [q.grad if q.grad is not None else torch.zeros_like(q) for q in tp]
                nf = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gf if g is not None]))
                na = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in ga]))
                adv_r = na / nf.clamp(min=1e-12)  # logged: the raw ratio a plain weight would have faced
                wa = OPKD_W if OPKD else (ADV_W if ADV else DMD_W) / adv_r.clamp(min=1e-12)
                for q, f, a in zip(tp, gf, ga):
                    q.grad = a * wa + (f if f is not None else 0)
            if advs:  # iris_caption's per-term adaptive weight: each term's norm is w x the flow loss's
                tp = [q for q in params if q.requires_grad]
                tot = [q.grad if q.grad is not None else torch.zeros_like(q) for q in tp]
                nf = torch.stack(torch._foreach_norm(tot)).norm()
                if DUO_GNS:  # the flow loss's own noise at its batch, the yardstick for the critics'
                    gq["flow"] = F.normalize(torch.cat([q.flatten().float() for q in tot]), dim=0).cpu()
                for j, (k, (w, term)) in enumerate(advs.items()):
                    for q in tp:
                        q.grad = None
                    term.backward(retain_graph=j < len(advs) - 1)  # the terms share the unroll's graph
                    ga = [q.grad if q.grad is not None else torch.zeros_like(q) for q in tp]
                    if DUO_EMA > 1:
                        un = float(torch.stack(torch._foreach_norm(ga)).norm().clamp(min=1e-12))
                        e = gema.setdefault(k, [torch.zeros_like(q) for q in tp])
                        torch._foreach_mul_(e, 1 - 1 / DUO_EMA)
                        torch._foreach_add_(e, ga, alpha=1 / DUO_EMA / un)
                        ga = e
                    lam = float(w * nf / torch.stack(torch._foreach_norm(ga)).norm().clamp(min=1e-12))
                    torch._foreach_add_(tot, ga, alpha=lam)
                    dlog[f"lam_{k}"] = lam
                    if DUO_GNS:
                        gq[k] = F.normalize(torch.cat([q.flatten().float() for q in ga]), dim=0).cpu()
                for q, t_ in zip(tp, tot):
                    q.grad = t_
                advs = tot = ga = None
            if DUO_GNS:  # frozen: no generator step, no critic step
                if gq_prev:
                    cs = {k: round(float(v @ gq_prev[k]), 4) for k, v in gq.items() if k in gq_prev}
                    gns_cos.append(cs)
                    for k, v in gq.items():  # the step's own unit vector, summed into its half
                        h = gns_half.setdefault(k, [0, 0])
                        h[len(gns_cos) % 2] = h[len(gns_cos) % 2] + v
                    print(json.dumps({"duo_gns_step": len(gns_cos), **cs, **dlog}), flush=True)
                gq_prev, gq = gq, {}
                for q in params:
                    q.grad = None
                fakes = None
                state["step"] += 1
                if len(gns_cos) == DUO_GNS:
                    print(json.dumps({"duo_gns_mean": {k: round(float(np.mean([c[k] for c in gns_cos if k in c])), 4)
                                                       for k in gns_cos[-1]}}), flush=True)
                    print(json.dumps({"duo_gns_half": {k: round(float(F.cosine_similarity(a, b, dim=0)), 4)
                                                       for k, (a, b) in gns_half.items()}}), flush=True)
                    return
                continue
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # logged: a norm always past 1 is a lower LR
            for o in opts:
                o.step()
            if DMD:  # TTUR: the fake score tracks the generator's samples at DMD_FAKE_N updates per generator one
                for _ in range(DMD_FAKE_N):
                    tf = 0.02 + 0.96 * torch.rand(1, device=dev)  # the t the DMD gradient reads it at
                    lf = loss_of(xgd, md, yd, ymd, tf, torch.randn_like(xgd), fn=fnet).mean()
                    for o in f_opts:
                        o.zero_grad(set_to_none=True)
                    lf.backward()
                    torch.nn.utils.clip_grad_norm_(fnet.parameters(), 1.0)
                    for o in f_opts:
                        o.step()
                for o in f_opts:  # its 0.39 GB of grads would otherwise sit through the next flow step
                    o.zero_grad(set_to_none=True)
            if DUO:
                dlog.update(duo_d(fakes, drng, cap_vec(yd_, ymd_) if DUO_MAT else None))
                state["duo_d"] += 1
                fakes = None
            if ADV:  # the generator's backward filled the heads' grads too, so they are cleared first
                dr, df = critic(xa, ma), critic(fake.detach(), ma)
                ld = F.relu(1 - dr).mean() + F.relu(1 + df).mean()
                d_opt.zero_grad(set_to_none=True)
                ld.backward()
                d_opt.step()
            # no synchronize per step: it idled the card while Python built the next one (SYNC=1 is the old clock).
            # A step's time is from the last one's end, which sums to the wall clock between evals
            if dev == "cuda" and SYNC:
                torch.cuda.synchronize()
            dt = time.time() - t0
            t0 += dt
            state["step"] += 1
            state["train_s"] += dt
            ema_update()
            if state["step"] > step0 + 30:  # compile and autotune sit in the first steps, one per new bucket shape
                t_step.append(dt)
                n_img.append(float(b[1].sum()))  # the pictures' own pixels, not the padded canvas
            if state["step"] % (10 if DUO or OPKD else 100) == 0 and t_step:  # a DUO step is seconds, not 0.1s
                state["smi"].append(smi())
                print(f"step {state['step']} {state['train_s']:.0f}s loss {loss.item():.4f} "
                      + (f"repa cos {cos.item():.3f} " if enc is not None and "repa_off" not in state and not DDO else "")
                      + (f"reg {lc.item():.4f} " if REG and enc is not None and "repa_off" not in state else "")
                      + (f"d_real {d_r.mean().item():.2f} d_fake {d_f.mean().item():.2f} tau {state['ddo_tau']:.1e} r{state['ddo_round']} " if DDO else "")
                      + (f"kd {lg.item():.4f} r {adv_r.item():.2f} buf {len(op_items)} " if OPKD else "")
                      + (f"dmd {lg.item():.4f} fake {lf.item():.4f} " + ("warm " if warm else f"r {adv_r.item():.2f} ") if DMD else "")
                      + ("".join(f"{k} {v:.3g} " for k, v in dlog.items()) if DUO else "")
                      + (f"adv g {lg.item():.3f} r {adv_r.item():.1f} d {ld.item():.3f} real>0 {(dr > 0).float().mean().item():.2f} fake<0 {(df < 0).float().mean().item():.2f} " if ADV else "") +
                      f"gn {gn.item():.2f} {np.mean(t_step[-100:]):.3f}s/step {sum(n_img[-100:]) / sum(t_step[-100:]) / 1e6:.2f} real Mpx/s  "
                      f"smi {state['smi'][-1]}", flush=True)
            if BENCH_SIDE or BENCH_N:
                if state["step"] >= step0 + (BENCH_N or 130):
                    break
                continue
            if DDO and DDO_ROUND_S and state["train_s"] - ddo_t0 >= DDO_ROUND_S and state["train_s"] < TRAIN_S:
                b, tk = nxt.result()  # the prefetch reads the pool: let it finish before the swap
                nxt = ex.submit(lambda r=(b, tk): r)
                loss = x0 = m = y = ym = eps = t = xf = mf = yf = ymf2 = None  # not del: an eval may follow
                for p in params:
                    p.grad = None
                state["ddo_round"] += 1
                rnet.load_state_dict(net.state_dict())
                torch.save(net.state_dict(), f"{DDO}/ref.pt")  # one file: a resume needs only the current round's
                t1 = time.time()
                ddo_pool(state["ddo_round"])
                state.setdefault("ddo_pool_s", 0.0)
                state["ddo_pool_s"] += time.time() - t1  # off the train clock like an eval, but logged for the bill
                ddo_t0, t0 = state["train_s"], time.time()
            if state["train_s"] - last_ck >= CKPT_S:  # before the eval: an eval that crashed cost the interval
                last_ck = state["train_s"]
                save("last")
                t0 = time.time()
            if state["train_s"] - last_eval >= EVAL_S or state["train_s"] >= TRAIN_S:
                last_eval = state["train_s"]
                # the step's graph inputs and every .grad (~0.4 GB) outlive it, and repa_angle's backward on a
                # 512 px batch OOM'd on top of them at the first eval (2026-10-24); zero_grad remakes the grads
                del loss, b, x0, m, y, ym, eps, t, tgt
                fake = xa = ma = xgd = md = yd = ymd = lg = fb = xf = mf = yf = ymf2 = d_r = d_f = None
                feats = cos = h = cls = zc = ec = lc = None
                for p in params:
                    p.grad = None
                if dev == "cuda":
                    torch.cuda.empty_cache()
                with averaged():
                    ev = evaluate()
                if enc is not None and "repa_off" not in state:
                    ev["rho"] = round(repa_angle(), 4)
                    if ev["rho"] < REPA_RHO:
                        state["repa_off"] = state["step"]
                        print(f"REPA off at step {state['step']}: rho {ev['rho']}", flush=True)
                if scenes is not None:  # a look at the same 8 held-out prompts and noise every eval, reals below
                    with averaged():
                        gen = look(net, scenes[:LOOK_N], dev, f"{OUT}/evals/{state['train_s']:06.0f}.png")
                    # the loss and L_S say nothing about speckle or palette: w2's raw samples were 95% isolated pixels
                    # against the reals' 3% (critic_why's stats, 2026-10-26) while L_S kept falling
                    from probes import critic_why
                    st = [np.mean([critic_why.stats(a) for a in ims], 0) for ims in (gen, [a for a, _ in scenes[:LOOK_N]])]
                    ev["px"] = {k: [round(float(v[i]), 4) for v in st] for i, k in enumerate(critic_why.STATS)
                                if k in ("isolated", "log_colours", "soft", "dither", "chroma")}  # [generated, real]
                state["evals"].append((state["step"], round(state["train_s"]), ev))
                print(f"eval step {state['step']} {state['train_s']:.0f}s {ev}", flush=True)
                if kd and "w" in ev:
                    kd_w = ev["w"]
                # scenes are the priority (owner, 2026-10-23), so their held-out x0 error picks best.pt when it exists
                if OPKD:  # the objective, on held-out captions; L_S is reals' x0 error, which KD trades against
                    with averaged():
                        ev["kd"] = op_eval()
                    print(f"eval kd {ev['kd']}", flush=True)
                key = ev["kd"] if OPKD else float(np.mean(list(ev["L_S"].values()))) if "L_S" in ev else ev["loss"]
                if key < state["best"]:
                    state["best"] = key
                    save("best")
                t0 = time.time()  # the eval and the saves are not train time
    rep = {"dim": DIM, "depth": DEPTH, "patch": PATCH, "dec": DEC, "text": TEXT, "tread": TREAD, "opt": OPT, "wd": WD, "t_mu": T_MU, "t_size": T_SIZE,
           "ema_gamma": EMA_GAMMA, "repa_off": state.get("repa_off"),
           "data": DATA, "repa": REPA or None, "repa_w": REPA_W if REPA else None, "bench_side": BENCH_SIDE, "params_M": round(n_par / 1e6, 1),
           "s_per_step": round(float(np.median(t_step)), 4) if t_step else None,  # a run under 30 steps times nothing
           "Mpx_per_s": round(sum(n_img) / sum(t_step) / 1e6, 3) if t_step else None,
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == "cuda" else None, "smi": state["smi"][-3:],
           "steps": state["step"], "train_s": round(state["train_s"]), "evals": state["evals"]}
    if BENCH_N:
        print(json.dumps({k: rep[k] for k in ("s_per_step", "Mpx_per_s", "peak_mem_GB", "smi")}), flush=True)
        return
    if not BENCH_SIDE:
        save("last")
    with averaged():
        if not BENCH_SIDE:
            sample(net, rs[:16], gpu, make, dev)
        if scenes is not None:  # the 128 held-out scenes at their own sizes, for BENCH=scratchpad/scene128 probes/bench.py OUT
            ims = generate(net, [((side(a.shape[0]), side(a.shape[1])), a.shape[:2], *yj) for a, yj in scenes], dev,
                           steps=ADV_STEPS if ADV or DMD else 50, cfg=ADV_CFG if ADV or DMD else 3.0)  # ADV's samples are its path's
    if scenes is not None:
        np.savez(f"{OUT}/samples.npz", student=np.array(ims + [None], dtype=object)[:-1],
                 cfg=json.dumps({"steps": ADV_STEPS if ADV or DMD else 50, "cfg": ADV_CFG if ADV or DMD else 3.0, "text": TEXT, "train_s": round(state["train_s"])}))
    with open(f"{OUT}/{'bench' if BENCH_SIDE else 'student'}.json", "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "evals"}), flush=True)


def shift_of(h, w):
    """The SD3 shift training's t draw has at a picture of this size (sample_t's mean)."""
    return math.exp(T_MU + T_SIZE * math.log(math.sqrt(h * w) / T_REF))


def schedule(steps, h, w, dev):
    """t from 1 to 0 under the picture's own shift: SD3's t' = a t / (1 + (a - 1) t) with ln a the training mean
    sample_t gives a picture of this size, so the sampler spends its steps where training did."""
    import torch
    a = shift_of(h, w)
    s = torch.linspace(1, 0, steps + 1, device=dev)
    return a * s / (1 + (a - 1) * s)


def generate(net, jobs, dev, steps=50, cfg=3.0, lo=None, tau=0.0, guide=None, start=None, t_start=1.0, seed=0, dg=None):
    """jobs [((H, W) canvas, (h, w) picture, y, ym)] -> [uint8 (h, w, 3)]: Euler on v from the x-prediction, CFG on x.
    With lo, the steps from t <= tau run on lo instead (student_swap.py's split of two checkpoints by noise level).
    With guide, autoguidance (Karras et al. 2406.02507): the weak net's conditional prediction takes the unconditional
    branch's place, since CFG's push is also a push towards saturation (TODO 168) and the weak net's is not.
    With dg = (dg.Head, weight), discriminator guidance inside the head's t range (probes/dg.py)."""
    import torch
    g, gc = torch.Generator(device=dev).manual_seed(seed), torch.Generator(device=dev).manual_seed(seed + 1)
    ims = []
    for hw, (h, w), y, ym in jobs:
        m = torch.zeros((1, 1, *hw), device=dev)
        m[..., :h, :w] = 1
        z = torch.randn((1, 3, *hw), generator=g, device=dev)
        # REG's token has its own generator, so a REG arm's image noise is a plain arm's and the bench pairs them
        zc = torch.randn((1, net.reg_in.in_features), generator=gc, device=dev) if REG else None
        y2 = torch.cat([y, torch.zeros_like(y)]) if TEXT == "pooled" else torch.cat([y, y])
        ym2 = torch.cat([ym, ym]) if TEXT == "pooled" else torch.cat([ym, torch.zeros_like(ym)])
        ts = schedule(steps, h, w, dev)
        if start is not None:
            ts = torch.cat([ts.new_tensor([t_start]), ts[ts < t_start]])
            x0 = torch.from_numpy(start[len(ims)]).to(dev).permute(2, 0, 1).float() / 127.5 - 1
            z[0, :, :h, :w] = (1 - t_start) * x0 + t_start * z[0, :, :h, :w]
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
            for t0, t1 in itertools.pairwise(ts):
                if guide is not None:
                    assert not REG, "autoguidance's weak net has no REG token"
                    xc, xu = (n(z, m, t0.expand(1), y, ym).float() for n in (net, guide))
                elif cfg == 1 and zc is None:  # CFG 1 is the conditional branch alone: half the forwards
                    n = lo if lo is not None and t0 <= tau else net
                    xc = xu = n(z, m, t0.expand(1), y, ym).float()
                elif dg is not None and dg[0].ts[0] <= t0 <= dg[0].ts[-1]:
                    from probes.dg import pooled
                    assert zc is None, "a REG arm's token is not guided"
                    n = lo if lo is not None and t0 <= tau else net
                    got = {}
                    hk = n.blocks[-1].register_forward_hook(lambda mod, i, o: got.__setitem__(0, o))
                    with torch.enable_grad():  # the conditional branch's own forward feeds the head: one backward extra
                        zg = z.detach().requires_grad_()
                        xc, xu = n(torch.cat([zg, zg]), torch.cat([m, m]), t0.expand(2), y2, ym2).float().chunk(2)
                        gr, = torch.autograd.grad(dg[0](pooled(got[0][:1], m), float(t0)).sum(), zg)
                    hk.remove()
                    xc, xu = xc.detach(), xu.detach()
                else:
                    n = lo if lo is not None and t0 <= tau else net
                    xc, xu = n(torch.cat([z, z]), torch.cat([m, m]), t0.expand(2), y2, ym2,
                               **({} if zc is None else {"zc": torch.cat([zc, zc])})).float().chunk(2)
                x = xu + cfg * (xc - xu)
                if dg is not None and dg[0].ts[0] <= t0 <= dg[0].ts[-1]:  # the score's push, in x0: E[x0|z] = (z + t^2 s) / (1 - t)
                    x = x + dg[1] * t0 ** 2 / (1 - t0) * gr.float()
                z = z + (t1 - t0) * (z - x) / t0
                if zc is not None:  # the token's own Euler step, guided as the image is
                    cc, cu = n.reg_pred.float().chunk(2)
                    zc = zc + (t1 - t0) * (zc - (cu + cfg * (cc - cu))) / t0
        ims.append(((z[0, :, :h, :w].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
    return ims


def look(net, scenes, dev, path):
    """Generated over real, one column per held-out scene, each tile NEAREST-enlarged by an integer towards 512 px, the biggest held-out side."""
    from PIL import Image
    gen = generate(net, [((side(a.shape[0]), side(a.shape[1])), a.shape[:2], *yj) for a, yj in scenes], dev)
    pairs = [[t.repeat(k, 0).repeat(k, 1) for t in (g, a[..., :3])]
             for g, (a, _) in zip(gen, scenes) for k in [max(1, 512 // max(a.shape[:2]))]]
    s = max(max(t.shape[:2]) for p in pairs for t in p)
    cols = [np.concatenate([np.pad(t, ((0, s - t.shape[0]), (0, s - t.shape[1]), (0, 0)), constant_values=32)
                            for t in p], 0) for p in pairs]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.concatenate(cols, 1)).save(path)
    return gen


def sample(net, rs, gpu, make, dev):
    """The first 16 eval captions at their own sizes: a look."""
    from PIL import Image
    jobs = []
    for k, (_, a, _) in enumerate(rs):
        hw = (side(a.shape[0]), side(a.shape[1]))
        _, _, y, ym = gpu(make([k], hw))
        jobs.append((hw, a.shape[:2], y, ym))
    tiles = generate(net, jobs, dev)
    s = max(max(t.shape[:2]) for t in tiles)
    grid = np.full((4 * s, 4 * s, 3), 32, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, 4)
        grid[r * s:r * s + t.shape[0], c * s:c * s + t.shape[1]] = t
    Image.fromarray(grid).resize((4 * s * max(1, 512 // s), 4 * s * max(1, 512 // s)), Image.NEAREST).save(f"{OUT}/samples.png")


if __name__ == "__main__":
    main()
