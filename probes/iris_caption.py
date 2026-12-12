"""[pad.gen is the live code since 2026-11-04; this file is the measurement that chose its pieces.]
Gate 6: the quality lever. Gate 5 (iris_palsample.py) makes the grid and the
palette the sampler's job, so the LoRA under it only has to draw well. The
`mse` LoRA it ran on saw 8.5k centre crops with the empty prompt. This one
trains on the target:

* gated live, lossless rows that `pref_pred` scores >= 4, with a Qwen3-VL
  caption (26,218 on 2026-10-20). Each is trained *whole* at native 64-192 px
  (cropped by < 4 px to a multiple of 4, so one 16 px Iris patch is 4 x 4 art
  pixels), so the caption describes what the model sees; a centre crop of a
  big scene would be a caption of something else;
* the caption as the condition, dropped to the empty prompt on DROP of steps
  so CFG has an unconditional branch;
* warm from `mse`'s LoRA, so the pixel prior gate 5 measured is the start.

Text features are 61 KB a token (§ 14jr) and the 4B encoder does not fit the
card beside the 3B trainer, so the two take turns: CHUNK captions are encoded
and held in RAM trimmed to their tokens, then the encoder goes to the CPU and
the DiT trains through the chunk at batch 1 (variable size; § 14jr found
batching buys nothing on a saturated card).

best.pt is the held-out flow loss at fixed t and noise (a sampler-free
number), on a 30-minute train-time clock with last.pt. Sampling is
iris_palsample.py with LORA pointing here.

    ./gpu-job.sh iris-caption env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/iris_caption.py
"""
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pad import db, pg, util
from probes.iris_head import A, K
from probes.iris_lora import OUT as LORA_OUT
from probes.iris_lora import RANK, SHIFT, TARGETS
from probes.iris_roundtrip import config, load
from probes.klein_vae_roundtrip import composite
from probes.pixcolor import SOFT

OUT = os.environ.get("IRIS_CAPTION_OUT", "scratchpad/iris_caption")
# the LoRA a fresh OUT starts from; the tagged run warms from the untagged one's last.pt
WARM = os.environ.get("WARM", f"{LORA_OUT}/mse/last.pt")
# Measured style tags appended to the caption, so a prompt can ask for them. 16.8%
# of this set is dithered (dither.of > 0.02) and the 30-min LoRA drew 0-3% dithered
# and 0.29-0.42 soft steps against the set's 0.025 once k-means'd to 16 colours
# (§ 14jx): nothing in a Qwen caption says "dithered" or "crisp", so the model
# averaged towards smooth shading and no prompt could ask for anything else.
TAGS = os.environ.get("TAGS", "1") == "1"
# TODO 162. The gap is big canvases: >= 144 px fakes draw foreground edge 0.133 against their
# reals' 0.264, small ones 0.200 against 0.240, and a 3x detail weight did not move it (§ 14jx).
# SIZE: the native size as a caption line, so scale is an input and not a guess from the 4x
# pixel count. DENSE: train only on the top two-thirds by edge share, so the mean MSE learns
# is a denser one; the held-out eval keeps every image.
SIZE, DENSE = os.environ.get("SIZE") == "1", os.environ.get("DENSE") == "1"
DITHER = 0.02
# native sides; scenes raise MAX (human 5s: long side p50 400, 4% <= 192) and IRIS_K with it
MIN, MAX = int(os.environ.get("MIN_SIDE", "64")), int(os.environ.get("MAX_SIDE", "192"))
PREF = float(os.environ.get("PREF", "4.0"))
# One decode, shared by every run's OUT that reads the same rows. Any other set crops to whole
# 16 px, so one decode serves every K (16 // A patches); the sprite set keeps W's crop to 4.
SPRITES = (MIN, MAX, PREF) == (64, 192, 4.0)
DATA = "scratchpad/iris_caption/data.pkl" if SPRITES else f"scratchpad/iris_caption/data_{MIN}_{MAX}_{PREF:g}.pkl"
CROP = 4 if SPRITES else 16
# Iris tokens per image: 2,304 OOM'd at batch 1 on a fragmented card (§ 14jr fit 2,048 at
# 512² x 2); 1,792 is 28,672 art pixels at K 4 and drops 5.0% of the 64-192 set
MAX_SKIP = int(os.environ.get("MAX_SKIP", "20"))
AREA = int(os.environ.get("TOKENS", "1792")) * 256 // (K * K)
N_EVAL, DROP, LR = 64, 0.1, 1e-4
# a chunk's text states are host RAM: at pref >= 3.5 (an 11.1 GB data pickle) with PLAN's longer captions the third
# 2,048-caption encode passed the 48 GB scope at 1,981 s, so the data gate runs at 1,024
CHUNK = int(os.environ.get("CHUNK", "2048"))
TRAIN_S, EVAL_S = float(os.environ.get("TRAIN_S", str(6 * 3600))), 1800
# The x0 losses. Seven times the steps under MSE alone moved neither critic (s1800 -> s9000:
# pixel C2ST 0.648 -> 0.663, SigLIP 0.827 -> 0.854) and drew *fewer* edges (p50 0.093 ->
# 0.076 against the reals' 0.156): MSE's optimum at a noisy t is the mean of the plausible
# drawings, the mean of many textures is flat, and the sampler's projection snaps flat to
# one colour (§ 14jx). Both terms read the native-grid x0 the step already predicted, so
# they cost no second pass through the DiT. Each is scaled to EDGE/ADV times MSE's
# gradient norm at the output (VQGAN's adaptive weight), so no raw weight is tuned against
# a loss that moves 0.02. Only below T_LOW, where a sharp x0 is attainable: at t = 0.8
# the right x0 *is* blurred, and a critic there would teach hallucination.
EDGE, ADV, T_LOW = float(os.environ.get("EDGE", "0")), float(os.environ.get("ADV", "0")), 0.5
D_LR, EDGE_TAU = 2e-4, 0.01  # TAU: a sigmoid this narrow around SOFT counts what the hard share counts
# DETAIL=share matches one number per image, which uncorrelated 1-px noise can satisfy and which
# cannot say *where* (fakes leave 0.40 of the canvas background against the reals' 0.28);
# DETAIL=map matches 8-px windows at the native scale and at 2x, where noise averages away
DETAIL = os.environ.get("DETAIL", "share")
# The adaptive weight normalises the gradient away, so a term already at its target would
# keep pushing at full strength; the edge term is normalised by its *distance's* gradient
# instead and squared, so its pull is EDGE x MSE's at a gap of GAP0/2 and fades to zero at 0.
GAP0 = 0.2
# The critic would otherwise win on cues that are not detail: reals sit on exact palette
# colours and the x0 at t = 0.45 is honestly blurrier than at 0.05. Instance noise growing
# with t on both inputs blurs both cues (Diffusion-GAN's argument), and the critic skips its
# step while its running accuracy is over D_MAX, so it cannot run away from the generator.
D_NOISE, D_MAX = (0.02, 0.2), 0.9
# The adaptive weight sets the adversarial pull to ADV x MSE's gradient whatever the critic
# knows, so it is a floor as well as a cap: the first adv arm's critic sat at ln 4 (accuracy
# 0.500) for 4,000 steps while its noise went into the LoRA at half MSE's strength, and
# held-out loss at t = 0.1 went 0.039 -> 0.103 (§ 14jx). So the critic trains alone for D_WARM
# steps (VQGAN's disc_start), and after that the generator gets the term scaled by how far the
# critic's running accuracy is over chance, full at D_FULL: a critic with no signal adds nothing.
D_WARM, D_FULL = 1000, 0.65
# Square images also turned 90/270 degrees: right angles keep pixel art pixel art, but a turned
# scene has its sky at the side or below (the map arm drew a lighthouse prompt sideways,
# s9000 upside down). 0 keeps the left-right flip only.
ROT = int(os.environ.get("ROT", "1"))
# Constant LR with no averaging left the weights wandering: tags' held-out loss at t = 0.1 read
# 0.041 at step 13,294 and 0.073 at 17,008, and the map arm's bench went pixel C2ST 0.513 -> 0.617
# and edge 0.151 -> 0.096 between its 1 h and 2 h snapshots (§ 14jx). Every bench was one draw of
# a noisy trajectory. Evals, best.pt and the sampler read an EMA instead (~2,000 steps, ~17 min).
EMA = float(os.environ.get("EMA", "0.9995"))
# Cosine decay of LR from DECAY_FROM (train seconds) to LR_END at TRAIN_S, for a run extended to settle into its
# valley (owner, 2026-11-10: the DMD real score kept getting more data-ward from 2 h to 4 h at constant LR).
# Unset, LR stays constant as every earlier run trained.
DECAY_FROM, LR_END = float(os.environ.get("DECAY_FROM", "inf")), float(os.environ.get("LR_END", "1e-5"))
EVAL_T = (0.1, 0.3, 0.5, 0.8)
# LADDER=1 evaluates the warm weights once and exits, with the x0's edge gap at every t. MSE's x0
# is the mean over drawings that fit x_t, so it should be sparser than its real at high t and
# reach it as t -> 0; a gap still open at t = 0.05 is the network, one that closes is the sampler.
LADDER = os.environ.get("LADDER") == "1"
# PULL=<samples.npz of Turbo's scene128 SDEdit renditions>: each eval also asks whether the denoiser moves a rendition
# towards its real (gen.evaluate.pull), the alignment todo/190 found ranks DMD real scores where the loss does not.
# With PULL the run evaluates once before training too, so a chunk's first line is its starting point.
PULL = os.environ.get("PULL", "")
GAP_T = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5) if LADDER else (0.3,)
# Training t is sigmoid(randn + T_MU). At 0 the share of steps with t < 0.05 is 0.16%, and that is
# where a 1-px edge is decided; a negative T_MU moves the steps there with MSE still the only target,
# so it is the network-side fix that cannot fight the loss if LADDER finds the gap open at low t.
T_MU = float(os.environ.get("T_MU", "0"))
# GRIDLOSS=1 scores only the velocity's native-grid part, avg_pool(v) against avg_pool(eps - x). The input
# x = up(a) has no sub-block part, so x_t's is t * eps's, and its exact velocity is x_t's own sub-block
# part over t: nothing to learn. The grid sampler arms already use it so (their x0 is projected every
# step, which decays x_t's sub-block part as t), so MSE on it trains outputs no sampler reads, 3/4 of
# the dimensions at K 2. The input keeps Iris's i.i.d. display noise; LADDER prints the off-grid share.
GRIDLOSS = os.environ.get("GRIDLOSS") == "1"
# T_MU_SLOPE moves each image's T_MU by that much per doubling of its display side (sqrt of h * w) over 256
# px. SiD2 (arXiv 2410.19324 Tab. 1) found the best sigmoid-weighting bias falls ~1-2 per doubling (1 at 128,
# -3/-4 at 512, -5 at 1024); a bias step of -2 is a logit-t step of +1. Iris's own s = 2, 3, 4 at 256, 512,
# 1024 is a slope of only ~0.35, so a big scene's layout is decided where the trainer barely samples.
T_MU_SLOPE = float(os.environ.get("T_MU_SLOPE", "0"))
# TODO 167, Direct Discriminative Optimization (Zheng et al. 2025, arXiv 2503.01103). The ladder closes
# on real inputs, so a loss that grades only reals' x_t has nothing left to fix; DDO grades the model's
# own samples. The discriminator is the likelihood ratio of this LoRA against its frozen WARM copy, read
# off their flow errors on one shared x_t: delta = (err_ref - err) / DDO_TAU, loss -log s(delta) on a
# real and -DDO_ALPHA log(1 - s(delta)) on a guidance-free sample of the WARM model. MSE is its only
# ingredient and its optimum is p_data, so nothing in it pulls against the conditional mean.
# DDO is a dir holding prompts.json ([caption, h, w]) and samples.npz (iris_palsample's snap arm).
# DDO_TAU replaces the paper's beta: our errors are means, not ELBO sums, and with Adam the gradient's
# scale is moot, so TAU only sets the trust region - delta = 1 when the error moves by TAU.
DDO = os.environ.get("DDO")
# PLAN=p: on that share of visits the caption carries a second paragraph, in plan_prompts' format (prompt, plan,
# style), so the composer learns to read a planner's output and keeps the terse prompt alone as the other share
# (docs/generation/plan-compose-paint.md). The paragraph is caption_conflict.plan: the image's florence2 where its
# subject agrees with the title, else its noun tags - raw florence2 put another subject under 27% of titles.
PLAN = float(os.environ.get("PLAN", "0"))
# PARTS=1 (owner, 2026-11-03) replaces PLAN: each visit builds the caption from labelled parts, each kept at its own
# rate - qwen3-vl title, its view/colour paragraph, the florence2 that agrees with the title, the noun tags, the
# author's title - in a shuffled order behind the title, with the style paragraph always last (ADT_STYLE drops it).
# Every part added to the title raised CLIP retrieval of its own image (+0.051 author title to +0.124 florence2, tags
# alone 0.287 against the title's 0.491, § 14kp), so the model gets all of them and learns which to trust; dropping
# each one keeps a terse typed prompt in distribution. The rates are a first guess, not a measurement.
PARTS = os.environ.get("PARTS") == "1"
KEEP = {"title": 0.9, "view": 0.7, "desc": 0.5, "tags": 0.4, "author": 0.4}
# REFS=k (TODO 176, R1): each step draws 0..k of the image's nearest training neighbours (copies excluded) and shows
# them as clean in-context patch tokens (probes/iris_refs.py), so the composer learns to take parts from a set
# toward one real target. Eval rows carry their top k, so the held-out flow loss reads what the references buy.
REFS = int(os.environ.get("REFS", "0"))
DDO_ALPHA, DDO_TAU = float(os.environ.get("DDO_ALPHA", "4")), float(os.environ.get("DDO_TAU", "1e-3"))
# TODO 170(b), ADT (arXiv 2504.11423). bench256's SigLIP gap is content, not pixels - photographic
# portraits read worst and no named stat carries it (docs/generation/past-ddo.md) - and the x0 critic
# above graded a one-step x0 a 50-step trajectory never lands on (d_acc 0.508). So the generator here
# is the sampler's own path from a noised real at a t_s >= T_S_LO, with ADT_K of its steps keeping
# their gradient (rollout's docstring), and the critic is light heads on a frozen DINOv2-S: a
# semantic reader that is not SigLIP, so the bench's SigLIP C2ST stays an independent test. The fake is palette-snapped straight-through before
# the critic sees it, or exact palette colours alone would tell the classes apart. MSE stays on as
# the anchor (ADT's diffusion loss), and the adversarial gradient is scaled to ADT_W x MSE's on the
# LoRA, so no raw weight is tuned against a hinge whose scale moves. The generator takes it every
# ADT_G-th step; the critic learns every step.
# DUO (owner, 2026-10-30): ADT's rollout judged by two live critics, kept separate, both retrained every step on a
# replay of recent fakes so what the generator games is what they learn next. Heads on frozen SigLIP2 patch tokens
# hold the semantic side; a native-pixel CNN sees the speckle SigLIP's 384 px resize blurs into "detail" and its
# gradient asks for. A pixel critic alone is orthogonal to SigLIP's ranking (pixel_pick: rho -0.009, pick 0.800
# against single seeds 0.805-0.830), and pix_adv paid SigLIP in speckle when its pixel critic took one small step per
# G step and sat at chance; ADT's DINO heads learned from one pair a step and sat at 0.58-0.61. So: DUO_DSTEPS critic
# steps a G step on DUO_B fakes from the replay against as many reals, and each critic's pull scaled to its own share
# of MSE's gradient, so neither drowns the other. DINO stays unoptimised as the gaming check; the orphan rate was one
# too until W_ORPH below.
DUO = os.environ.get("DUO") == "1"
W_SIG, W_PIX = float(os.environ.get("W_SIG", "0.3")), float(os.environ.get("W_PIX", "0.3"))
DUO_B, DUO_DSTEPS, DUO_REPLAY, DUO_CROP = int(os.environ.get("DUO_B", "8")), int(os.environ.get("DUO_DSTEPS", "2")), 512, 64
SIG_LAYERS, R1_PIX = (8, 16, 24), float(os.environ.get("R1_PIX", "0.1"))
# PIX_NET: a timm name puts that pretrained backbone in the pixel critic's place, fed the crop at 4x NEAREST so a
# stride-4 stem (ConvNeXt's patchify is exactly 4x4) gives one feature per art pixel. pixel_critic_init.py, 300 steps on
# deploy's fakes: scratch deep() held-out AUC 0.552, scratch ResNet-18 at 4x 0.754, ImageNet ResNet-18 at 4x 0.88-0.91
PIX_NET, PIX_LR = os.environ.get("PIX_NET", "deep"), float(os.environ.get("PIX_LR", "1e-4"))
PIX_CHUNK = int(os.environ.get("PIX_CHUNK", "16"))  # crops per backward in the critic step
# The balance is a controller, not a tuned constant (owner, same day): each critic's accuracy on a fresh batch, read
# before it learns from it, is held in DUO_ACC. Over the top it skips its steps and the generator catches up; under the
# bottom it takes twice DUO_DSTEPS; and its pull on the generator fades to 0 as its accuracy falls to chance, so a
# critic that knows nothing steers nothing (ADV's gate, per critic). StyleGAN2-ADA holds its D to a target the same way.
DUO_ACC = tuple(float(v) for v in os.environ.get("DUO_ACC", "0.6,0.8").split(","))
# Both critics' reals go through the snap the fakes do, at the same cap: of the scene rows 54% use more than 32
# colours and 38% more than 64 (p90 560), so against unsnapped reals a critic wins on colour count, a thing the
# generator can answer through the straight-through snap only with per-pixel variation - speckle. 64 is deploy's
# RICH budget (iris_palsample), so the rollout's fakes carry no fewer colours than the bench's.
NCOL_CAP = int(os.environ.get("NCOL_CAP", "64"))
# PixelDiT's critic review (TODO 184), off by default so hours 1-20 read as they ran. NCOL_CAP 128 is deploy's RICH
# since hour 13, so a 64 cap on the reals made "more colours" a fake tell on rich-palette rows (38% of scene rows use
# over 64). W_COL: an MLP on a soft colour histogram plus Oklab L structure; colour usage is h19's largest tell left
# (census 0.69 linear / 0.77 MLP, TODO 180) and no critic read it. W_FULL: a ResNet on the whole native at 2x, since
# the crop critic's 64 px never judges composition. PULL_CROPS: the pull reads crops covering a quarter of the image
# (4-16) instead of 4, on the larger natives the 4 left most of the drawing unjudged that step.
W_COL, W_FULL = float(os.environ.get("W_COL", "0")), float(os.environ.get("W_FULL", "0"))
PULL_CROPS = os.environ.get("PULL_CROPS") == "1"
# PAL_HEAD (owner, 2026-11-02): the deploy rollout's palette comes from a head on the caption vector instead of k-means
# on the draft (iris_palsample.pal_head), and the projection passes the critics' pull into it, so it learns palettes
# whose draws read real, not only the real's. PAL_AUX weighs the anchor: cover + foreign (probes/palette_predict.py)
# against the chunk's own reals, every step on 32 of its captions, so the head sees ~150x the examples the rollout
# gives it. Frozen crop critics put deploy draws at AUC 0.87 from hour 19 to 23, unmoved by twice W_PIX or a harder
# TWIN merge, and its surest fakes are k-means's ragged many-shade gradients (TODO 180).
PAL_HEAD, PAL_AUX = os.environ.get("PAL_HEAD") == "1", float(os.environ.get("PAL_AUX", "1"))
# The critics' summed pull on the head, as a multiple of the anchor's gradient norm. Their LoRA lam was measured on
# the LoRA, so on the head it came out at 0.015-0.28 of the anchor (hour 25), leaving a caption->real-palette
# regressor, which closes only 15% of global -> own palette (palette_predict.py). Fixed so the critics shape it.
PAL_ADV = float(os.environ.get("PAL_ADV", "1"))
# W_PAL (owner, 2026-10-30): the snap above is straight-through, so nothing asks the model itself for few colours -
# only the post-hoc k-means makes them, and Potts then draws 1 px contours where the raw drawing had near-duplicate
# shades. VQ-VAE's commitment term on the rollout: each native pixel's squared distance to its own k-means colour,
# k = the real's count (4..NCOL_CAP), so a drawing the prompt's real did in 6 colours is pulled to 6. Close shades
# merge nearly free and distinct ones cost their distance - the merge the owner asked for. Weighted like the critics.
# Off by default since DUO hour 4 (owner, 2026-10-30): the raw rollout already sat ~5/255 from its palette (res_pal
# median 0.0012), orphans held 0.127 against the hour before's 0.136, and it costs a backward through the rollout.
# An orphan on an exact palette colour costs it nothing, so it never aimed at the tell that is left.
W_PAL = float(os.environ.get("W_PAL", "0"))
# W_ORPH (owner, 2026-10-30): orphans are the tell left (fakes 0.12-0.14, reals 0.06 after 4 h) and the pixel critic
# does not carry them: doubling a real crop's orphans moves its logit 0.04 (AUC 0.54), and its descent step on a
# fake's orphan points toward the neighbours' colour on 0.500 [0.496, 0.503] of 79k (probes/pix_orphan_sense.py). So
# the excess is asked for directly (orphan_excess), weighted like the critics. Bench speckle stats and DINO check it.
W_ORPH = float(os.environ.get("W_ORPH", "0.3"))
# W_NEAR (owner, 2026-10-31: "leave it to the model to learn it"): deploy draws fill flats with neighbours in all
# but the same shade - near pairs (Oklab step under SOFT) are 0.69 of differing neighbour pairs before the finish
# against the reals' 0.16, flat from hour 1 to hour 7, and every finish that removes them without seams cost SigLIP
# (+0.037 [+0.016, +0.058], probes/potts_seam.py). The critics left it in seven hours, so the excess is asked for
# directly, as orphans are (near_excess).
W_NEAR = float(os.environ.get("W_NEAR", "0"))
# W_TXT (owner, 2026-10-31: reward prompt following): the critics never see the prompt, so MSE was the only term tying
# the draw to it. Asked of SigLIP2 directly - base text tower on the title, the image tower the critic already runs -
# as a hinge to the prompt's own real: cos(real, title) - cos(fake, title), and nothing once the fake is level. Without
# that cap the term is CLIP guidance, frozen and unbounded, whose known game is writing the subject's name into the
# image (SigLIP reads text, and glyph soup is already hour 11's commonest tell). The bench's R@1 reads the same image
# tower through pixel_nouns' text tower, so prompt_clip.py's CLIP B/32 is the independent check.
W_TXT = float(os.environ.get("W_TXT", "0"))
# W_MAT (owner, same day): a third live critic that does see the prompt - a projection discriminator (Miyato & Koyama
# 2018; StyleGAN-T's and GigaGAN's D condition the same way): the cosine of a head on SigLIP2's pooled image vector and
# a head on the generator's own encoding of the caption (the vectors it is conditioned on: free, and no 64-token cap),
# taken relative to a random other prompt of the chunk: d = s(x, t) - s(x, t'). The relative form cancels any part of
# the score that ignores t, so it cannot relearn the SigLIP critic's text-blind tells and its pull is alignment only;
# reals must beat a wrong caption to read real, which is GAN-INT-CLS's mismatched-real negative without a third class.
# Unlike W_TXT it is retrained on the fakes, so a typed-in subject name stops paying once the critic learns reals
# don't do it. Own optimiser and checkpoint key, so resuming the other critics is untouched. Gated by DUO_ACC like them:
# draws that align as well as reals hold it at chance, and then it pulls nothing.
W_MAT = float(os.environ.get("W_MAT", "0"))
ADT = os.environ.get("ADT") == "1" or DUO
ADT_W, ADT_K, ADT_G, T_S_LO = (float(os.environ.get("ADT_W", "0.5")), int(os.environ.get("ADT_K", "3")),
                               int(os.environ.get("ADT_G", "2")), float(os.environ.get("T_S_LO", "0.3")))
# ADT warms its critic alone first: 1,000 steps there, 500 here at ~3 s a step
ADT_DWARM = int(os.environ.get("ADT_DWARM", "500"))
# ADT_CFG (2026-10-31): the rollout guided as deploy draws are. Unguided, DUO's pixel critic was 0.84 on rollouts and
# at chance on deploy's CFG 3 draws (0.43-0.55, duo_cycle on the training view) that a fresh C2ST separated at 0.67:
# its tells were the rollout's. Plain CFG over the null caption; deploy's style CFG needs a style-less caption cache
# that training does not hold. 0 = off. Twice the rollout's forwards.
ADT_CFG = float(os.environ.get("ADT_CFG", "0"))
# ADT_STYLE: deploy's style term too, g = u + CFG (n - u) + STYLE (c - n), n the caption less its last paragraph (the
# style line, as the sampler splits it). Unguided was not a way out: at hour 8 CFG 1 lost +0.233 pixel_ens, +0.274
# SigLIP and -0.258 R@1 against CFG 3 / style 6, paired, and drew the noisier raw (near share 0.83 against 0.63).
# Three forwards a rollout step; n is a second encode per chunk, so halve CHUNK to stay under the job's 48 GB.
ADT_STYLE = float(os.environ.get("ADT_STYLE", "0"))
assert not ADT_STYLE or ADT_CFG, "ADT_STYLE mixes on top of ADT_CFG's null row"
ADT_STEPS = int(os.environ.get("ADT_STEPS", "20"))  # Euler over the sampler's shift-4 grid; 50 doubles the step
# ADT_DEPLOY=1 (owner, 2026-10-31: no difference between train and deploy, then let the critics work): the rollout is
# iris_palsample's deploy draw - its preset, its solver loop (DPM++ 25, grid every call, PALFIT palette at the
# prompt's budget), unguided at t = 1 as its solver is, then Potts and chroma on the uint8 image - from pure noise,
# with ADT_K model calls keeping their gradient and every projection straight-through. Replaces T_S_LO, ADT_STEPS,
# ADT_CFG/ADT_STYLE's weights and the real-count snap. The hour-9 pixel critic scored deploy draws at AUC 0.37
# while it held ~0.89 on its own rollouts (duo_cycle): each mismatch is a tell it can learn that deploy never shows.
ADT_DEPLOY = os.environ.get("ADT_DEPLOY") == "1"
if ADT_DEPLOY:
    os.environ.setdefault("PRESET", "deploy")  # read when iris_palsample is imported, inside the rollout
# TODO 170(c), DRL (arXiv 2606.19162): with ADT=1, DRL=<head.pt> swaps the online heads for a linear head fitted
# once, offline, on the same DINO features of the deployed sampler's fakes against reals (probes/dino_head.py),
# so its logit estimates log q/p_W. The online heads sat at 0.58-0.61 token accuracy for 2 h at batch 1; the
# offline probe on those features reads 0.964. No critic steps, so no warm-up; the rollout and the adaptive
# weight stay ADT's, and MSE stays the anchor DRL's KL term is.
DRL = os.environ.get("DRL")
# TODO 170(d), FAIL's critic for pathwise updates (arXiv 2602.12155; CAFM, 2604.11521, lands on the
# same one): the flow model itself. Iris's base weights plus a LoRA of its own ("d"), RMSNorm +
# spectral-norm linear heads on BBC_TAPS' image tokens, the caption entering through the trunk.
# ADT's frozen DINO heads sat at 0.58-0.61 token accuracy for 2 h. BBC is a dir laid out like DDO's:
# the deployed sampler's own samples, so the critic learns what drawn128 scores. Each is renoised to t
# and moved one BBC_DT step by the trained v (FAIL-PD's x0'), so the critic sees a sharp image plus
# that step's error, never a blurry x0 estimate. Least squares, betas (0, 0.95) and a 1e-3 centering
# penalty are CAFM's; its D LR of 5e-5 diverged where 1e-5 held.
BBC = os.environ.get("BBC")
BBC_TAPS, BBC_DT, BBC_DLR = (8, 16, 24), float(os.environ.get("BBC_DT", "0.1")), float(os.environ.get("BBC_DLR", "2e-5"))
BBC_DWARM = int(os.environ.get("BBC_DWARM", "200"))
# where-we-stand.md item 3 (§ 14ke): the scene critic reads grain - tmu1's fakes have 4x the reals' 0.06-0.1 Oklab
# steps between neighbours and 1/3.5 their > 0.4 ones, no post-process moved it, and the edge term reads the
# teacher-forced x0, which a sampler's trajectory never lands on. STEP=w matches the share of neighbour steps over
# each STEP_BINS edge (soft, as EDGE_TAU) on ADT's rollout from a noised real, at the native scale and 2x, against
# the same real's, scaled to w x MSE's gradient on the LoRA as ADT's term is. Global, not per window: from a start
# near t = 1 the rollout's layout is not the real's.
STEP, STEP_BINS = float(os.environ.get("STEP", "0")), (0.06, 0.1, 0.15, 0.25, 0.4)
DINO_LAYERS = (3, 6, 9, 12)  # hidden_states[0] is the embedding, so these are ADT's blocks 2, 5, 8, 11


def rows():
    conn = db.connect()
    got = conn.execute(f"""
        SELECT i.id, i.clean_path, c.text FROM images i
        JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred' AND f.conf >= {PREF}
        JOIN captions c ON c.image_id = i.id AND c.model = 'qwen3-vl'
        WHERE i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false AND i.clean_path IS NOT NULL
          AND least(i.native_w, i.native_h) >= {MIN} AND greatest(i.native_w, i.native_h) <= {MAX}
        ORDER BY {pg.draw('i.id')}""").fetchall()
    conn.close()
    return [tuple(r) for r in got]


def prepare(job):
    try:
        rgb, _ = composite(job[1])
    except Exception:  # noqa: BLE001  (an unreadable file is a dropped row; the count says how many)
        return None
    h, w = (s // CROP * CROP for s in rgb.shape[:2])
    if min(h, w) < MIN or max(h, w) > MAX:  # native_w/h can predate a re-clean
        return None
    y, x = (rgb.shape[0] - h) // 2, (rgb.shape[1] - w) // 2
    return job[0], rgb[y:y + h, x:x + w], job[2]


def data():
    path = DATA
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    rs = rows()
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        got = [r for r in ex.map(prepare, rs, chunksize=32) if r is not None]
    print(f"{len(got)} images of {len(rs)} rows in {time.time() - t0:.0f}s", flush=True)
    with open(path, "wb") as fh:
        pickle.dump(got, fh)
    return got


from pad.gen.style import style  # noqa: E402,F401  the bench and probes import it from here


def tag(st, cuts, ecuts=None):
    """A style line from `style`'s numbers. Softness and detail are by the set's
    terciles, so each word names a third of it and the middle says nothing."""
    dith, n, soft = st[:3]
    parts = ["dithered shading"] if dith > DITHER else []
    # the s1800 LoRA drew edge share p50 0.09 against its prompts' own images' 0.156
    # and SigLIP's whole fake/real gap was the pref axis that tracks it (0.838 -> 0.474
    # with pref projected out, § 14jx): a word for it lets a prompt ask for density
    if ecuts is not None and len(st) > 3:
        if st[3] >= ecuts[1]:
            parts.append("dense intricate detail")
        elif st[3] <= ecuts[0]:
            parts.append("simple sparse detail")
    if soft <= cuts[0]:
        parts.append("crisp hard-edged shading")
    elif soft >= cuts[1]:
        parts.append("soft smooth shading")
    b = next((b for b in (4, 8, 16, 32, 64) if n <= b), None)
    parts.append(f"a palette of at most {b} colours" if b else "a rich palette")
    s = ", ".join(parts)
    return s[0].upper() + s[1:] + "."


def tagged(ds):
    """The captions with their style line, cached by image id beside DATA."""
    path = f"{os.path.dirname(DATA)}/style.pkl"
    got = {}
    if os.path.exists(path):
        with open(path, "rb") as fh:
            got = pickle.load(fh)
    todo = [r for r in ds if len(got.get(r[0], ())) < 4]  # 3-tuples predate the edge share
    import torch
    # serial, the 128-512 px scene set ran under 450 images a minute: 90 min of an idle card for 42k
    with ProcessPoolExecutor(util.cores(), initializer=torch.set_num_threads, initargs=(1,)) as ex:
        for j, (r, st) in enumerate(zip(todo, ex.map(style, (r[1] for r in todo), chunksize=64))):
            got[r[0]] = st
            if j % 5000 == 0:
                print(f"style {j}/{len(todo)}", flush=True)
    if todo:
        with open(path, "wb") as fh:
            pickle.dump(got, fh)
    cuts = np.percentile([got[r[0]][2] for r in ds], [100 / 3, 200 / 3])
    ecuts = np.percentile([got[r[0]][3] for r in ds], [100 / 3, 200 / 3])
    print(f"style: {np.mean([got[r[0]][0] > DITHER for r in ds]):.3f} dithered, soft terciles {cuts.round(3)}, "
          f"edge terciles {ecuts.round(3)}", flush=True)
    if DENSE:
        ds = ds[:N_EVAL] + [r for r in ds[N_EVAL:] if got[r[0]][3] > ecuts[0]]
        print(f"DENSE: {len(ds) - N_EVAL} training images over edge share {ecuts[0]:.3f}", flush=True)
    return [(r[0], r[1], f"{r[2]}\n\n{tag(got[r[0]], cuts, ecuts)}{size_line(*r[1].shape[:2])}") for r in ds]


def compose(p, rng):
    """One visit's caption from a row's parts (PARTS); at least one content part survives the drops."""
    while True:
        got = {k: p[k] for k in KEEP if p[k] and rng.random() < KEEP[k]}
        if any(k in got for k in ("title", "desc", "tags", "author")):
            break
    rest = [got[k] for k in rng.permutation([k for k in got if k != "title"])]
    return "\n\n".join(([got["title"]] if "title" in got else []) + rest + [p["style"]])


def size_line(h, w):
    return f" Drawn at {w}x{h} pixels." if SIZE else ""


def orphan_excess(raw, hard, real):
    """(1, 3, h, w) rollout before and after the snap, and its real snapped alike -> scalar or None. Only the fake's
    orphans over the real's count, so a dither the real has stays free: of the raw pixels, the q most unlike their
    nearest 4-neighbour, q = the excess share. Its gradient pulls each to that neighbour - the fix, by construction.
    A pixel matching 2+ of its diagonals is a checkerboard dither, not speckle, and is neither counted nor pulled:
    ordered dither is the fakes' widest gap at hour 3 (per-image p50 0.005 vs the reals' 0.008, the named stat's
    AUC 0.32) and lone orphans the speckle (0.031 vs 0.018), so pulling every orphan would cut the one to fix the other.
    ponytail: a whole-image count, so a fake can trade its real's dither for speckle elsewhere; windowed if it does."""
    import torch
    import torch.nn.functional as F

    def nb_d(z):  # squared distance to each 4-neighbour, edges replicated (as orphans())
        h, w = z.shape[-2:]
        p = F.pad(z, (1, 1, 1, 1), mode="replicate")
        return torch.stack([((p[..., a:a + h, b:b + w] - z) ** 2).sum(1)[0] for a, b in ((0, 1), (2, 1), (1, 0), (1, 2))])

    def dith(z):  # matches 2+ diagonals
        h, w = z.shape[-2:]
        p = F.pad(z, (1, 1, 1, 1), mode="replicate")
        return sum(((p[..., a:a + h, b:b + w] - z) ** 2).sum(1)[0] <= 1e-6 for a in (0, 2) for b in (0, 2)) >= 2

    lone = lambda z: (nb_d(z) > 1e-6).all(0) & ~dith(z)  # noqa: E731
    q = float(lone(hard).float().mean() - lone(real).float().mean())
    if q <= 0:
        return None
    d = nb_d(raw).min(0).values.masked_fill(dith(hard), 0).flatten()
    return d.topk(max(1, int(q * d.numel()))).values.mean()


def near_excess(raw, hard, real):
    """(1, 3, h, w) rollout before and after the snap, and its real snapped alike -> scalar or None. Neighbour pairs
    whose snapped colours differ by under pixcolor.SOFT, past the real's share of such pairs (a real ramp stays free):
    of those pairs, the excess share closest in the raw, pulled together - the merge Potts does after the draw, learnt.
    Distance, not its square, so a pair already nearly merged is still pulled the whole way."""
    import torch

    from probes.pixcolor import SOFT, oklab

    def pairs(z, eps=0.0):  # Oklab distance of each right and down neighbour pair
        lab = oklab(z[0].permute(1, 2, 0), eps)
        return torch.cat([((lab[1:] - lab[:-1]) ** 2).sum(-1).add(1e-12).sqrt().flatten(),
                          ((lab[:, 1:] - lab[:, :-1]) ** 2).sum(-1).add(1e-12).sqrt().flatten()])

    near = lambda d: (d > 1e-3) & (d < SOFT)  # noqa: E731
    with torch.no_grad():
        mask = near(pairs(hard))
        q = float(mask.float().mean() - near(pairs(real)).float().mean())
    if q <= 0:
        return None
    d = pairs(raw, 1e-4)[mask]
    return (-(-d).topk(max(1, min(d.numel(), int(q * mask.numel())))).values).mean()


def Up4(name, scale=4):
    """A pretrained timm backbone with one logit, reading [-1, 1] native crops at `scale`x NEAREST in its own normalisation.
    BatchNorm stays on its ImageNet statistics: DUO's batches are all fake or all real, and the generator's pull is 4
    crops of one image, so batch statistics would normalise away the whole-batch excess (speckle everywhere) the
    critic is for. No spectral norm: R1 holds the critic smooth."""
    import timm
    import torch
    import torch.nn.functional as F

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = timm.create_model(name, pretrained=True, num_classes=1)
            c = self.m.pretrained_cfg
            self.register_buffer("mean", torch.tensor(c["mean"])[:, None, None], persistent=False)
            self.register_buffer("std", torch.tensor(c["std"])[:, None, None], persistent=False)
            # Nothing calls disc.train(), so without this the override below never ran: Iris h18's crop critic trained
            # on batch statistics, and the one-image whole-scene critic normalised each image by itself and then died
            # on a 1x1 layer4 map (TODO 184).
            self.train()

        def train(self, mode=True):
            super().train(mode)
            for b in self.modules():
                if isinstance(b, torch.nn.modules.batchnorm._BatchNorm):
                    b.eval()
            return self

        def forward(self, x):
            return self.m(((F.interpolate(x, scale_factor=scale, mode="nearest") + 1) / 2 - self.mean) / self.std)
    return M()


def train():
    # here, not at import: student and iris_kd_cache import the helpers at IRIS_K=2, where the sprite crop of 4 is not
    assert CROP % A == 0, "the cached crop must be whole Iris patches at this K"
    import iris3b.text  # noqa: F401  (registers the encoder)
    import torch
    import torch.nn.functional as F
    from iris3b.registry import TEXT_ENCODERS
    from peft import LoraConfig, inject_adapter_in_model

    ds = [r for r in data() if r[1].shape[0] * r[1].shape[1] <= AREA]
    if TAGS:
        ds = tagged(ds)
    os.makedirs(OUT, exist_ok=True)
    ev, tr = ds[:N_EVAL], ds[N_EVAL:]
    if os.environ.get("HOLD"):  # drawn128's reals are training rows; a long run must not pass it by memorising them
        hold = set(json.loads(Path(os.environ["HOLD"]).read_text()))
        tr = [r for r in tr if r[0] not in hold]
        print(f"HOLD: {len(tr)} training images", flush=True)
    cur = []  # the references the next forward reads
    if REFS:
        from probes import iris_refs
        from probes.iris_common import up as up1
        assert not (DDO or ADT or BBC or STEP), "references are drawn for the real row; the fake paths would read them"
        # REFS_SRC=text (R2): the sampler's own text retrieval, from each row's caption head, in place of image kNN
        nbr = iris_refs.text_sets([r[0] for r in tr + ev], [r[2].split("\n\n")[0] for r in tr + ev], [r[0] for r in tr]) \
            if os.environ.get("REFS_SRC") == "text" else iris_refs.knn([r[0] for r in tr + ev], [r[0] for r in tr])
        arr = {r[0]: r[1] for r in tr}

        def show(i, k, rng=None):
            """Row id i's references: k of its top 16 at random with rng, its top k without."""
            pick = list(rng.permutation(nbr.get(i, []))[:k]) if rng is not None else nbr.get(i, [])[:k]
            cur[:] = [up1(iris_refs.fit(arr[j], len(pick), K, rng), 1)[0] for j in pick]
    plans = {}
    if PLAN:
        from pad import nouns as nh
        from pad.suspects import vectors

        from probes import caption_conflict as cc
        conn = db.connect()
        ids = [r[0] for r in tr]
        f2 = dict(conn.execute("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)",
                               (ids,)).fetchall())
        vec = vectors(conn, ids)
        conn.close()
        tags = dict(zip(vec, cc.ranked_tags(np.stack(list(vec.values()))))) if vec else {}
        vocab = set(nh.head()["vocab"].tolist())
        for r in tr:
            p = cc.plan(r[2].split("\n\n")[0], f2.get(r[0]), tags.get(r[0]), vocab)
            if p:
                plans[r[0]] = p
        kept = sum(plans[i] == " ".join(f2[i].split()) for i in plans if i in f2)
        print(f"PLAN {PLAN}: {len(plans)}/{len(tr)} training rows carry a plan - {kept} florence2 that agrees with "
              f"the title, {len(plans) - kept} noun tags ({len(f2)} had a florence2)", flush=True)
    parts = {}
    if PARTS:
        from pad import nouns as nh
        from pad.suspects import vectors

        from probes import caption_conflict as cc
        conn = db.connect()
        ids = [r[0] for r in tr]
        f2 = dict(conn.execute("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)",
                               (ids,)).fetchall())
        au = dict(conn.execute("SELECT image_id, meta->>'title' FROM image_side WHERE image_id = ANY(?)",
                               (ids,)).fetchall())
        vec = vectors(conn, ids)
        conn.close()
        tags = dict(zip(vec, cc.ranked_tags(np.stack(list(vec.values()))))) if vec else {}
        vocab = set(nh.head()["vocab"].tolist())
        for r in tr:
            ps = r[2].split("\n\n")  # title, qwen3-vl's view/colour paragraph(s), data()'s style line
            title = ps[0]
            d = f2.get(r[0])
            a = (au.get(r[0]) or "").strip()
            parts[r[0]] = {"title": title, "view": "\n\n".join(ps[1:-1]) or None,
                           "desc": " ".join(d.split()) if d and cc.agrees(title, d, vocab) else None,
                           "tags": f"It shows {', '.join(tags[r[0]])}." if tags.get(r[0]) else None,
                           "author": f'Title: "{a}"' if len(a) > 2 else None, "style": ps[-1]}
        print("PARTS: " + ", ".join(f"{k} {np.mean([p[k] is not None for p in parts.values()]):.3f}" for k in KEEP),
              flush=True)

    cfg = config()
    enc = TEXT_ENCODERS.build(cfg.text_encoder.name, cfg.text_encoder, device="cpu")
    null = enc.to("cuda").null("")
    ny = null.embeddings[0][null.mask[0].bool()].to(torch.bfloat16).cpu()
    enc.to("cpu")  # the DiT loads onto the card next

    def encode(caps):
        """-> one (L, 12, 2560) bf16 CPU tensor per caption, its real tokens only."""
        enc.to("cuda")
        out = []
        with torch.no_grad():
            # 32 long captions OOM beside the 8 GB encoder, and 8 did once the LoRA's fp32 EMA joined it on the card
            for i in range(0, len(caps), 4):
                e = enc.encode(caps[i:i + 4])
                out += [y[m.bool()].to(torch.bfloat16).cpu() for y, m in zip(e.embeddings, e.mask)]
        enc.to("cpu")
        torch.cuda.empty_cache()
        return out

    model = load(cfg).requires_grad_(False).cpu()
    model = inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS), model)
    names = [n for n, p in model.named_parameters() if "lora_" in n]
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora:
        p.data = p.data.float()
    model.activation_checkpointing = "full"  # the only policy that fits (§ 14jr)
    opt = None
    state = {"step": 0, "train_s": 0.0, "best": float("inf"), "evals": [], "pos": 0}
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt")
        model.load_state_dict(ck.get("lora_raw", ck["lora"]), strict=False)
        state = ck["state"]
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)
    else:
        # copied into the leading slice, so a wider LORA_RANK starts as WARM exactly: the new columns of
        # lora_B keep peft's zeros and the new rows of lora_A its random init, which gives them a gradient
        sd = dict(model.named_parameters())
        for k, v in torch.load(WARM)["lora"].items():
            sd[k].data[tuple(slice(0, n) for n in v.shape)] = v.float()
        ck = None
    if DDO or BBC:
        with open(f"{DDO or BBC}/prompts.json") as fh:
            fcaps = [c for c, _, _ in json.load(fh)]
        fz = np.load(f"{DDO or BBC}/samples.npz", allow_pickle=True)
        fakes = [(fcaps[p], a) for (p, _), a in zip(fz["jobs"], fz[next(k for k in fz.files if k not in ("jobs", "cfg", "resid"))])]  # snap or pal
        fakes = [f for f in fakes if f[1].shape[0] * f[1].shape[1] <= AREA]
        print(f"{len(fakes)} fakes", flush=True)
    if DDO:
        ref = {k: v.float().cuda() for k, v in torch.load(WARM)["lora"].items()}
        print(f"DDO: alpha {DDO_ALPHA}, tau {DDO_TAU}", flush=True)
    ev_y = encode([c for _, _, c in ev])
    pulls = []
    if PULL:  # (Turbo's rendition, its real, tokens) of every 4th scene128 real, held out by HOLD
        with open("scratchpad/scene128/data.pkl", "rb") as fh:
            preals = [r[1][..., :3] for r in pickle.load(fh)]
        pz = [np.asarray(a)[..., :3] for a in np.load(PULL, allow_pickle=True)["pal"]]
        with open("scratchpad/scene128_retr/prompts.json") as fh:
            pcaps = [p[0] if isinstance(p, list) else p for p in json.load(fh)]
        ids = range(0, len(pz), 4)
        pulls = list(zip([pz[i] for i in ids], [preals[i] for i in ids], encode([pcaps[i] for i in ids])))
    from probes.pixcolor import from_oklab, kmeans, nearest, oklab
    sn = torch.nn.utils.parametrizations.spectral_norm
    # a PatchGAN on art pixels: ~22 px receptive field sees texture and its edges, not the
    # composition MSE already learns; spectral norm because batch 1 leaves nothing to normalise
    disc = torch.nn.Sequential(
        sn(torch.nn.Conv2d(3, 64, 3, padding=1)), torch.nn.LeakyReLU(0.2),
        sn(torch.nn.Conv2d(64, 128, 4, 2, 1)), torch.nn.LeakyReLU(0.2),
        sn(torch.nn.Conv2d(128, 256, 4, 2, 1)), torch.nn.LeakyReLU(0.2),
        sn(torch.nn.Conv2d(256, 1, 3, padding=1))).cuda()
    if DUO:
        from probes.pix_adv import Sig
        from probes.pixel_pick import deep
        sig = Sig("cuda")
        disc = torch.nn.ModuleDict({"sig": torch.nn.ModuleList(torch.nn.Sequential(
            sn(torch.nn.Conv1d(1152, 128, 1)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 128, 9, padding=4)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 1, 1))) for _ in SIG_LAYERS), "pix": deep() if PIX_NET == "deep" else Up4(PIX_NET),
            **({"full": Up4(PIX_NET, 2)} if W_FULL else {}),
            **({"col": torch.nn.Sequential(sn(torch.nn.Linear(512 + 48, 256)), torch.nn.LeakyReLU(0.2),
                                           sn(torch.nn.Linear(256, 1)))} if W_COL else {})}).cuda()
        # in state, so the hourly restarts keep the controller's reading instead of reopening at chance with no pull
        replay, duo_acc, snapped = [], state.setdefault("duo_acc", {"sig": 0.5, "pix": 0.5}), {}
        replay_t, mat, m_opt = [], None, None
        palhead = p_opt = None
        if PAL_HEAD:
            from probes import iris_palsample as ps
            palhead = ps.pal_head().cuda()
            p_opt = torch.optim.Adam(palhead.parameters(), lr=1e-4)
        for k, w in (("col", W_COL), ("full", W_FULL)):
            if w:
                duo_acc.setdefault(k, 0.5)
        if W_MAT:
            duo_acc.setdefault("mat", 0.5)
            mat = torch.nn.ModuleDict({k: torch.nn.Sequential(
                torch.nn.LayerNorm(d), torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, 256))
                for k, d in (("img", 1152), ("txt", 2560))}).cuda()
            mat.scale = torch.nn.Parameter(torch.tensor(10.0, device="cuda"))
            m_opt = torch.optim.Adam(mat.parameters(), lr=D_LR, betas=(0.5, 0.999))

            def mat_logit(pooled, t, tw):
                """(b, 1152) pooled image, (b, 2560) own and wrong caption vectors -> (b,) logits, positive = real."""
                i = F.normalize(mat["img"](pooled), dim=-1)
                return mat.scale * ((i * F.normalize(mat["txt"](t), dim=-1)).sum(-1)
                                    - (i * F.normalize(mat["txt"](tw), dim=-1)).sum(-1))
        if W_TXT:  # on the CPU: one 64-token title per G step is ~0.1 s there, and 1.7 GB of fp16 is not free here
            from functools import lru_cache

            from transformers import AutoModel, AutoTokenizer

            from probes.pix_adv import REPO
            txt_m = AutoModel.from_pretrained(REPO).text_model.eval().requires_grad_(False)
            txt_tok = AutoTokenizer.from_pretrained(REPO)

            @lru_cache(4096)
            def title_vec(title):  # no_grad, not inference_mode: c_f's backward saves this vector
                with torch.no_grad():
                    b = txt_tok([title], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                    return F.normalize(txt_m(**b).pooler_output.float(), dim=-1)[0].cuda()

            def sig_vec(nat, grad):  # SigLIP2's image embedding of a (3, h, w) native drawing, as emb_image stores it
                with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
                    return F.normalize(sig.m(pixel_values=sig.prep(nat.permute(1, 2, 0))).pooler_output.float(), dim=-1)[0]
    elif ADT:
        from transformers import Dinov2Model
        dino = Dinov2Model.from_pretrained("facebook/dinov2-small").cuda().eval().requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
        # StyleGAN-T's heads, one per tapped block; the backbone is a closure, so it is not saved
        disc = torch.nn.ModuleList(torch.nn.Sequential(
            sn(torch.nn.Conv1d(384, 128, 1)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 128, 9, padding=4)), torch.nn.LeakyReLU(0.2),
            sn(torch.nn.Conv1d(128, 1, 1))) for _ in DINO_LAYERS).cuda()
        if DRL:
            head = {k: v.cuda() for k, v in torch.load(DRL).items()}
    dlora = []
    if BBC:
        model = inject_adapter_in_model(LoraConfig(r=RANK, lora_alpha=RANK, target_modules=TARGETS), model, adapter_name="d")
        lyr = [m for m in model.modules() if hasattr(m, "lora_A")]
        for m in lyr:  # both always active, each switched by its scaling; injecting "d" froze "default"
            m._active_adapter = ["default", "d"]
        dlora = [p for n, p in model.named_parameters() if "lora_" in n and ".d." in n]
        for p in lora + dlora:
            p.requires_grad_(True)
        for p in dlora:
            p.data = p.data.float()
        hid = model.y_pos_embedding.shape[-1]
        disc = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.RMSNorm(hid), sn(torch.nn.Linear(hid, 1)))
                                   for _ in BBC_TAPS).cuda()
    d_opt = (torch.optim.Adam(list(disc.parameters()) + dlora, lr=BBC_DLR, betas=(0, 0.95)) if BBC
             else torch.optim.Adam([{"params": [p for k, p in disc.named_parameters() if not k.startswith(("pix.m.", "full.m."))]},
                                    {"params": [p for k, p in disc.named_parameters() if k.startswith(("pix.m.", "full.m."))],
                                     "lr": PIX_LR}], lr=D_LR, betas=(0.5, 0.999)))

    def use(g, d):
        """Which adapters the next forward runs. Full checkpointing recomputes a forward during its
        backward under whatever is set then, so no backward may span a switch."""
        for m in lyr:
            m.scaling["default"], m.scaling["d"] = g, d

    if BBC:
        use(1.0, 0.0)

    def bbc(x, y, g):
        """(1, 3, H, W) model-space [-1, 1] -> per-token logits of the critic's pass at a random t."""
        td = 0.05 + 0.45 * torch.rand(1, generator=g, device="cuda")
        xt = (1 - td) * x + td * torch.randn(x.shape, generator=g, device="cuda")
        for c in pos:
            c.clear()
        use(0.0, 1.0)
        with torch.autocast("cuda", torch.bfloat16):
            f = model(xt, td * 1000, y[None].cuda(), y_mask=torch.ones(1, len(y), dtype=torch.long, device="cuda"),
                      capture=BBC_TAPS).features
        return torch.cat([h(f[i].float()).flatten(1) for h, i in zip(disc, BBC_TAPS)], 1)

    def judge(nat):
        """(1, 3, h, w) native [-1, 1] -> per-token logits. Integer NEAREST up past 224, then
        DINO's own bilinear finish: the encoder reads best what it trained on (§ 14eo)."""
        k = -(-224 // max(nat.shape[-2:]))
        im = F.interpolate(F.interpolate(nat, scale_factor=k, mode="nearest"), size=(224, 224),
                           mode="bilinear", antialias=True)
        with torch.autocast("cuda", torch.bfloat16):
            hs = dino(pixel_values=((im + 1) / 2 - mean) / std, output_hidden_states=True).hidden_states
            if DRL:  # log-odds real, on dino_c2st.feats' pooling
                return -(torch.cat([hs[i][:, 1:].float().mean(1) for i in DINO_LAYERS], 1) @ head["w"] + head["b"])[:, None]
            return torch.cat([h(hs[i][:, 1:].transpose(1, 2)).flatten(1) for h, i in zip(disc, DINO_LAYERS)], 1).float()

    def sig_logit(nats, grad, pooled=False):
        """[(3, h, w) native [-1, 1]] -> (b,) logits, positive = real: the heads' token-mean per tapped layer, summed.
        grad=False keeps the backbone out of the graph (critic steps); the heads always train. pooled=True also returns
        the same forward's (b, 1152) pooled vector, which W_MAT's critic reads."""
        px = torch.cat([sig.prep(n.permute(1, 2, 0)) for n in nats])
        with torch.autocast("cuda", torch.bfloat16), torch.set_grad_enabled(grad):
            o = sig.m(pixel_values=px, output_hidden_states=True)
        with torch.autocast("cuda", torch.bfloat16):
            ls = sum(h(o.hidden_states[i].transpose(1, 2)).float().mean((1, 2)) for h, i in zip(disc["sig"], SIG_LAYERS))
        return (ls, o.pooler_output.float()) if pooled else ls

    def pix_crops(nats, rng, n):
        """n random DUO_CROP native crops per image, each turned and flipped in-medium: (len(nats) * n, 3, c, c)."""
        out = []
        for nat in nats:
            c = min(DUO_CROP, *nat.shape[1:])
            for _ in range(n):
                y0, x0 = rng.integers(nat.shape[1] - c + 1), rng.integers(nat.shape[2] - c + 1)
                q = torch.rot90(nat[:, y0:y0 + c, x0:x0 + c], int(rng.integers(4)), (1, 2))
                out.append(q.flip(2) if rng.random() < 0.5 else q)
        return out

    def pix_logit(crops):
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([disc["pix"](q[None]) for q in crops]).float()[:, 0] if len({q.shape for q in crops}) > 1 \
                else disc["pix"](torch.stack(crops)).float()[:, 0]

    def full_logit(nats, rng):
        """One forward per image (the shapes differ), each flipped at random; no rot90: a scene on its side is not one
        the reals have."""
        with torch.autocast("cuda", torch.bfloat16):
            return torch.cat([disc["full"]((n.flip(2) if rng.random() < 0.5 else n)[None]) for n in nats]).float()[:, 0]

    def col_logit(nats):
        from probes.pixeldit_duo import col_hist, lum_hist
        return disc["col"](torch.stack([torch.cat([col_hist(n), lum_hist(n)]) for n in nats]))[:, 0]

    def orphans(nat):
        """Share of pixels unlike all four neighbours on exact colours (vlm_draw.stats' orphan): speckle, measured."""
        a = F.pad(nat, (1, 1, 1, 1), mode="replicate")
        d = lambda b: (b - nat).abs().amax(1) > 1e-3  # noqa: E731
        return float((d(a[..., :-2, 1:-1]) & d(a[..., 2:, 1:-1]) & d(a[..., 1:-1, :-2]) & d(a[..., 1:-1, 2:])).float().mean())

    def duo_n(name):
        a = duo_acc[name]
        return 0 if a > DUO_ACC[1] else 2 * DUO_DSTEPS if a < DUO_ACC[0] else DUO_DSTEPS

    def duo_gate(name):
        return min(max((duo_acc[name] - 0.5) / (DUO_ACC[0] - 0.5), 0.0), 1.0)

    def real_nat(i):
        """Training row i as the critics see it: native, snapped as the rollout's fakes are (NCOL_CAP), cached."""
        a = snapped.get(i, np.ascontiguousarray(tr[i][1][..., :3]))
        x = torch.from_numpy(a).cuda().permute(2, 0, 1).float() / 127.5 - 1
        if i not in snapped and len(np.unique(a.reshape(-1, 3), axis=0)) > NCOL_CAP:
            # uint8, and only the 38% that change: a float copy of every row drawn over a run is ~30 GB of host RAM
            x = ((snap(x[None], NCOL_CAP)[0] + 1) * 127.5).round().clamp(0, 255)
            snapped[i] = x.byte().permute(1, 2, 0).cpu().numpy()
            x = x / 127.5 - 1
        return x

    def duo_d(fake, rng, tv=None):
        """Each critic's own number of steps (duo_n) on the newest fake plus replay against random training reals, R1
        on the pixel reals. The controller reads the first pass on the newest fake and fresh reals only: the replay's
        fakes were trained on before, and accuracy on them reads memory, not whether the critic catches today's G.
        tv: the newest fake's caption vector (W_MAT), kept beside it in the replay."""
        replay.append(fake[0].detach().cpu())
        del replay[:-DUO_REPLAY]
        if W_MAT:
            replay_t.append(tv)
            del replay_t[:-DUO_REPLAY]
        n = {k: duo_n(k) for k in duo_acc}
        out = {f"n_{k}": v for k, v in n.items()}
        for j in range(max(1, *n.values())):
            old = rng.choice(len(replay) - 1, min(len(replay) - 1, DUO_B - 1), replace=False)  # not the newest twice
            fs = [fake[0].detach()] + [replay[i].cuda() for i in old]
            if W_MAT:  # reals from the chunk, whose captions are encoded: a random subset of tr all the same
                ri = rng.choice(len(idx), len(fs), replace=False)
                rs = [real_nat(idx[k]) for k in ri]
            else:
                rs = [real_nat(i) for i in rng.choice(len(tr), len(fs), replace=False)]
            terms = []
            d_opt.zero_grad(set_to_none=True)
            if j < n["pix"] or j == 0:
                # in chunks, each backward on its own: ResNet-18 at 4x is 1.55 GB per 32 crops under R1's double
                # backward, and the step's 64 at once OOMed nearly every step of a card DUO already ran at 11.8 GB
                cf, cr = pix_crops(fs, rng, 4), pix_crops(rs, rng, 4)  # in order: the newest fake's crops come first
                lf, lr_ = [], []
                for s in range(0, len(cf), PIX_CHUNK):
                    qf, qr = cf[s:s + PIX_CHUNK], [q.detach().requires_grad_(j < n["pix"]) for q in cr[s:s + PIX_CHUNK]]
                    a_f, a_r = pix_logit(qf), pix_logit(qr)
                    lf.append(a_f.detach())
                    lr_.append(a_r.detach())
                    if j < n["pix"]:
                        r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)
                        (len(qf) / len(cf) * (F.softplus(-a_r).mean() + F.softplus(a_f).mean()
                                              + R1_PIX / 2 * sum(g.pow(2).sum() for g in r1) / len(qr))).backward()
                if j == 0:
                    lp_f, lp_r = torch.cat(lf), torch.cat(lr_)
                    a = float(((lp_r > 0).float().mean() + (lp_f[:4] < 0).float().mean()) / 2)
                    duo_acc["pix"] = 0.95 * duo_acc["pix"] + 0.05 * a
            if W_FULL and (j < n["full"] or j == 0):
                lf, lr_ = [], []
                for f_, r_ in zip(fs, rs):  # a pair at a time, its graph freed before the next
                    qr = r_.detach().requires_grad_(j < n["full"])
                    a_f, a_r = full_logit([f_], rng), full_logit([qr], rng)
                    lf.append(a_f.detach())
                    lr_.append(a_r.detach())
                    if j < n["full"]:
                        r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)[0]
                        ((F.softplus(-a_r).mean() + F.softplus(a_f).mean() + R1_PIX / 2 * r1.pow(2).sum()) / len(fs)).backward()
                if j == 0:
                    lq_f, lq_r = torch.cat(lf), torch.cat(lr_)
                    duo_acc["full"] = 0.95 * duo_acc["full"] + 0.05 * float(((lq_r > 0).float().mean() + (lq_f[:1] < 0).float().mean()) / 2)
            if W_COL and (j < n["col"] or j == 0):
                lc_f, lc_r = col_logit(fs), col_logit(rs)
                if j == 0:
                    duo_acc["col"] = 0.95 * duo_acc["col"] + 0.05 * float(((lc_r > 0).float().mean() + (lc_f[:1] < 0).float().mean()) / 2)
                if j < n["col"]:
                    terms.append(F.softplus(-lc_r).mean() + F.softplus(lc_f).mean())
            if j < n["sig"] or j == 0 or (W_MAT and j < n["mat"]):
                (ls_f, p_f), (ls_r, p_r) = sig_logit(fs, False, True), sig_logit(rs, False, True)
                if j == 0:  # 1 fresh fake a step, so a slower EMA than a batch reading would need
                    a = float(((ls_r > 0).float().mean() + (ls_f[:1] < 0).float().mean()) / 2)
                    duo_acc["sig"] = 0.95 * duo_acc["sig"] + 0.05 * a
                if j < n["sig"]:
                    terms.append(F.softplus(-ls_r).mean() + F.softplus(ls_f).mean())
                if W_MAT:
                    tf = torch.stack([tv] + [replay_t[i] for i in old])
                    lm_f = mat_logit(p_f, tf, tpool[rng.integers(len(idx), size=len(fs))])
                    lm_r = mat_logit(p_r, tpool[ri], tpool[rng.integers(len(idx), size=len(rs))])
                    if j == 0:
                        a = float(((lm_r > 0).float().mean() + (lm_f[:1] < 0).float().mean()) / 2)
                        duo_acc["mat"] = 0.95 * duo_acc["mat"] + 0.05 * a
                        out["mat_r"] = float((lm_r > 0).float().mean())  # reals beating a wrong caption: is it reading t
                    if j < n["mat"]:
                        m_opt.zero_grad(set_to_none=True)
                        (F.softplus(-lm_r).mean() + F.softplus(lm_f).mean()).backward()
                        m_opt.step()
            if terms:
                sum(terms).backward()
            if terms or j < n["pix"] or (W_FULL and j < n["full"]):
                d_opt.step()
        torch.cuda.empty_cache()  # the critic step's cached blocks go back before the next rollout needs them
        out.update({f"acc_{k}": v for k, v in duo_acc.items()})
        # EMAs: one image's orphan share is noise (the reals' p10/50/90 are 0.004/0.034/0.19)
        o = state.setdefault("duo_orph", {"f": None, "r": None})
        for k, v in (("f", orphans(fake.detach())), ("r", float(np.mean([orphans(r[None]) for r in rs])))):
            o[k] = v if o[k] is None else 0.98 * o[k] + 0.02 * v
        out["orph_f"], out["orph_r"] = o["f"], o["r"]
        return out

    def snap(nat, n):
        """Straight-through k-means palette: the critic sees exact colours, the gradient the soft ones."""
        lab = oklab(nat.detach().permute(0, 2, 3, 1))
        hard = from_oklab(nearest(lab.reshape(1, -1, 3), kmeans(lab.reshape(1, -1, 3), n))).reshape(lab.shape)
        return nat + (hard.permute(0, 3, 1, 2) - nat).detach()

    def rollout(x, y, g, grad, yn=None):
        """ADT's path: the sampler's own shifted grid from a start t_s on it, Euler, with ADT_K
        random steps keeping their gradient (x' = x + (t - s) v(sg(x))): the network's input is
        stopped, so each kept step's pull on the output is (t - s) and nothing compounds (DRTune's
        grows). A 3-step rollout would hand the critic blur the 50-step sampler never draws."""
        from iris3b.flow.solver import FlowDPMSolver
        grid = FlowDPMSolver.time_grid(ADT_STEPS, SHIFT)
        lo = int(np.searchsorted(-np.array(grid), -T_S_LO))  # the first grid point at or below T_S_LO
        i0 = int(torch.randint(lo + 1, (1,), generator=g, device="cuda"))
        grid = grid[i0:]
        ts = grid[0]
        z = (1 - ts) * x + ts * torch.randn(x.shape, generator=g, device="cuda")
        keep = set(torch.randperm(len(grid) - 1, generator=g, device="cuda")[:ADT_K].tolist()) if grad else set()
        for j, (s, t) in enumerate(zip(grid[:-1], grid[1:])):
            with torch.set_grad_enabled(j in keep):
                tt = torch.full((1,), s, device="cuda")
                v = forward(z.detach(), tt, y).float()
                if ADT_CFG:
                    # the null and style-less rows carry no gradient: with all three on the graph, 12 of ~180 steps
                    # in hour 9 ran out of memory, every one a scene of 74k px or more, where hours 5-8 lost none.
                    # The kept pull is the caption row's; its size is moot, as each term is renormalised (lam)
                    with torch.no_grad():
                        u = forward(z.detach(), tt, ny).float()
                        n = forward(z.detach(), tt, yn).float() if ADT_STYLE else None
                    if ADT_STYLE:
                        v = u + ADT_CFG * (n - u) + ADT_STYLE * (v - n)
                    else:
                        v = u + ADT_CFG * (v - u)
            z = z + (t - s) * v  # outside: a sum taken under no_grad cut every earlier kept step (60% of steps got 0)
        return F.avg_pool2d(z.clamp(-1, 1), K), ts

    def rollout_deploy(x, y, g, grad, yn, cap, pal=None):
        """ADT_DEPLOY's fake: (finished native image, its pre-palette x0 at the last call), each (1, 3, h, w).
        pal: PAL_HEAD's (1, PAL_SLOTS, 3) palette in [-1, 1], drawn in from T_FIT in place of the fitted one."""
        from probes import iris_palsample as ps
        keep = set(torch.randperm(ps.SAMPLE_STEPS, generator=g, device="cuda")[:ADT_K].tolist()) if grad else set()
        call = [0]

        def fn(z, tm, _):  # deploy's fn: one row at t = 1 (the solver's guidance is off there), else both rows the mix
            z, t = z[:1].detach(), tm[:1] / 1000
            with torch.set_grad_enabled(call[0] in keep):
                c = forward(z, t, y).float()
                if len(tm) > 1:
                    with torch.no_grad():
                        u, n = forward(z, t, ny).float(), forward(z, t, yn).float()
                    c = u + ps.CFG * (n - u) + ps.STYLE_CFG * (c - n)
            call[0] += 1
            return c if len(tm) == 1 else torch.cat([c, c])

        n = ps.budget(cap)
        sol = ps.make_solver(fn, "pal", n=n) if pal is None else ps.make_solver(fn, "given", pal, n=n)
        dummy = torch.zeros(1, 1, device="cuda")  # fn reads its own rows; the solver only stacks these
        with torch.autocast("cuda", torch.bfloat16):  # deploy samples under autocast, palette fit included
            nat = F.avg_pool2d(sol.rollout(torch.randn(x.shape, generator=g, device="cuda"), dummy, dummy,
                                           ps.SAMPLE_STEPS, ps.SHIFT).float(), K)
        with torch.no_grad():
            u8 = ((nat[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            hold = ps.DITHER_HOLD == "all" or ps.DITHER_HOLD == "1" and "dither" in cap.lower()
            fin = torch.from_numpy(ps.finish(u8, hold)).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
        return nat + (fin - nat).detach(), sol.soft.float()

    def edges(nat, hard=False, win=8):
        """Per-window share of 4-neighbour pairs more than SOFT apart in Oklab; soft is
        differentiable. Its mean is the edge share."""
        lab = oklab(nat[0].permute(1, 2, 0), eps=1e-5)
        dy, dx = (lab[1:] - lab[:-1]).norm(dim=-1), (lab[:, 1:] - lab[:, :-1]).norm(dim=-1)
        f = (lambda d: (d > SOFT).float()) if hard else (lambda d: torch.sigmoid((d - SOFT) / EDGE_TAU))
        e = (f(dy)[:, :-1] + f(dx)[:-1]) / 2
        return F.avg_pool2d(e[None, None], win, ceil_mode=True)[0, 0]

    def exceed(nat, hard=False):
        """Share of 4-neighbour Oklab steps over each STEP_BINS edge; soft is differentiable."""
        lab = oklab(nat[0].permute(1, 2, 0), eps=1e-5)
        d = torch.cat([(lab[1:] - lab[:-1]).norm(dim=-1).flatten(), (lab[:, 1:] - lab[:, :-1]).norm(dim=-1).flatten()])
        b = torch.tensor(STEP_BINS, device=d.device)
        return ((d[:, None] > b).float() if hard else torch.sigmoid((d[:, None] - b) / EDGE_TAU)).mean(0)

    def detail_gap(nat, real):
        if DETAIL == "share":
            return (edges(nat).mean() - edges(real, True).mean()) ** 2
        return sum(F.mse_loss(edges(F.avg_pool2d(nat, s)), edges(F.avg_pool2d(real, s), True)) for s in (1, 2)) / 2

    def critic(z, t):
        return disc(z + (D_NOISE[0] + D_NOISE[1] * t) * torch.randn_like(z))

    def flow_loss(v, target):
        if GRIDLOSS:  # the mean over native cells of the pooled residual is the on-grid part of the plain mean
            return F.mse_loss(F.avg_pool2d(v, K), F.avg_pool2d(target, K))
        return F.mse_loss(v, target)

    def up(a):
        x = torch.from_numpy(a).cuda().permute(2, 0, 1).float() / 127.5 - 1
        return x.repeat_interleave(K, 1).repeat_interleave(K, 2)[None]

    # PixelEmbedder caches a full-resolution sincos table per (H, W) and never
    # drops one: at variable native sizes that is a new 10-36 MB table on most
    # steps, and it OOM'd the card at step ~1,150 with 0.9 GB fragmented. One
    # table rebuilt per step costs nothing against a 0.5 s step.
    pos = [m._pos_cache for m in model.modules() if hasattr(m, "_pos_cache")]

    def forward(x, t, y):
        for c in pos:
            c.clear()
        ym = torch.ones(1, len(y), dtype=torch.long, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            if REFS:
                return iris_refs.forward(model, x, t * 1000, y[None].cuda(), ym, cur)
            return model(x, t * 1000, y[None].cuda(), y_mask=ym).x

    def swap():
        for p, e in zip(lora, ema):
            tmp = p.data.clone()
            p.data.copy_(e)
            e.copy_(tmp)

    def save(name):
        # "lora" is the EMA, so every reader of a checkpoint samples the average; the raw
        # weights ride along for the optimizer to resume on
        torch.save({"lora": dict(zip(names, (e.clone() for e in ema))),
                    "lora_raw": {n: p.detach() for n, p in zip(names, lora)},
                    "opt": opt.state_dict(), "state": state,
                    "disc": disc.state_dict(), "d_opt": d_opt.state_dict(),
                    "dlora": [p.detach() for p in dlora],
                    **({"mat": mat.state_dict(), "m_opt": m_opt.state_dict()} if W_MAT else {}),
                    **({"palhead": palhead.state_dict(), "p_opt": p_opt.state_dict()} if PAL_HEAD else {})}, f"{OUT}/{name}")

    def evaluate():
        from pad.gen import evaluate as ge

        def fwd(xt, t, y, j):
            if REFS:
                show(ev[j][0], REFS)
            return forward(xt, t, y)
        _, m = ge.evaluate(model, lora, ema, ev, ev_y, K, forward=fwd, loss=flow_loss, gap_t=GAP_T, eval_t=EVAL_T)
        if pulls:
            swap()
            model.eval()
            m["pull"] = ge.pull(lambda xt, t, y: xt - t * forward(xt, torch.full((1,), t, device="cuda"), y).float(),
                                pulls, K)
            model.train()
            swap()
        print(f"eval step {state['step']} {state['train_s']:.0f}s held-out flow loss {m}", flush=True)
        # under the x0 losses the flow loss is expected to rise a little and is no
        # longer the target; the detail gap is, since it is what MSE alone could not move
        score = abs(m["edge_gap"]) if EDGE or ADV else float(np.mean([m[str(t)] for t in EVAL_T]))
        return score, m

    model.cuda()
    if os.environ.get("OPT8") == "1":
        # rank 128 OOMed at MAX_SIDE 512 and again at 384 (100 skipped steps by step 1846): its 212M fp32 adapter
        # with fp32 Adam and EMA is 3.4 GB more than rank 64's; 8-bit moments take 1.3 GB of that back
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(lora, lr=LR)
    else:
        opt = torch.optim.AdamW(lora, lr=LR)
    resumed_ema = ck is not None and "lora_raw" in ck
    # on the host: 0.42 GB of card the rollout needs more (DUO skipped 8% of steps, all big scenes, at 11.8 GB), for a
    # host update every 4th step (below)
    ema = [(ck["lora"][n] if resumed_ema else p.detach()).float().clone().cpu() for n, p in zip(names, lora)]
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        if "disc" in ck and disc.state_dict().keys() == ck["disc"].keys():
            disc.load_state_dict(ck["disc"])
            try:
                d_opt.load_state_dict(ck["d_opt"])
            except ValueError:  # a checkpoint from before the pixel critic got its own LR group: fresh moments
                print("critic optimiser regrouped since this checkpoint: fresh moments", flush=True)
        elif "disc" in ck and set(ck["disc"]) < set(disc.state_dict()):  # new critics beside the old: fresh moments
            disc.load_state_dict(ck["disc"], strict=False)
            print("new critics:", sorted({k.split(".")[0] for k in disc.state_dict() if k not in ck["disc"]}), flush=True)
        elif "disc" in ck:  # PIX_NET changed under a resume: keep the SigLIP heads, the new pixel critic starts fresh
            disc.load_state_dict({k: v for k, v in ck["disc"].items() if not k.startswith("pix.")}, strict=False)
            if DUO:
                state["duo_acc"]["pix"] = 0.5
            for p, q in zip(dlora, ck.get("dlora", [])):
                p.data.copy_(q)
        if W_MAT and "mat" in ck:
            mat.load_state_dict(ck["mat"])
            m_opt.load_state_dict(ck["m_opt"])
        elif W_MAT:  # a fresh matching critic reopens at chance, whatever an earlier run's reading was
            duo_acc["mat"] = 0.5
        if PAL_HEAD and "palhead" in ck:
            palhead.load_state_dict(ck["palhead"])
            p_opt.load_state_dict(ck["p_opt"])
    del ck
    if state["step"] == 0 or PULL:
        state["evals"].append((state["step"], evaluate()[1]))
    if LADDER:
        return
    model.train()
    last_ck, t_log = state["train_s"], time.time()
    d_acc, bad = 0.5, 0
    while state["train_s"] < TRAIN_S:
        # one shuffle per pass, seeded by the pass, so a resume rebuilds the order
        epoch, at = divmod(state["pos"], len(tr))
        order = np.random.default_rng(epoch).permutation(len(tr))
        idx = order[at:at + CHUNK]
        # a chunk's text states are (L, 12, 2560) bf16 per caption, 4,096 captions under DDO: held across the next
        # encode, two chunks plus the model parked on the host passed the job's 48 GB at step 2,048 (scene DDO r1, r2)
        ys = fys = y = nys = None
        model.cpu()
        torch.cuda.empty_cache()
        fidx = [(state["pos"] + j) % len(fakes) for j in range(len(idx))] if DDO or BBC else []
        caps = [tr[i][2] for i in idx]
        if PLAN:
            prng = np.random.default_rng(state["pos"])
            caps = [c.replace("\n\n", f"\n\n{plans[tr[i][0]]}\n\n", 1) if tr[i][0] in plans and prng.random() < PLAN
                    else c for c, i in zip(caps, idx)]
        if PARTS:
            prng = np.random.default_rng(state["pos"])  # seeded by position, so a resume rebuilds the same captions
            caps = [compose(parts[tr[i][0]], prng) for i in idx]
        ys = encode(caps + [fakes[j][0] for j in fidx])
        # W_MAT's caption vectors: token- and layer-mean of the generator's own text states, 21 MB for a 2,048 chunk
        tpool = torch.stack([v.float().mean((0, 1)) for v in ys[:len(idx)]]).cuda() if W_MAT or PAL_HEAD else None
        if PAL_HEAD:  # the chunk's real palettes, Oklab x100 and pixel-weighted, for the head's anchor
            rpal = []
            for i in idx:
                u, cnt = np.unique(tr[i][1].reshape(-1, 3), axis=0, return_counts=True)
                rpal.append((oklab(torch.from_numpy(u).float().cuda() / 127.5 - 1) * 100,
                             torch.from_numpy(cnt / cnt.sum()).float().cuda()))
            if "palhead" not in state:  # fresh: the chunk's own k-means palette, biggest cluster first, in every row
                lab = torch.cat([c[torch.multinomial(w, 512, replacement=True)] for c, w in rpal[:256]]) / 100
                cen = kmeans(lab[None], ps.PAL_SLOTS)[0]
                cen = cen[torch.cdist(lab, cen).argmin(1).bincount(minlength=ps.PAL_SLOTS).argsort(descending=True)]
                with torch.no_grad():
                    palhead[-2].weight.mul_(0.01)
                    palhead[-2].bias.copy_(torch.atanh(from_oklab(cen).clamp(-0.99, 0.99)).reshape(-1))
                state["palhead"] = 1
        fys = ys[len(idx):]
        if ADT_STYLE or ADT_DEPLOY:
            nys = encode([c.rsplit("\n\n", 1)[0] for c in caps])
        model.cuda()
        for n_in, (i, y) in enumerate(zip(idx, ys)):
            t0 = time.time()
            rng = np.random.default_rng(10**7 + state["step"])
            turns = int(rng.integers(4)) if ROT and tr[i][1].shape[0] == tr[i][1].shape[1] else 0
            a = np.rot90(tr[i][1], turns)
            if rng.random() < 0.5:  # flips and right angles only (a non-square turns 180 or not at all)
                a = a[:, ::-1]
            a = np.ascontiguousarray(a)
            x = up(a)
            if REFS:  # k = 0 keeps the text-only path, which serves prompts with nothing above the threshold
                show(tr[i][0], int(rng.integers(REFS + 1)), rng)
            g = torch.Generator("cuda").manual_seed(state["step"])
            mu = T_MU + T_MU_SLOPE * math.log2(math.sqrt(x.shape[2] * x.shape[3]) / 256)
            t = torch.sigmoid(torch.randn(1, generator=g, device="cuda") + mu)
            eps = torch.randn(x.shape, generator=g, device="cuda")
            xt = (1 - t) * x + t * eps
            try:
                v = forward(xt, t, ny if rng.random() < DROP else y)
                loss = flow_loss(v.float(), eps - x)
                extra = {}
                hg = None  # PAL_HEAD: the critics' lam-weighted pull on the head, when this step has critic terms
                if DDO:
                    fx = up(fakes[fidx[n_in]][1])
                    feps = torch.randn(fx.shape, generator=g, device="cuda")
                    fxt = (1 - t) * fx + t * feps
                    fv = forward(fxt, t, fys[n_in])
                    err, ferr = loss, F.mse_loss(fv.float(), feps - fx)
                    with torch.no_grad():
                        for p, n in zip(lora, names):  # the frozen copy's errors on the same x_t and noise
                            p.data, ref[n] = ref[n], p.data
                        r_err = F.mse_loss(forward(xt, t, y).float(), eps - x)
                        r_ferr = F.mse_loss(forward(fxt, t, fys[n_in]).float(), feps - fx)
                        for p, n in zip(lora, names):
                            p.data, ref[n] = ref[n], p.data
                    d_r, d_f = (r_err - err) / DDO_TAU, (r_ferr - ferr) / DDO_TAU
                    loss = F.softplus(-d_r) + DDO_ALPHA * F.softplus(d_f)
                    extra.update(d_real=float(d_r), d_fake=float(d_f))
                adv, advs = None, {}
                if ADT:
                    gen = state["step"] % ADT_G == 0 and (DRL or state.get("d_steps", 0) >= ADT_DWARM)
                    if ADT_DEPLOY:
                        pal = None
                        if PAL_HEAD:
                            with torch.set_grad_enabled(gen):
                                pal = torch.tanh(palhead(tpool[n_in][None]))
                        (fake, raw), ts = rollout_deploy(x, y, g, gen, nys[n_in], caps[n_in], pal), 1.0
                        pal = None
                    else:
                        fake, ts = rollout(x, y, g, gen, nys[n_in] if ADT_STYLE else None)
                        ncol = int(np.clip(len(np.unique(a.reshape(-1, 3), axis=0)), 4, NCOL_CAP if DUO else 32))
                        raw, fake = fake, snap(fake, ncol)
                    if gen and DUO and W_PAL:
                        term = ((raw - fake.detach()) ** 2).mean()  # fake's value is the hard palette image
                        advs["pal"] = (W_PAL, term)
                        extra["res_pal"] = float(term)
                    if gen and DUO and W_ORPH:
                        term = orphan_excess(raw, fake.detach(), real_nat(i)[None])
                        if term is not None:
                            advs["orph"] = (W_ORPH, term)
                            extra["res_orph"] = float(term.detach())
                    if gen and DUO and W_NEAR:
                        term = near_excess(raw, fake.detach(), real_nat(i)[None])
                        if term is not None:
                            advs["near"] = (W_NEAR, term)
                            extra["res_near"] = float(term.detach())
                    if gen and DUO and W_TXT:
                        tv = title_vec(caps[n_in].split("\n\n")[0])
                        with torch.no_grad():
                            c_r = float(sig_vec(real_nat(i), False) @ tv)
                        leaf = fake[0].detach().requires_grad_(True)
                        c_f = sig_vec(leaf, True) @ tv
                        extra["txt_gap"] = c_r - float(c_f)
                        if float(c_f) < c_r:  # the hinge: level with the real costs nothing
                            gx = torch.autograd.grad(-c_f, leaf)[0]
                            advs["txt"] = (W_TXT, (fake[0] * gx).sum())
                        leaf = gx = c_f = None
                    raw = None
                    if gen and DUO:  # non-saturating, so a critic that is sure still ranks
                        # each critic's gradient is taken on a detached leaf, so its graph is freed before the
                        # rollout's backward: with SigLIP's and the CNN's graphs alive through it, the first G step
                        # peaked at 11.71 GB and every one after it OOMed. (fake * gx).sum() has the term's gradient
                        leaf = fake[0].detach().requires_grad_(True)
                        mat_on = W_MAT and duo_gate("mat") > 0
                        nq = min(16, max(4, round(leaf.shape[1] * leaf.shape[2] / (4 * DUO_CROP ** 2)))) if PULL_CROPS else 4
                        for k, w, f in (("sig", W_SIG, lambda q: sig_logit([q], True, True)),
                                        ("pix", W_PIX, lambda q: (pix_logit(pix_crops([q], rng, nq)), None)),
                                        ("col", W_COL, lambda q: (col_logit([q]), None)),
                                        ("full", W_FULL, lambda q: (full_logit([q], rng), None))):
                            if k in ("col", "full") and not w:
                                continue
                            if duo_gate(k) > 0 or (k == "sig" and mat_on):
                                lg, pooled = f(leaf)
                                ks = [(k, w, lg)] if duo_gate(k) > 0 else []
                                if k == "sig" and mat_on:  # one SigLIP forward serves both, a backward each
                                    tw = tpool[int(rng.integers(len(idx)))]
                                    ks.append(("mat", W_MAT, mat_logit(pooled, tpool[n_in][None], tw[None])))
                                for m, (kk, ww, l) in enumerate(ks):
                                    term = F.softplus(-l).mean()
                                    gx = torch.autograd.grad(term, leaf, retain_graph=m < len(ks) - 1)[0]
                                    advs[kk] = (ww * duo_gate(kk), (fake[0] * gx).sum())
                                    extra[f"g_{kk}"] = float(term)
                        term = gx = leaf = lg = pooled = ks = None
                    elif gen:
                        adv = -judge(fake).mean()
                        extra["g_adv"] = float(adv)
                if STEP:
                    fake, ts = rollout(x, y, g, True)
                    real = F.avg_pool2d(x, K)
                    adv = sum(F.mse_loss(exceed(F.avg_pool2d(fake, s)), exceed(F.avg_pool2d(real, s), True)) for s in (1, 2))
                    extra.update(step=float(adv), ts=ts)
                if BBC:
                    gen = state.get("d_steps", 0) >= BBC_DWARM
                    fa = fakes[fidx[n_in]][1]
                    fx = up(fa)
                    ft = BBC_DT + (0.9 - BBC_DT) * torch.rand(1, generator=g, device="cuda")
                    feps = torch.randn(fx.shape, generator=g, device="cuda")
                    with torch.set_grad_enabled(gen):
                        fv = forward((1 - ft) * fx + ft * feps, ft, fys[n_in]).float()
                        fs = ft - BBC_DT
                        x0 = ((1 - ft) * fx + ft * feps - BBC_DT * fv - fs * feps) / (1 - fs)  # = fx if fv were exact
                        ncol = int(np.clip(len(np.unique(fa.reshape(-1, 3), axis=0)), 4, 32))
                        nat = snap(F.avg_pool2d(x0.clamp(-1, 1), K), ncol)  # the model's 4x4 cells, the fake's palette
                        fake = nat.repeat_interleave(K, 2).repeat_interleave(K, 3)
                    if gen:  # dD/dx under the critic's adapters, then a surrogate whose gradient is it, under G's
                        leaf = fake.detach().requires_grad_(True)
                        adv_v = ((bbc(leaf, fys[n_in], g) - 1) ** 2).mean()
                        gx = torch.autograd.grad(adv_v, leaf)[0]
                        use(1.0, 0.0)
                        adv = (fake * gx).sum()
                        extra["g_adv"] = float(adv_v)
                    fake = fake.detach()
                if (EDGE or ADV) and float(t) < T_LOW:
                    nat = F.avg_pool2d((xt - t * v.float()).clamp(-1, 1), K)
                    real = F.avg_pool2d(x, K)
                    terms = {}
                    if EDGE:
                        term = detail_gap(nat, real)
                        terms["edge"] = (EDGE / GAP0, term, (term + 1e-8).sqrt())
                    if ADV:
                        term = F.softplus(-critic(nat, t)).mean()
                        gate = min(max((d_acc - 0.5) / (D_FULL - 0.5), 0.0), 1.0) if state.get("d_steps", 0) >= D_WARM else 0.0
                        terms["adv"] = (ADV * gate, term, term)
                        extra["gate"] = gate
                    g_mse = torch.autograd.grad(loss, v, retain_graph=True)[0].norm()
                    for name, (w, term, norm_by) in terms.items():
                        g = torch.autograd.grad(norm_by, v, retain_graph=True)[0].norm()
                        lam = (w * g_mse / (g + 1e-8)).clamp(max=1e4).detach()
                        loss = loss + lam * term
                        extra[name] = float(term)
                if not torch.isfinite(loss):  # one bad step is skipped; a run of them is a broken run
                    bad += 1
                    assert bad < 20, f"20 non-finite losses by step {state['step']}"
                    state["step"] += 1
                    state["pos"] += 1
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if adv is not None:
                    advs["adv"] = (STEP or ADT_W, adv)
                if advs:  # VQGAN's adaptive weight, read on the LoRA: each term's w x MSE's gradient norm
                    gm = [p.grad.clone() for p in lora]
                    nm = torch.stack(torch._foreach_norm(gm)).norm()
                    # Owner, 2026-10-31: do the critics' pulls overlap, or compete with each other and with MSE? The
                    # adaptive weight fixes each term's norm, so only the directions decide which tell the LoRA
                    # can close first; cos_ps / cos_sm / cos_pm are those directions on the LoRA's gradient.
                    # bf16 and every 4th step: the LoRA is 106M parameters, so one fp32 copy is 423 MB at the peak
                    # (counted in G steps: they fall on one step residue mod 4, so state["step"] % 4 could read none)
                    state["g_n"] = state.get("g_n", 0) + 1
                    seen = {"m": [g.to(torch.bfloat16) for g in gm]} if state["g_n"] % 4 == 0 else None
                    if PAL_HEAD:
                        palhead.zero_grad(set_to_none=True)
                        hg = [torch.zeros_like(q) for q in palhead.parameters()]
                    for j, (name, (w, term)) in enumerate(advs.items()):
                        opt.zero_grad(set_to_none=False)  # adapters the rollout's kept steps never reach stay zero, not None
                        term.backward(retain_graph=j < len(advs) - 1)  # DUO's two terms share the rollout's graph
                        gn = torch.stack(torch._foreach_norm([p.grad for p in lora])).norm()
                        lam = w * nm / (gn + 1e-12)
                        if seen is not None and name in ("sig", "pix"):
                            for o, og in seen.items():
                                dot = sum(torch.vdot(p.grad.flatten().float(), q.flatten().float()) for p, q in zip(lora, og))
                                on = torch.stack(torch._foreach_norm(og)).norm()
                                extra[f"cos_{name[0]}{o}"] = float(dot / (gn * on + 1e-12))
                            if name == "sig":
                                seen["s"] = [p.grad.to(torch.bfloat16) for p in lora]
                        torch._foreach_add_(gm, [p.grad for p in lora], alpha=float(lam))
                        if PAL_HEAD:
                            for h_, q in zip(hg, palhead.parameters()):
                                if q.grad is not None:
                                    h_.add_(q.grad, alpha=float(lam))
                            palhead.zero_grad(set_to_none=True)
                        extra["lam" if name == "adv" else f"lam_{name}"] = float(lam)
                    seen = None
                    for p, m in zip(lora, gm):
                        p.grad.copy_(m)
                if state["train_s"] > DECAY_FROM:
                    u = min(1.0, (state["train_s"] - DECAY_FROM) / max(1.0, TRAIN_S - DECAY_FROM))
                    for gp in opt.param_groups:
                        gp["lr"] = LR_END + (LR - LR_END) * 0.5 * (1 + math.cos(math.pi * u))
                opt.step()
                if PAL_HEAD:  # anchor on 32 of the chunk's captions, then the critics' share from this step's rollout
                    palhead.zero_grad(set_to_none=True)
                    rows = rng.choice(len(idx), 32)
                    P = oklab(torch.tanh(palhead(tpool[rows])), 1e-6) * 100
                    aux = 0
                    for j, r in enumerate(rows):
                        c, w = rpal[r]
                        # cover only, over all the candidates: the drawing picks its n (ps.pick), so a candidate no
                        # image of this caption uses is spare, not foreign
                        aux = aux + (w * torch.cdist(c, P[j]).min(1).values).sum()
                    (PAL_AUX * aux / len(rows)).backward()
                    an = torch.stack([q.grad.norm() for q in palhead.parameters()]).norm()
                    if hg is not None:
                        hn = torch.stack([h_.norm() for h_ in hg]).norm()
                        extra["pal_adv_g"] = float(hn / (an + 1e-12))
                        for q, h_ in zip(palhead.parameters(), hg):
                            q.grad.add_(h_, alpha=float(PAL_ADV * an / (hn + 1e-12)))
                    p_opt.step()
                    extra["pal_aux"] = float(aux.detach()) / len(rows)
                    hg = P = aux = None
                if BBC:
                    d_opt.zero_grad(set_to_none=True)  # the surrogate's backward never reached it; be sure
                    lr_, lf = bbc(x, y, g), bbc(fake, fys[n_in], g)
                    d_loss = ((lr_ - 1) ** 2).mean() + ((lf + 1) ** 2).mean() + 1e-3 * (lr_.mean() ** 2 + lf.mean() ** 2)
                    d_loss.backward()
                    use(1.0, 0.0)
                    d_opt.step()
                    d_acc = 0.99 * d_acc + 0.01 * float(((lr_ > 0).float().mean() + (lf < 0).float().mean()) / 2)
                    state["d_steps"] = state.get("d_steps", 0) + 1
                    extra.update(d=float(d_loss.detach()), d_acc=d_acc, lr=float(lr_.mean()), lf=float(lf.mean()))
                if DUO:
                    extra.update(duo_d(fake, rng, tpool[n_in].clone() if W_MAT else None))
                    state["d_steps"] = state.get("d_steps", 0) + 1
                    extra["ts"] = ts
                elif ADT and not DRL:
                    lr_, lf = judge(F.avg_pool2d(x, K)), judge(fake.detach())
                    d_loss = F.relu(1 - lr_).mean() + F.relu(1 + lf).mean()
                    d_opt.zero_grad(set_to_none=True)
                    d_loss.backward()
                    d_opt.step()
                    d_acc = 0.99 * d_acc + 0.01 * float(((lr_ > 0).float().mean() + (lf < 0).float().mean()) / 2)
                    state["d_steps"] = state.get("d_steps", 0) + 1
                    extra.update(d=float(d_loss.detach()), d_acc=d_acc, ts=ts)
            except torch.OutOfMemoryError:  # ADT's 3 kept rollout steps run at 11.77 of the card's 11.86 GB; one fragmented
                opt.zero_grad(set_to_none=True)  # peak killed chain-ad at 5,268s and cost the 1,664s since its checkpoint
                if BBC:
                    use(1.0, 0.0)
                if ADT or BBC:
                    d_opt.zero_grad(set_to_none=True)
                # every name that can hold a graph or a LoRA-sized buffer: DUO's run left term and gm alive, and
                # after its first OOM all 100+ steps OOMed, small scenes included
                v = loss = fake = adv = advs = term = gm = nat = None
                torch.cuda.empty_cache()
                bad += 1
                # MAX_SKIP: a wider adapter (LORA_RANK 128) OOMs on ~2.5% of steps, the biggest scenes, and a run
                # that compares ranks would rather lose those than change its data
                assert bad < MAX_SKIP, f"{MAX_SKIP} skipped steps by step {state['step']}"
                print(f"step {state['step']} OOM at {a.shape[1]}x{a.shape[0]}, skipped", flush=True)
                state["step"] += 1
                state["pos"] += 1
                continue
            with torch.no_grad():
                if state["step"] % 4 == 0:  # 0.22 s a host update; every 4th at EMA^4 is the same window at 1%
                    torch._foreach_lerp_(ema, [p.detach().cpu() for p in lora], 1 - EMA ** 4)
            if extra.get("adv") is not None:  # the critic learns on the same x0, detached
                d_real, d_fake = critic(real, t), critic(nat.detach(), t)
                d_acc = 0.99 * d_acc + 0.01 * float(((d_real > 0).float().mean() + (d_fake < 0).float().mean()) / 2)
                if d_acc < D_MAX:
                    d_opt.zero_grad(set_to_none=True)
                    d_loss = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()
                    d_loss.backward()
                    d_opt.step()
                    state["d_steps"] = state.get("d_steps", 0) + 1
                    extra["d"] = float(d_loss)
                extra["d_acc"] = d_acc
            state["step"] += 1
            state["pos"] += 1
            state["train_s"] += time.time() - t0
            if time.time() - t_log > 60:
                print(f"step {state['step']} {state['train_s']:.0f}s loss {loss.item():.4f}"
                      + "".join(f" {k} {v:.4f}" for k, v in extra.items())
                      + f" {a.shape[1]}x{a.shape[0]} smi {util.smi()}"
                      # resident between steps / peak since the last line: DUO's bf16 skips went from 1 step in 30 to
                      # 1 in 4 over its second hour, small scenes included - a resident that grows, not a big scene
                      + f" mem {torch.cuda.memory_allocated() / 2**30:.2f}/{torch.cuda.max_memory_allocated() / 2**30:.2f}",
                      flush=True)
                torch.cuda.reset_peak_memory_stats()
                t_log = time.time()
            if state["train_s"] - last_ck >= EVAL_S:
                score, m = evaluate()
                state["evals"].append((state["step"], m))
                if score < state["best"]:
                    state["best"] = score
                    save("best.pt")
                save("last.pt")
                h = int(state["train_s"] // 3600)
                if h > int(last_ck // 3600):  # the EMA alone, hourly, so one long run benches at every length
                    torch.save({"lora": dict(zip(names, (e.clone() for e in ema))), "state": state}, f"{OUT}/s{h}h.pt")
                last_ck = state["train_s"]
            if state["train_s"] >= TRAIN_S:
                break
    save("last.pt")
    if state["train_s"] % 3600 < EVAL_S:  # duo3.sh's hourly runs stop on the hour, before the in-loop s{h}h.pt: hours
        # 11 and 12 were overwritten in last.pt and a bench regression at hour 12 had no hour to roll back to
        torch.save({"lora": dict(zip(names, (e.clone() for e in ema))), "state": state},
                   f"{OUT}/s{round(state['train_s'] / 3600)}h.pt")
    if DUO:  # the critics alone (45 MB) at each run's end - duo3.sh's hourly runs stop on the hour, before the s{h}h.pt
        # above - so duo_cycle.py can ask whether a later critic forgot an earlier tell
        torch.save({"disc": disc.state_dict(), "state": state, **({"mat": mat.state_dict()} if W_MAT else {})}, f"{OUT}/crit_{state['train_s'] / 3600:.1f}h.pt")
    evaluate()


if __name__ == "__main__":
    # the P-cores only: the host EMA lerp on torch's 20-thread pool was 0.784 s beside a CPU side job on cores 8-19,
    # against 0.018 s on 8 pinned threads, and the scene chunk beside palette_ar ran 0.92 steps/s against 2.2
    os.sched_setaffinity(0, range(8))
    import torch
    torch.set_num_threads(8)
    train()
