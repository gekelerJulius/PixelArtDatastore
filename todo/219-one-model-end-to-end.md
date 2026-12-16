# 219. One model, end to end: caption in, palette-index window out

Owner's decision (2026-12-10). The design is
[part 36](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/36-one-model-end-to-end.md).

**Resume here** (paused 2026-12-12 to move to Colab; [part
41](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/41-captions-and-the-carried-map.md) has the
numbers). Notebook: [`colab/one3.ipynb`](../colab/one3.ipynb); data on Drive under `PixelArtDatastore/` (rclone
remote `gdrive` on the home machine).

**Where it stands (2026-12-13, cloud session):** pyr9 to pyr13 ran at home but were never pushed; the home PC went
offline with them. The code and recipes here are rebuilt from that session's transcript: `accum`, `sparse` rows and
`held_sparse_ce` (pyr9), `texp` (pyr11), the detail branch (pyr12, `probes/palette/one3_grow.py` adds it to a
checkpoint), `tmix` (pyr13), `--fit` / `--grow`, and its test cut. torchao fp8 and `vast/` were not rebuilt (fp8 lost
to bf16 on the 4070). Home's own copies win once the PC is back: compare them with this branch before merging.
pyr13's weights are only at home; Drive has pyr8's last.pt (1440 train-min).

| run | change | DINO FD | held sparse / pix CE |
|---|---|---|---|
| pyr8 | | 28.4 (1896) | |
| pyr9 | batch 64, 40% rows t on [0.95, 1] | 28.82 (1920) | 0.4742 / 0.1640 |
| pyr11 | t ~ exp(46 t) | 27.44 (1950) | 0.4716 / 0.1689 |
| pyr12 | + detail branch, 16 x 4 | 28.43 (1980) | 0.4699 / 0.1717 |
| pyr13 | texp 15, tmix 0.1 | 27.99 (fork) | 0.4673 / 0.1695 (held read) |

The draws were still blobby, without pixel detail, at pyr13's fork.

1. **Resume pyr13 or rebuild it from pyr8**: with home's `scratchpad/one3_pyr13/last.pt`, resume it; without it, grow
   pyr8's last.pt (`one3_grow.py --old one3_pyr8.toml --recipe one3_pyr13.toml`) and fork under pyr13.
2. **The rest of the carry sweep** on the same weights: `s512` (`steps=512`), `s128t15` (`steps=128,ctemp=1.5`),
   `s128f` (`steps=128,carry=0,fresh=1`), `s128cf` (`steps=128,fresh=1`); then carry on / off every few hours.
3. **Captioner bake-off** (needs the image files, so home machine): florence2 large and base, Qwen3-VL-2B (vLLM),
   LFM2-VL-450M or SmolVLM2 on 512 held whole rows without florence2; img/s with the card, and the text to image lift
   (`probes/palette/v3_f2_reject.py`'s scoring). The winner captions the ~0.95M whole-image sources without one.
4. Caption following is lost below the plan: with the whole real plan given, follow top-5 stays .125 against the
   reals' .391 (part 41). Look at the palette and pixel stages first (what the caption says about colour).

* **Status quo** - Three models in a chain: the AR scene prior (palette, then 16 x 16 plan codes), A (links), B
  (colours). The deploy chain reads DINO 5.56 and caption top5 56% (part 35); on real inputs A + B read 3.72 and
  64%; the reals 94.5%. The hand-offs cost most of that: the prior's inputs 1.6 DINO, A's missing caption 26
  points, B's missing shares unmeasured (next1). Each stage trains on real inputs only. The chain trains on 146k of
  1.95M scenes.
* **Improvement** - One masked discrete-diffusion model over palette slots, plan cells and pixel pointers, with
  caption, size and taste as dropped conditions, links and plan codes as auxiliary heads, on the 1.95M scenes.
  Yardstick: G1, with palette and plan clamped to the real, at least mdm3's curve at equal train time; G2, caption
  only, under the deploy chain's 5.56 DINO with caption top5 over 56% (`chain_paired.py`, `subject_match.py
  --text`), stroke, struct and stat_gap no worse.
* **Code ready** - G1: `pad/gen/one.py` with `pad/gen/recipes/one_g1.toml` (41.9M, 64 px windows of s64b, palette
  and plan given), `tests/test_gen_one.py`. Data v3 and its model (part 37): `probes/palette/one_data.py` (building
  2026-12-10, about an hour on 12 cores) and `pad/gen/one3.py` with `one3_s.toml` (exact R, G, B palette and CLEAR
  pixels drawn; text a composed caption through SigLIP2's text tower on half the rows, the image vector on the
  rest), `tests/test_gen_one3.py`, with the store's side data from `probes/palette/v3_side.py` (captions, reject cut,
  group held; part 37 "What the store adds"), queued after G1 (`scratchpad/queue_one3b.sh`). Its in-run read has
  the caption-only draws (`cap_*`). To write: the plan group on v3.
* **Time** - G0 a day of CPU plus a few card-hours; the code about a day; G1 about 6 card-hours; G2 a multi-day
  run.

Steps ([part 37](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/37-the-basics-task-data-model-loss.md)
revises the task to whole images <= 128 px from the prompt, with a clear token, exact R, G, B palette tokens and
SigLIP2 image vectors as the text on every row):

1. **G0, data v3** (part 37): every gated lossless live image <= 128 px whole, up to 4 windows of 128 px from each
   larger scene; exact palette sorted by count, index map with a clear token, precomputed alpha-aware plan codes,
   the store's SigLIP2 vector, caption text vectors, taste; a new bench of 256 held whole images. Round-trip the
   reals exactly. `probes/palette/one_data.py` (s64c, the key-colour format) is the starting point, not the
   builder. Blocked 2026-12-10: the store's Postgres (17/main) has been down since the 12-06 reboot.
2. **The net and trainer**, with CPU checks on random weights (a clamp of palette and plan gives back the input
   groups; the pointer head scores only the window's slots).
3. **G1** on s64b: palette and plan clamped, against A's own curve at equal train time and A + B on real inputs
   (mdm3's FDs are on an older scale). Queued 2026-12-10 (`scratchpad/queue_g1.sh`, 6 train-hours, after next3).
   No from-scratch curve of A is on disk (hold1 started from a trained A; mdm3 kept no metrics), and A reached its
   numbers through long training plus manual fixes whenever it stalled (owner, 2026-12-10). So G1 is read on its
   own slope: trailing A after 6 hours is not a kill. If it stalls, it gets diagnosed and fixed as A did (LR,
   schedule, sampler), and a run still falling at 6 hours resumes from `last.pt`. Running: DINO 44.5 / 40.7 / 34.7
   at 30 / 60 / 120 train-min, lone pixels 0.33 / 0.21 / 0.17 (real 0.055); colour masses sit where the plan puts
   them from the first eval, with outlines from the second hour.
4. **G2** on the new set, caption only, read on the curve every 30 min of train time.
5. **G3**: on-policy fine-tuning with identity and realism rewards, guarded.

**On a stall of one3_pyr6** (no metric, loss, critic or sheet improving; [part
40](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/40-commitment-noise-and-the-coarse-code.md)).
First the expensive eval tier on `last.pt` (caption guidance 1.5-2, `--pixel`, `--hi`, 8 paired seeds), so the
stall is real. Then each as a fork of `last.pt`, in this order, read on held CE, plan_agree, cap DINO and the sheet:

1. **Residual 1 x 1 code.** A second 1 x 1 code from 32-64 centres fitted on the residual after the first centre;
   the first choice stays easy, the image gets 10-11 bits before any split. Same at 2 x 2 if it pays. Needs new
   centres (CPU), the codes re-derived in `one3.pyramid` and a re-taper-style warm start; about a day. Probe
   (part 40): code 2 is nameable (0.8 nats) but adds only +0.012 cos, so expect little.
2. **Soft plan targets**: a code's neighbours in centroid space share the target mass, so a near miss costs less.
   About half a day.
3. **Noised plans in training, last.** Owner 2026-12-12: a crutch that teaches the model to handle its own
   mistakes, worth it only once clean training no longer makes fewer of them. Swap a share of the plan codes the
   finer levels read for model-sampled (or, as a cheap first cut, uniform) codes, targets clean, at about the share
   a draw gets wrong. Precedent: rule 22 (lone1 0.252 to 0.003 on the AR pixel model) and cascaded diffusion's
   noise on the low-res condition. Yardstick: drawn plan_agree and cap DINO up at equal held CE. Code: a recipe
   flag in `one3.hide` and a CPU test; about half a day.

Later, not tied to a stall:

* **Plan + REPA**: align the plan level's cell means to DINO features of the real image.
* **Quantised PCA codes** in place of k-means labels, so a code's digits are themselves coarse-to-fine.
* **A shared draw seed** to correlate a step's parallel commits. Only worth it if training ties the seed to the
  target; an independent noise input is ignored under CE, and Gumbel on A's order lost (rule 76). Lowest priority.
* **Compile the draw** (`torch.compile` on the sampler step), if evals cost too much again.
* **plan_agree ceiling** (CPU): codes of real images re-derived after a small perturbation, so plan_agree has a top.

**Track the flat share** (owner 2026-12-12): `probes/palette/one3_flat.py CKPT` on each hourly `last.pt`. At 1020,
detail pixels were 23% of the weight and 87% of the loss (CE 0.786). If detail CE stalls while clear and flat fall,
fork with detail weighted up (or clear and flat down) in `one3.loss`.

**Caption following** (owner 2026-12-12). Draws find their own caption in the top 5 of 256 for 0.04 (pyr6, 1020)
against chance 0.02 and the reals' 0.28. CE already rewards using the caption, but only where the caption adds to
what the visible tokens say: near nothing once a few tokens are down, so its pressure sits in the first states.
In order:

1. **Where is it lost?** Draw the bench with the real top code (then the real 2 x 2) given and the rest drawn;
   cap_follow against the plain draw. Follow recovers: the first commit loses the caption (raise `front`, smaller
   top). It does not: the levels below drift from it (plan_agree, noised plans late). Built: `draw(given=)` and
   `probes/palette/one3_cap_given.py` (CE own / shuffled / no caption per frontier; `--draw N` the follow draws, CPU).
2. **Caption coverage and quality** (owner: measure, then rebuild the captions so they match). The text is the
   source image's: 4 in 5 rows are 128 px windows captioned as the whole source. Of 4.45M sources qwen3-vl covers
   22%, vouched florence2 32%; tags (off the image vector) and the author title nearly all. Probe:
   `probes/palette/v3_cap_quality.py` (each part and composition against the real crop, whole and window apart).
3. **Contrastive likelihood** (owner: test it, tune carefully). Built: `contrast`, `contrast_m` (loss NEG): each
   phase A caption row's plan CE again under the next row's caption, weight * relu(margin - gap). Tune the margin
   from the probe's own-vs-shuffled gaps; read cap_follow, and the FDs for exaggeration. One extra forward on about a
   quarter of the rows. A fork after the soft-map one. **Front-only** (owner 2026-12-16): `contrast_front` limits it
   to the draw's first state, where the caption is all the model has; with a coarse level drawn the finer ones should
   follow it. At 2355 train-min that gap reads 1.99 nats [1.81, 2.19] over 256 bench rows (levels 2.49 at 1 x 1 to
   1.67 at 16 x 16), 31% of rows below a 1.0 margin (`probes/palette/one3_front_gap.py`). Queued as step 6 of
   `colab/run13.sh` (OUT/ab_front "0.5 1.0 1.5 3e-5"): two 1.5 h forks of the finished run, base and front, each
   annealed from 3e-5 to 0, then cfg 2 draws at three seeds. Read cap_follow, cap_dino_fd32, and the probe again.
4. **Reward on draws**: CLIP(draw, caption) as a reward, a policy gradient or DPO over drawn tokens. The only
   full-image "must match" signal; not differentiable, so RL, and it can be hacked. Last; days.

**Carried soft map** (owner 2026-12-12: A's trick should transfer). one3 had no self-conditioning; A's carried map
read DINO FD 6.5 against 18.6 off (part 21). Built: `arch.soft` (each pass reads soft()'s probabilities on the hidden
pixels, palette channels and plan cells, zero-initialised), `self_cond` (A's training: half the steps read a
gradient-free first pass at the same mask), the draw carries them (`Draw.carry`, 0 the off read). Fork:
`probes/palette/one3_add_soft.py`, recipe one3_pyr7s. Read: the same weights drawn carry=1 against carry=0.
