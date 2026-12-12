# 188. Contrastive flow matching: pay for fitting this caption, not every caption

* **Status quo** - without CFG the model draws the typical image for a subject: R@1 0.281 at cfg 1 against 0.375 at
  the teacher's cfg 3 / style 6 (todo/185). Guidance distillation (running) moves the guided behaviour into the
  weights. Nothing in the training loss itself penalises a velocity that ignores the caption.
* **Improvement** - add Stoica et al. 2025's term: per batch, the velocity under each row's caption is pushed away from
  the velocity under a shuffled caption, weight lambda (sweep {0.05, 0.1}). It needs no reward, so there is nothing to
  game. **Yardstick** on the scene bench at cfg 1: R@1 up beyond its CI against the same run without the term, DINO
  C2ST and pixel_ens no worse than +0.01 (upper bound), samples checked by eye for loss of crispness.
* **Code ready** - no. Recheck the paper's form in `papers/pdf/` first. The term is a second forward on the batch with
  rolled captions, inside `gen.train`'s flow loss, and one recipe knob.
* **Time** - an hour to write. One extra forward per step is ~1.5x the step. A 1-hour smoke per lambda on top of the
  distilled student, bench included, so ~3 h of card. It runs after the distillation's verdict and before or beside
  EAM's smokes (docs/generation/beyond-guidance.md has the order).

## Smoke on the student (2026-11-09)

**Why now.** todo/189's v1-v3 closed the critic-gradient route on the student:
* the per-step pull is noise (gradient cosine 0.01-0.07 step to step);
* averaged, it is a global colour and stripe drift (v3).

The student's absolute gap is content. On scene128, sduo4_h2g reads SigLIP AUC 0.980, pixel_ens 0.693 and R@1 0.375.
Best-of-16 by the head reaches SigLIP 0.935 and R@1 0.547. Iris DUO h18 is at SigLIP 0.607.

**The paper.** Read in `papers/pdf/2506.05350.pdf`. Eq. 6, Algorithm 1:
* the negative is another batch row's target flow (eps~ - x~), at the same x_t;
* there is no second forward;
* lambda is 0.05.

The entry's header said "a second forward with rolled captions", which is not the paper's form. `CFM_W` in
`probes/student.py` follows the paper:
* the negative is the batch rolled by one;
* the term is masked where both pictures exist.

**Arms.** `scratchpad/cfm.sh`, `logs/pad-job-cfm.log`:
* cfm05 is 1 h of plain flow training (no DUO) from sduo4/h2 at LR 1e-5;
* cfm0 is the same hour without the term, as the control.

**Yardstick.** The entry's: R@1 up beyond its CI against cfm0, with pixel and KID no worse.

**Result (2026-11-09): CFM fails.** The bench is at cfg 3 with 8 steps, the deploy draw. Columns are d pixel_ens,
siglip, kid, named, R@1, cos.

| cfm05 vs cfm0 | pixel | siglip | kid | R@1 | cos |
|---|---|---|---|---|---|
| finished | +0.008 [-0.013, +0.032] | +0.001 | +0.003 [-0.010, +0.021] | -0.008 [-0.086, +0.078] | -0.000 |
| raw | **+0.040 [+0.024, +0.057]** | +0.000 | +0.019 [+0.000, +0.036] | -0.016 [-0.102, +0.070] | -0.000 |

* R@1 did not move: -0.008 and -0.016, with CIs of ±0.08. That bound is coarse. The 128-scene bench cannot see an R@1
  effect under about 0.08, so the result is "no gain at least as large as the gap to bon_rpick16 (+0.17)", not "no
  effect".
* Raw pixel is worse beyond its CI.
* By eye (`cfm_cmp.png`: sduo4_h2g, cfm0, cfm05, then the raw three), cfm05 and cfm0 cannot be told apart.

**The control is the larger finding.** One plain-flow hour off sduo4/h2 costs:
* finished: pixel +0.161 [+0.084, +0.238] and KID +0.078 against sduo4_h2g;
* raw: pixel +0.116 and KID +0.051.

By eye, the hour strips the 8-step draw of its texture. The nebula goes to dark red blobs, the mushroom loses its spots,
and the robot and whale turn flat and desaturated: the regression-to-the-mean look. The 8-step sharpness was DUO's.
Without DUO the plain flow loss pulls it back to the mean within an hour, and CFM does nothing against that. So a recipe
change that drops DUO is benched against its own no-DUO control, never against sduo4 (`scratchpad/data.sh` does that).

**The data-scale case.** Since the text-encoder gate (w3, 2026-10-27), every student run has trained on the first
150,256 corpus rows (`ROWS_N`, set so that the encoder gate re-cached 150k captions, not 1.36M):
* sstart, sduo, opkd, raft, v1-v3 and cfm all did;
* after `MIN_SIDE=128` and the hold-out filter, that is **64,207 train rows**;
* at about 1.9 real Mpx/s, the student has re-read them several times over the ~3 h since.

The rest is already available:
* The whole corpus has its 0.6B text cached: `text_corpus_512`, 1,364,902 rows including the 247k big crops.
* So dropping `ROWS_N` costs nothing to prepare. It gives **724,655 train rows, 11.3x**, at 1.75 Mpx/s against 1.88
  (-7%).
* todo/174's compute-optimal estimate (~17M params for our ~1.2e18 FLOPs) also says the 97M student is starved of data,
  not of size.
* Of the 7.9M live images, 1.36M are gated, lossless and qwen3-vl-captioned. Captioning is what bounds the corpus past
  that.

**dfull** (`scratchpad/data.sh`, `logs/pad-job-dfull.log`, started 2026-11-09):
* cfm0's recipe, plain flow from sduo4/h2 at LR 1e-5 with no DUO, over all 724,655 rows;
* up to 3 hours, benched each hour against sduo4 and against cfm0_h1, which is the same first hour on the prefix.

Yardstick: R@1 or KID better than cfm0_h1 beyond the CI, with pixel no worse. If more data helps, DUO goes back on over
the full corpus. If it does not, the content gap is not data. The text side is not the next lever: the 4B encoder's gate
tied (todo/184 lists it closed).

**dfull (2026-11-09): stopped before its hour-1 bench.** The prefix run was already on the full corpus, so dfull could
not test "more data"; the card went to the Iris-3B Turbo bench (docs/generation/the-wall.md).
