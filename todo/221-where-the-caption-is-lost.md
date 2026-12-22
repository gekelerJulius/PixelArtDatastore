# 221. Where the caption is lost: the oracle ladder, then plan search

* **Status quo** — one3_pyr13 at 2520 train-min: a caption draw finds its own caption in the top 5 of the 252 bench
  captions 21 times (8%), the real images 112 times (44%). Held pixel CE has nearly stopped moving (.168 to .165 since
  1410), the plan's still moves (.884 to .810).
* **Improvement** — name the stage that loses the caption in a free draw, then act on that stage only. Yardstick:
  `cap_follow_top5` and its mean reciprocal rank, paired by row against the plain caption draw, with
  `cap_dino_fd32` as the guard.
* **Code ready** — yes: `probes/palette/one3_ladder.py`, `Draw.nplan` (plan search) and run13.sh steps 5a / 5b.
* **Time** — at the 2700 switch, before the fork trains: ~50 min of T4 (~1.1 CU) for the four base rungs, ~1 h
  more (~1.3 CU) when the real plan wins and L2, L3 and plan search run. Then ~0.5 h of reading.

The owner (2026-12-16): the model fills in detail well once a few percent of the pixels are drawn; its problem is
the global layout and following the caption in the first commits. Is there a more direct way than training longer?

## What is known already

**The pixels read no condition.** `probes/palette/one3_cap_given.py CKPT --recipe pad/gen/recipes/one3_pyr13.toml
--first 64` at 2355 train-min: 64 held rows with a caption, one pass each, no CI. Each plan level is read at its
draw-time frontier (coarser levels real); `pix` is phase B under the held masks, so the plan and palette are whole.

| nats | front1 | front2 | front4 | front8 | front16 | pix |
|---|---|---|---|---|---|---|
| image vector | .843 | 1.159 | 1.535 | 1.194 | .807 | .3151 |
| own caption | 1.507 | 1.365 | 1.740 | 1.246 | .819 | .3151 |
| shuffled caption | 4.329 | 2.067 | 2.159 | 1.340 | .834 | .3150 |
| no condition | 2.751 | 1.652 | 2.000 | 1.271 | .828 | .3150 |
| caption's share of the image vector's gain | 65% | 58% | 56% | 33% | 41% | — |

So:
- **What the caption tells the model enters through the plan (and the palette).** Given those, the pixel head does
  not read the caption at all.
- **The caption carries 56-65% of what the image vector tells the coarse levels.** Part of the rest cannot be had
  from any caption: the image vector is a read-back of the target (rule 15), so it is a loose ceiling.

**On an older model the real plan did not bring following back.** Part 41, one3_pyr6, 64 rows: free .156 top 5, the
whole real plan given .125 (SE ~.045). Its reading was "the caption is lost below the plan, in the palette and
pixels". That was an early model on few rows; the plan has trained for days since.

## The question and the ladder

Free-running draws lose what held CE shows (rules 25, 60), so the ladder draws. Each rung gives the draw one more
real stage, on the same 252 bench rows, seed 0, the eval's sampler at cfg 2 (`ps=2,tend=0.6,pclock=1,asteps=16,
carry=0,cfg=2`), on the checkpoint the 2700 fork starts from.

| rung | condition | given from the real image |
|---|---|---|
| L0 | own caption | nothing (the deploy draw) |
| L1 | image vector | nothing |
| L2 | own caption | plan levels 1 x 1, 2 x 2 |
| L3 | own caption | plan levels 1 x 1 to 4 x 4 |
| L4 | own caption | every plan level (to 16 x 16) |
| L5 | own caption | every plan level and the palette |
| real | — | the image itself (the ceiling) |
| P | own caption | nothing; best of 4 drawn plans (plan search) |

**Order:** L0, L1, L4 and L5 always run (about 12 min each on the T4, from its training throughput).
L2, L3 and P run only if L4 beats L0 materially:
- With the whole real plan no better than none, the levels between cannot place the loss.
- No plan pick can buy what the real plan does not.

**Plan search (P):**
- Phase A (plan and palette) is drawn 4 times per row. Each candidate is scored by the caption's log-likelihood ratio
  summed over its plan codes as they were committed: log p(code | caption) - log p(code | no caption). This is the
  implicit classifier, read from the two passes guidance already makes.
- The best candidate's plan and palette are kept, and phase B draws the pixels once.
- Picking candidates by a verdict has worked here before; training on the picks has not (rule 17).

**Readouts per rung:**
- `follow` (`cap_follow_top1` / `top5` / cos) plus the mean reciprocal rank, from the rank of each row's own caption
  among the 252.
- DINO and CLIP FD against the reals (FD at 252 rows is biased up, so compare rungs, not levels with the eval).
- The store's taste head.
- One sheet: 16 rows by rung.

**Material** means the paired bootstrap 95% CI of a rung's top-5 difference excludes 0 *and* the difference closes at
least 20% of the L0-to-real gap. At about 250 paired rows, top 5's paired SE is ~.02-.025, so the MDE (80% power)
is ~.07, about 20% of a ~.36 gap. A smaller real effect reads as a null, so the mean reciprocal rank, the more
sensitive readout, is quoted beside it.

## What to do on which result

Read in this order. More than one branch can hold; their changes combine.

1. **L5 stays far below the reals** (L5 < real - half the gap): the pixel stage does not render a real plan and
   palette into something SigLIP recognises. No plan or caption change can help, and plan search is not run.
   - Recipe: the planned fork, unchanged.
   - Next work, a new entry: how faithfully phase B follows its plan (`plan_agree` on free draws, completion from a
     real plan).
2. **L5 beats L4 materially:** the palette carries the missing part. Recipe unchanged; a palette-following entry
   (the palette's caption CE, a palette term in the contrastive A/B).
3. **L4 beats L0 materially:** the plan is the bottleneck. L2 and L3 say which levels. In the refork:
   - **`phase_a` 0.40 to 0.55.** More rows to the plan: rule 84 says a level learns from rows, not loss weight, and
     the pixels have stalled.
   - **Plan search (P) is run.** If it beats L0 materially with `cap_dino_fd32` no more than 1.0 worse:
     - `nplan=4` joins the deploy draw and the run's final multi-seed eval.
     - The in-run evals keep today's draw, so the curve stays comparable.
4. **L1 beats L0 materially:** the caption-to-meaning link loses it. In the refork, `text_share` 0.75 to 0.9. The
   remaining 10% keeps the image-vector path held() reads.
   - Next work, a new entry: a caption prior (text vector to image vector, as DALL-E 2), and feeding the caption's
     tokens instead of one pooled vector.
5. **Nothing material:** the loss is spread over the stages, or below the readout's reach. The planned fork goes on;
   the contrastive A/B (`ab_front`) decides the loss question.

**After a refork:**
- The next in-run eval checks it. If `cap_dino_fd32` is more than 1.0 worse than the 2700 fork's last eval, the
  refork is reverted to the planned fork from its own last.pt.
- A recipe change from this entry is a fork, never a resume: run13.sh refuses a recipe change on resume.

## How it runs

- **5a, the ladder, at the 2700 switch.** `OUT/ladder` (any content) asks for the ladder. run13.sh runs
  `one3_ladder.py` on `lr_x04_tail/last.pt` before the taste fork trains.
  - Results go to `OUT/ladder/`: `rungs.jsonl` (a line a rung, its per-row ranks too), `sheet.png` and `done`.
  - A rung already in `rungs.jsonl` is skipped, so a reclaimed VM resumes the ladder.
- **5b, the refork.** `OUT/fork2` holds extra `--set` flags. run13.sh then forks the taste fork's last.pt into
  `lr_x04_taste2` with them, and a reclaimed VM resumes that.
  - To start it: write the file, stop run13.sh and the trainer (not the runtime), and relaunch run13.sh, as tswitch
    does. At most one save interval (15 min) of training is lost.

## Limits

- The image vector is a read-back of the target (rule 15): L1 is a loose ceiling on the caption link, not a goal.
- A real plan carries the layout and, through DINO, some of the identity. L2 to L5 are upper bounds on what a better
  stage could buy, not what one will.
- One seed. Rungs are paired by row, not by noise.
- SigLIP retrieval at small sizes saturates, and the reals reach 44%, not 100%.

## Result (2026-12-17): branch 1, the pixel stage

The four base rungs on `lr_x04_tail/last.pt` (2700 train-min), 252 bench rows, the T4, 01:13 UTC; the second try after
a reclaim. `OUT/ladder/summary.json` on pad-runs; the sheet is reals, L0, L1, L4, L5 by column.

| rung | top 5 | MRR | top 1 | dino_fd32 | clip_fd32 | stat_gap | struct_auc |
|---|---|---|---|---|---|---|---|
| L0 own caption | .079 | .063 | .016 | 27.6 | 10.7 | .640 | .753 |
| L1 image vector | .063 | .061 | .020 | 27.6 | 10.5 | .472 | .727 |
| L4 + every real plan level | .087 | .070 | .024 | 21.7 | 8.2 | .358 | .718 |
| L5 + the real palette | .087 | .088 | .040 | 20.1 | 6.8 | .338 | .685 |
| real | .438 | .241 | | | | | |

Against L0, paired: L1 -.016 [-.040, +.004] top 5; L4 +.008 [-.028, +.044]; L5 +.008 [-.020, +.040], MRR +.025
[+.010, +.043]. None is material: the MDE is ~.07, 20% of the .359 gap.

- **Branch 1 holds.** L5 is .087 against a bar of .259 (real minus half the gap). Given the real plan and palette,
  the draws find their caption no better than the free draw. The sheet shows why: L5 has the real layout and colours
  (the trees, the clouds, the ship, the figures), and its pixels are speckle and fragments where the real has clean
  shapes. SigLIP cannot read the content.
- **The plan and palette do carry realism**: DINO FD 27.6 to 20.1, CLIP 10.7 to 6.8, stat_gap .64 to .34. The
  coarse stages are worth more than follow can show.
- **L1 is no better than L0**: the image vector buys no follow either, which fits a loss below the condition.
- **So:** no refork. The taste fork goes on as planned; the contrastive A/B stays queued. Plan search is not run.
- **The next question** is phase B's rendering of a given plan. A CPU check on 32 rows (the 2355 checkpoint) draws
  L5 at 32 and at 128 steps: rule 92 found more steps help (32.8 to 28.3 DINO at 128), and parallel commits of
  thousands of pixels in 32 steps are a known source of masked-diffusion speckle.
- **For todo 222**: a better caption can at best reach L4/L5's follow while phase B renders like this. 222's
  yardstick needs phase B fixed first, or a follow ruler that reads layout rather than SigLIP's identity.

**Steps (CPU, 2026-12-17).** L5 on the first 32 bench rows, the 2355 checkpoint, the eval's sampler at 32 and at 128
steps (`one3_ladder.py --first 32 --rungs L5 --spec ...,steps=N`; follow ranks among the 32 captions):

| steps | top 5 of 32 | MRR | lone1 | stat_gap | colour_auc | secs |
|---|---|---|---|---|---|---|
| 32 | .438 | .299 | .021 | .514 | .538 | 1092 |
| 128 | .531 | .334 | .009 | .404 | .689 | 4218 |

Paired, 128 minus 32: top 5 +.094 [-.062, +.250], MRR +.035 [-.058, +.126], a null at n 32 (the MDE is ~.2). Lone
pixels halve, and the sheet agrees: flat regions come out flat and the speckle mostly goes. The shapes stay
fragments, though: steps clean the texture, not the drawing. So part of L5's speckle is the 32-step draw, and the
rest is phase B itself. Next: the final multi-seed eval at 128 steps beside 32 (the in-run evals keep 32, so the
curve stays comparable), and a phase B entry on why a given plan renders as fragments.
