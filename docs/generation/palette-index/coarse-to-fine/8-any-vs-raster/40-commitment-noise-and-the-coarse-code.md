# Commitment, noise and what the coarse code carries (2026-12-12)

previous: [the plan pyramid](39-the-plan-pyramid.md) · [index](../8-any-vs-raster.md)

one3_pyr6 (part 39's last fork) re-tapered the pyramid's top to 32 codes. This part records its first draws, a second
reading of pyr5's slide, and a discussion with the owner on what the small top code costs and where noise could help.
Most of it is design reasoning, not measurement: the untested parts are marked and listed as candidates in
[todo 219](../../../../../todo/219-one-model-end-to-end.md).

## one3_pyr6's first hour

At 960 train-min (an hour after the fork; `scratchpad/one3_pyr6.log`, `eval step 129755`):

| | pyr5 best (660) | pyr5 at 900 | pyr6 at 960 |
|---|---|---|---|
| DINO / cap DINO | 29.5 / 29.9 | 34.0 / 35.1 | 31.7 / 30.6 |
| plan_agree 1 / 2 / 4 / 8 | .30 / - / - / .72 | .21 / - / - / .66 | .82 / .77 / .72 / .74 |
| held pixels | 0.1769 | 0.1705 | 0.1694 |
| front1 (K 1024 for pyr5, K 32 for pyr6) | ~5.15 | ~5.15 | 1.34 |

The sheet (`scratchpad/one3_pyr6/sheet_129755.png`) shows the lineage's first layouts. On the grass-and-sky row the
draw puts green ground under a blue sky with clouds, roughly in the right shapes and places. Most rows are still
garbled, but they hold recognisable shapes and colours that no earlier sheet had. plan_agree is not comparable across
codebooks: agreeing on one of 32 codes is easier than on one of 1024. The sheet is the cross-check. front1 reached
1.27 at the next held reads, below the frozen-feature MLP's 1.47.

**The head gap is gone at K 32.** `probes/palette/one3_front_feat.py` on pyr6's 931-min EMA weights (front state,
20k training and 2k held rows, `scratchpad/one3_front_feat_k32.log`), 1 x 1 code, held CE / top-1 / top-5:

| on the held rows | CE | top-1 | top-5 |
|---|---|---|---|
| the model's own head | 1.35 | 0.58 | 0.93 |
| a linear head re-fitted on the frozen feature | 1.37 | 0.57 | 0.93 |
| a 2048-wide MLP on the frozen feature | 1.55 | 0.53 | 0.92 |
| a 2048-wide MLP on the image vector (same 20k rows) | 1.61 | 0.51 | 0.89 |

At K 1024 the head trailed the re-fit by 1.6 nats (part 39); at K 32 it matches it, and both beat an MLP on the raw
image vector. The head was starved by a codebook too large for the rows that reach it, not by its LR.

## pyr5's slide, read again

pyr5 never drew layouts; its draws got busier and more saturated while every held CE fell (part 39). The reading
given then: the pixel levels train on true plans and draw on the model's own. pyr5's 1 x 1 code picked from 1024 and
was mostly wrong (front1 ~5.15). So following the plan more closely made the draws worse, as plan_agree 1 fell .33 to
.21 while the pixel CE improved. The owner's addition: more training may have turned it around, because a better
predictor also compounds fewer errors. The held CE still falling made that plausible. So a draw slide alone is no
reason to stop while held loss falls (rule 88). pyr5 stopped for a design fix (the 32-code top), not for the slide.

## What a 32-code top carries

32 codes are at most 5 bits. In the K 32 classifier table (part 39), the caption explains 3.30 - 2.32 = 0.98 nats of
the code over the unigram, the image vector 1.83. A code may say "outdoor scene" or "figure on dark", but none says
"astronaut". The owner's point: the next level splits space, so its four cells say "arm" or "moon landscape", and no
level of the pyramid says "astronaut", "suit" or even "human". That leaves the caption to carry the subject alone.

What softens it:

- **The codes are built from DINO patch features, and those are contextual** (`one3.pyramid`: a cell's code is the
  centre nearest the mean of its blocks' patch-feature centres). A patch on an astronaut's arm partly encodes the
  suited figure, not only an arm.
- **Every token at every level attends to the caption,** so the caption is never only the top level's input.
- **The pyramid as a whole carries far more than its top:** 4 cells at 64, 16 at 256, 64 at 512 and the 16 x 16 plan.

What it costs: the only way the pyramid adds detail is by splitting space. **Residual codes at the same scale** would
add a second way (untested). Keep the 32-code 1 x 1 choice, then a second 1 x 1 code from 32-64 centres fitted on
what remains after the first centre is subtracted (as in residual VQ). The first choice stays one the caption can
name, and the whole image gets about 10-11 bits before any split. The same can go at 2 x 2. That is a deeper top,
not a wider one, and it is the "go higher later" the owner left open.

Measured on the stored plans (`v3_pyramid.py --resid 32 64`; 10,839 held rows, each code read from its image
vector's 50 nearest of 198,335 training rows; cos is to the 1 x 1 mean of the plan centres):

| codes | cos | CE unigram / from the vector (nats) |
|---|---|---|
| code 1 alone (K 32) | 0.953 | 3.26 / 1.92 |
| + residual code 2 (K 32) | 0.965 | code 2: 3.16 / 2.36; the pair 5.75 / 4.97 |
| + residual code 2 (K 64) | 0.969 | code 2: 3.78 / 2.81; the pair 6.10 / 5.47 |
| one K 1024 code | 0.985 | 6.81 / 5.72 |

Code 2 is nameable (0.8 nats under its unigram, against 1.34 for code 1) and not redundant (H(c2 | c1) 3.6 of 5
bits), but it adds little: +0.012 cos for about 3 nats, where one K 1024 code adds +0.032 for 3.8. The second
1 x 1 code is a weak lever; the 2 x 2 level below already adds detail by splitting space. It stays on the stall
list, with that expectation.

## Would 16 or 8 top codes beat 32?

The owner asked whether a smaller top would be easier to get right. `probes/palette/one3_cap_code.py --ks 8 16 32 64`
fits a top of each size (`v3_pyramid.py`, 1 x 1 centres) and reads, on 5,000 held rows, how well the caption names it
(an MLP on the composed caption) and how much the true top tells the 2 x 2 level (64 codes, smoothed counts).

| top K | unigram | caption MLP | caption -> top | top-5 | 2 x 2 given top | top -> 2 x 2 |
|---|---|---|---|---|---|---|
| 8 | 2.05 | 1.48 | 0.57 | .93 | 2.78 | 1.07 |
| 16 | 2.74 | 1.92 | 0.82 | .80 | 2.46 | 1.39 |
| 32 | 3.30 | 2.32 | 0.98 | .71 | 2.22 | 1.63 |
| 64 | 4.02 | 2.87 | 1.15 | .56 | 2.03 | 1.82 |

Nats; the arrows are the unigram minus the conditional CE (2 x 2 unigram 3.85). A smaller top is easier to guess
(top-5 .93 at 8), but what makes a guess worth having is how much of the caption it carries, and that rises with K:
0.57 nats at 8, 0.98 at 32, 1.15 at 64. A draw samples its top from the caption, so the caption's information in the
top bounds what the levels below inherit from it; a coarser top just throws part of it away, and tells the 2 x 2
level less on top of that. 32 stays: 64 would add 0.17 nats from the caption, against a head that learnt slowly at
1024 codes (part 39). Caption following is not a problem of the top's size.

## Where the pixel loss goes

The owner's worry: the draws now get clear and flat backgrounds and the content's place right, an easy part of the
task, and a mostly empty canvas puts most of a row's loss weight on it. `one3_flat.py` splits held pixel CE (bench
rows, `held()`'s masks and per-row weights) by the real pixel: clear, flat (all 8 neighbours the same colour) or
detail. one3_pyr6 at 1020 train-min (held pixels 0.1679 on CPU fp32; 0.1701 in the bf16 log):

| kind | hidden pixels | loss weight | CE | share of loss |
|---|---|---|---|---|
| clear | 0.365 | 0.390 | 0.033 | 0.056 |
| flat | 0.409 | 0.384 | 0.059 | 0.072 |
| detail | 0.226 | 0.226 | 0.786 | 0.872 |

Clear and flat pixels hold 77% of the weight and 13% of the loss: CE already moves the pressure to detail, since a
pixel's gradient shrinks as its probability nears 1. Re-weighting them would change little today. Tracked per
checkpoint: if detail CE stalls while the others fall, weight detail up.

## Where noise could help

**What one3 draws from now.** No explicit noise input exists: no global z, no per-pixel or per-cell noise. Its
randomness is every committed token being sampled (`torch.multinomial` in `one3.draw`), the random commit order, and,
in training only, LAFITE's noise on the image vector (`sig_noise` 0.5).

**A noise input the target does not depend on is ignored under CE.** A model trained on likelihood gains nothing from
reading an independent z, so it learns to discard it. Noise pays where it is tied to what the model must predict or
to what it will read at draw time:

- **Corrupt what a level reads, not what it predicts** (rule 22, untested on plans). On the AR pixel model, swapping
  a U(0, 0.15) share of the read pixels with clean targets took lone1 from 0.252 to 0.003. Cascaded diffusion models
  found noise on the low-resolution condition essential for the same gap between trained-on and drawn conditions.
  For one3 that means swapping a share of the plan codes the finer levels read, ideally for model-sampled codes,
  which match the errors a draw makes, rather than uniform ones. It treats the symptom of a wrong plan, not its
  cause, so it waits until clean training stalls.
- **At draw time, the first commits are the tie-break** (rule 70: by 1.6% committed, branches of one draw agree
  0.766). Cells committed in the same step are sampled independently and can lean to different layouts. A shared
  seed could correlate them, but only if training ties it to the target. On A, Gumbel noise on a surest-first order
  made things worse (rule 76).
- **The plan is that tie-break variable done properly:** a random choice drawn first that everything after
  conditions on. That is what A's starts lacked (rule 80) and why the pyramid drew layouts where they could not.

## The same problem elsewhere

The setting is general. A generator commits to a few discrete choices early, everything after depends on them, and
training shows it the true choices while drawing shows it its own. Most of the pieces exist in the literature, so
the value here is evidence about which parts matter, not a new method:

- coarse-to-fine image generators (next-scale prediction as in VAR, MaskGIT, VQ-VAE-2, cascaded diffusion);
- audio models that draw coarse semantic tokens before acoustic ones (AudioLM), where the first codebook's size is
  the same knob as our top level;
- language models' outline-then-write, plan or thinking tokens, and the gap between perplexity and generation
  quality (our held CE against the draws);
- generative retrieval and recommendation with hierarchical item IDs (TIGER-style semantic IDs);
- code (skeleton before body), proteins (fold before sequence), molecules (scaffold before decoration), robot
  policies (waypoints before trajectory).

The lessons that travel: make the first commitment small enough for the condition to name; expect teacher-forced
loss and drawn quality to part when the drawn conditions are wrong; train one model jointly over all levels.

## What follows

- one3_pyr6 runs on at full LR while its held loss falls (rule 88).
- On a stall, the candidates in [todo 219](../../../../../todo/219-one-model-end-to-end.md) go in the listed order,
  each as a fork of pyr6's `last.pt`: the residual 1 x 1 code, then soft plan targets. Noised plans come last (owner,
  2026-12-12): they teach the model to live with its mistakes, which pays only once clean training stops making
  fewer of them.
