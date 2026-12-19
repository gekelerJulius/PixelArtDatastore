# Coarse to fine, part 6: Review of the chain, and L4 SIGC on v1 (2026-11-14 evening)

previous: [Step back, then L4 and L2 (2026-11-14)](5-l4-and-l2.md) · [index](../coarse-to-fine.md) · next: [Review of
L2, and the samplers (2026-11-15 morning)](7-l2-review-and-samplers.md)

## What could still stop the chain learning the data (review, 2026-11-14 evening)

The first run of the extended `weakness-review` (data use, learning, evaluation tiers and their cost).

**Where it stands**: the chain against the floor (128 other reals; evaluation.md), L2's 18:00 eval (step ~10,900,
EMA) on real 4 px layouts and on L4 eval8's layouts:

| | FD32 | sig_clusters | sig_hit | stat_gap | named | struct | cooc_tv |
|---|---|---|---|---|---|---|---|
| floor | 7.9 | 1.05 | (real 2 px -> G9: 0.883) | 0.11 | 0.45 | ~0.5 | 0.165 |
| real 4 px -> L2 -> G9 | 19.9 | 0.650 | 0.328 | 0.395 | 0.636 | 0.610 | 0.103 |
| L4 -> L2 -> G9 | 32.3 | 0.400 | 0.125 | 0.250 | 0.565 | 0.582 | 0.200 |

L2 since its 7,000-step stop: held-out CE 1.095 -> 0.914, FD32 23.4 -> 19.9, sig_hit 0.28 -> 0.33; sig_clusters
flat at 0.650. Its repeat readings (0.650, 0.625, 0.625, 0.650) put that metric's noise near ±0.025 at 128 draws.

**1. L2 is data-starved, not only short of steps.** 10,900 steps x 16 windows is about 175k windows of 128 px over
v1's 144k scenes, about one window a scene, while a 512 px scene holds 16. A detail stage learns from windows, so it
gains most from data v2 (17x the scenes). *Done without asking*: `L4.load()` is now the one loader both stages call;
L2 reads DATA2 with v1/v2 half batches and v2's rows uncaptioned (keep 0), as L4 does; `queue42.sh` waits for the
build, stops L2 with `stop_run.sh` and resumes it on DATA2. Expect: held-out CE under 0.85 and real-layout
sig_clusters past 0.75 within ~6 h of v2. If CE falls and coverage stays at 0.65, the 4 -> 2 px hop is the wall G9
also hit (`G9 result`, above), and the next lever is structural (point 2), not steps.

**2. Neither stage reads its condition.** The shuffled-caption loss is 1.3-1.5% above the true one for L4 and 0.5%
for L2. A layout stage that ignores the caption regresses to the commonest scene, which matches the drift into 27/18;
CLU's 64-way code (6 bits) did not steer either. v2 makes it worse: 94% of its rows have no caption. **The structural
fix is to condition on an instance representation every row has**: the stored SigLIP2 image vector (all 2.55M rows
have one), dropped 10% for guidance. A draw then takes a real's vector, sampled from the data, so the draws' mix of
scenes is the data's mix by construction: IC-GAN (Casanova et al. 2021) conditions on instance features for exactly
this coverage, and RCG (Li et al. 2023) adds a small prior over the representation so text is not needed. The bench
already hands each draw its real's palette, so handing it its real's vector is the same contract. Cost: ~40 lines in
`l4_ar.py` (a zero-init projection beside `c`, warm from `l4c/last.pt`), then a few hours of L4 after L2's v2 turn;
an RCG prior over the vectors later, if the caption path must stay. **Owner's call** (direction).

**3. Evaluation took 20% of L2's card.** Two 128-draw sets (194 s + 207 s) every 30 min. *Done*: from the next
restart (queue42) L2 draws hourly, real layouts every time and L4's every other time, ~9%; held-out loss stays at
every eval. L4's hourly eval is ~9% already. Tiers as they stand:

| tier | when | metrics | cost |
|---|---|---|---|
| cheap | each eval, both stages | held-out CE, shuffled-caption CE | seconds |
| suite | hourly | the `cheap()` suite + struct on 128 draws | 200-310 s card + ~20 s CPU |
| rare | milestones | `--full` (DINO/SigLIP/pixel AUCs with CIs, PRDC), `l4_where.py` isolation, `l2_tokcheck.py` detail | ~10 min card each; `--full` on CPU is 30+ min (the CNN) |

Noise bounds for reading the suite: sig_clusters ±0.025, FD32 ±1.5 (above). A move inside those is not a result.

**4. Throughput**: compile is -18% a step on L4 (todo/201) and not yet on L2. It is worth the same at L2's next
restart after a logits check; left for that restart rather than a stop now.

Looked at and cleared: L2's colour (lightness bands, slot use and palette all match the reals' cells, above); L2's
temperature (coverage flat over 0.7-1.0); G9 (0.975 coverage from real cells). Not raised (settled): constant LR,
2x2 folding, palette after structure, the whole-scene bench, the G9 hop.

**Point 2, built (owner: build next).** `SIGC=1` in `l4_ar.py`: a zero-initialised `Linear(1152, D)` of the scene's
stored SigLIP2 vector joins the per-sample bias beside the caption and CLU's code, dropped 10% to zeros (a caller
that passes no vector gets that dropped path, so `l4_where.py` and L2's eval still run). Its weights train in CLU's
optimiser group, so a resume from `l4c/last.pt` keeps the trunk's Adam state and step 0 is CLU exactly. The bench
draws with its real crop's vector from the suite's SigLIP2, as CLU's bench uses the crop's cluster. Each eval adds
"held-out without the vector", the same check the shuffled caption gives the text. `check` passes with it on and off.
`queue43.sh` runs it on DATA2 after L2 has had 6.5 h of v2 (or as soon as queue42 ends), into `scratchpad/l4s`,
judged by the same `l4/l2_eval.pt` as CLU's evals so the lines compare.

Expect: the vector explains well over the caption's 1.5% within the first hour (it names the scene; its cluster
alone did not move held-out CE), and sig_clusters up from CLU's 0.40 towards real4's 0.65, which is L2's ceiling
until L2's own v2 turn is in the judge. Next: if the vector explains under 3%, the bias path is too weak, so give it
CLU_ALL's per-block form. If coverage reaches 0.6 and FD32 stalls, the chain's gap is L2's again: re-run
`l4_where.py` with `L2W` on L2's v2 checkpoint and swap the judge. The deployed sampler needs a prior over vectors:
draw a training scene's vector (IC-GAN's empirical prior), and watch nearest-neighbour copying in the rare tier.

**Correction to point 2: v2's rows do have text.** "94% of v2 has no caption" was 94% of rows trained without one:
only v1's parts had been built. On 20k v2-only rows the author title is 99.9%, florence2 42%, qwen3-vl 24%, and the
noun head's tags (off the stored vector) 100%; through `captions.parts` every row gets a content part, though
florence2 survives on only 5%, because it is kept only where it agrees with a qwen3-vl title. `l4_parts2.py`
builds them (CPU, ~80 min) into `l4d2/parts_<md5>.pkl`. `L4.load` reads that file when it exists, both trainers
caption every row with it, and `L4.mix` makes the batch one pool over v1 + v2. The half/half split existed only so
half of each batch trained the caption path; taste is already in the condition. Both still apply, since the shuffled
caption explained 1.5% even on v1's fully captioned rows: more captioned rows should help, and the vector (SIGC) is
the part every row has with no text at all. Not done: florence2 for rows without a qwen3-vl title (checking it
against the tags instead).

**Florence-2 on any source's word (2026-11-14).** `captions.parts` kept a florence2 description only when the qwen3-vl
title's subject was in it, so on v2's rows, three quarters of which have no qwen3-vl caption, it survived on 5.2%.
`caption_match.agrees_any` keeps it when the qwen3-vl title *or the author's title* vouches for it, or its own subject
is among the image's noun tags. On 20k v2 rows: florence2 kept on 0.686 of the rows that have one (0.126 before),
28.5% of all rows (5.2%). Where qwen3-vl exists, what the author title admits agrees with it 0.784 and the tags 0.577,
against 0.434 for florence2 at large; qwen3-vl's test is one-way, so these are floors, not precision. Taking any noun
of florence2's first sentence against the tags instead of its subject would keep 0.795, but its agreement fell to
0.548, so the subject only. `l4_parts2.py` now rebuilds v1's rows under the same rule (desc 0.550 on v1's first chunk)
and writes the pickle atomically. The drops are unchanged: each part kept on its own coin (title 0.9, view 0.7, desc
0.5, tags 0.4, author 0.4), so every subset with a content part occurs, the empty one redrawn, the style line always.

**L2 drifts on v1; stopped, and v2 starts from best (2026-11-14 20:00).** Resumed from step ~8,700 and evaluated hourly,
L2's EMA moved away from the reals on every critic while the feature distances kept closing (real 4 px layouts in):

| step | struct_auc | stat_gap | named_auc | dino_fd32 | sig_hit |
|---|---|---|---|---|---|
| 10,750 | 0.610 | 0.395 | 0.636 | 19.9 | 0.328 |
| 12,800 | 0.671 | 0.507 | 0.681 | 18.0 | 0.336 |
| 14,850 | 0.704 | 0.546 | 0.715 | 17.1 | 0.375 |
| 16,900 | 0.751 | 0.781 | 0.754 | 17.0 | 0.438 |

The worst statistic is run_px every time, and L4's own layouts drift the same way (struct 0.582 -> 0.726). Held-out ce
at 16,900 is 0.823 against a shuffled caption's 0.826, so the caption still barely registers. Four monotone evals are
not
critic noise, so the run was stopped there. The drifted weights are kept as `l2/last_drift.pt`, and `l2/last.pt` is now
`best.pt` (struct 0.587), which queue42 resumes from on v2. Expected: v2's 17x more scenes slow the drift. If v2 drifts
from best.pt too, the cause is the objective at constant LR, not the 146k rows, and the next step is to look at what
run_px separates. Until data2 lands, the card runs L4 SIGC on v1 as an early read (queue44, out `l4s1`, under queue42's
scope name, so that queue42's stop hands the card over cleanly).

**The drift was the sampler, not the weights (2026-11-14 20:50).** The held-out ce kept falling through the "drift"
(0.914 -> 0.823), so `l4_where.py` drew the bench's real 4 px layouts through both checkpoints at several L2
temperatures (cheap suite, one draw each, `queue45.sh` / `queue47.sh`):

| L2 | T | stat_gap | dino_fd32 | sig_hit | sig_clusters |
|---|---|---|---|---|---|
| best (struct 0.587) | 0.85 | 0.462 | 23.4 | 0.344 | 0.675 |
| best | 1.0 | 0.618 | 32.4 | 0.250 | 0.625 |
| drifted (16,900) | 0.85 | 0.675 | 16.7 | 0.438 | 0.750 |
| drifted | 0.92 | 0.317 | 18.0 | 0.398 | 0.750 |
| drifted | 0.95 | 0.177 | 18.6 | 0.414 | 0.750 |
| drifted | 1.0 | 0.294 | 22.1 | 0.359 | 0.675 |

A fixed T 0.85 over-sharpens a model that is itself getting sharper, and too-long flat runs (run_px) are what that
looks like. The revert was undone (`l2/last.pt` is the drifted weights again), and queue42 was replaced by
`queue46.sh`, identical except TEMP 0.95, under the same scope name so queue43 still waits on it. The stat_gap column is
not monotone in T (0.177 at 0.95, 0.294 at 1.0), so a single draw is good to about ±0.1 here. Lesson: an eval that
draws at a fixed temperature reads the weights and the temperature together, so a run "drifting" on such an eval
needs the temperature sweep before a revert.

### L4 SIGC early read on v1, first eval (2026-11-14 22:10)

Warm-started from l4c at 470 min, one hour of training with the stored SigLIP2 vector as a condition. The vector
explains 0.12% of held-out ce (EMA; the caption 0.86%), and the draws have not spread: sig_clusters 0.450 and cluster
27 still takes 48 of 128 draws (11 real), against 0.450 and 54 without the vector. clip_fd32 14.51 (best before
14.62), stat_gap 0.630, struct_auc 0.725, named_auc 0.670, dino_fd32 31.4: the rest is unchanged within noise. The run
continues until data2 is done (two more evals); if the vector still explains under 0.3% then, the condition is not
being read and queue43's v2 SIGC run needs a stronger route for it (cfg on the vector, or vector dropout) before it
takes 6.5 h of card.

Second eval (23:15, two hours in): the vector explains 0.27% of held-out ce (EMA; raw 0.39%), up from 0.12%, while the
caption's share fell from 0.86% to 0.55%: the two together are about what the caption alone was, so the vector is
taking over what the caption said more than it is adding. The critics moved: struct_auc 0.725 -> 0.636, named_auc
0.670 -> 0.595, stat_gap 0.630 -> 0.429, dino_fd32 31.4 -> 30.0, sig_hit 0.125 -> 0.172. The collapse did not:
sig_clusters 0.375 and cluster 27 still 46 of 128 draws (11 real); clip_fd32 15.34 (from 14.51). One draw each, so
the critics' move wants the third eval before it counts; the vector is now past half the 0.3% bar.

**Caveat on every SIGC number above (owner's question, 23:40).** The eval gives each draw the stored SigLIP2 vector of
the very real crop the suite then compares it to (`BSV`, l4_ar.py:379). That vector is an image embedding, so the draw
is
told what the bench scene looks like, and SigLIP-side scores (sig_hit, sig_clusters, clip_fd32) partly read the
condition back; the critics can gain from it too. Caption, palette and size were already the bench reals' own (the
text-to-image convention), but a 1152-d image vector says far more than a caption. Deploy has no real image, so the
vector has to come
from retrieval (the stored scene nearest the caption, as IC-GAN and retrieval-augmented diffusion do) or a small prior
over vectors given the caption. The fair arm conditions on vectors that deploy could have, never the bench real's
own; until it runs, the SIGC gains are an upper bound.
