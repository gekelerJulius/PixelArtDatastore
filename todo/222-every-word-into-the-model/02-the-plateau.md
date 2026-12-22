# The plateau after run3, and what the home card should do (2026-12-21)

part 2 of [222. Every row its own caption, and every word into the model](../222-every-word-into-the-model.md);
part 1 is [the runs](01-the-runs.md). The owner (2026-12-20): "use the time to thoroughly and fully analyze the recent
results, do some cheap cpu probes that are done by 8 tomorrow at the latest and decide on the best use for the
rtx4070 tomorrow."

## run5's end (2026-12-20, step 230275, 5400 train-min)

run5 forked run4's annealed end with the front-only contrastive terms on plan (margin 1.5) and palette (margin 0.5).
Kaggle's weekly 30 GPU-hours ran out after 360 train-min, and `last.pt` (step 230869) is on HF. Its evals against
run4's end (follow top5 moves about ±.04 between evals, DINO FD32 about ±1):

| eval | follow top5 | top1 | DINO FD32 | CLIP FD32 | struct | colour | held plan | held pal | front1 |
|---|---|---|---|---|---|---|---|---|---|
| run4 end, 5040 | .160 | .055 | 29.80 | 9.93 | .741 | .664 | 1.008 | 1.137 | 1.425 |
| 5160 | .152 | .062 | 28.61 | 9.63 | .722 | .680 | 1.003 | 1.139 | 1.418 |
| 5280 | .121 | .062 | 29.84 | 9.78 | .735 | .669 | .995 | 1.142 | 1.396 |
| 5400 | .137 | .066 | 30.92 | 9.93 | .737 | .692 | .995 | 1.146 | 1.375 |

- **The terms bought likelihood on the plan's first steps and nothing in the draws.** Held plan CE fell 0.013 and
  front1 0.050, in the direction the plan term pushes. Follow and FD did not move beyond their noise, and held palette
  CE rose 0.009.
- **The palette term did not open the palette to the caption.** `words_pal.py` (64 bench rows, raw weights): slot 0's
  caption gain at the front state reads −0.326 [−0.553, −0.120] at step 230869 against −0.316 at run4's end, and slot
  1's −0.383 against −0.400.
- So the contrastive terms are not carried into the next run (learning 98).

## Everything has been flat since run3's end

`probes/palette/words_trend.py` fits each metric's slope over the 10 draw evals from run3's end to run5's last
(4320 to 5401 train-min, 256 bench rows, the eval's sampler), per 1,000 train-min with its 95% interval:

| metric | mean | slope / 1,000 train-min |
|---|---|---|
| follow top5 | .135 | +.005 [−.025, +.034] |
| follow top1 | .053 | +.020 [+.006, +.034] |
| DINO FD32 | 28.9 | +2.0 [+0.5, +3.5] (worse; run5's last eval) |
| CLIP FD32 | 9.83 | −0.26 [−0.78, +0.26] |
| struct AUC | .733 | −.015 [−.051, +.022] |
| held pix CE | .1677 | +.0000 [−.0004, +.0004] |
| held pal CE | 1.142 | −.004 [−.012, +.005] |
| held front1 CE | 1.420 | −.038 [−.073, −.003] (run5's term) |

On run4 alone (7 evals, 4320 to 5040, no contrastive term), follow top5 is +.011 [−.046, +.067] per 1,000 train-min.
The upper bound would add at most .067 per 1,000 train-min of T4, against the .72 that separates the draws from the
reals' .832.

The likelihood reads of the caption level off at the same point. The series `words_cond.py` and `words_pal.py` have
read since the first leg (64 bench rows, raw weights, caption minus none, nats):

| step (train-min) | 211916 (3720) | 214085 (3960) | 218085 (4320) | 227074 (5040) |
|---|---|---|---|---|
| front1, the first plan step | −0.90 | −1.18 | −1.35 | −1.39 [−1.70, −1.07] |
| palette slot 0, front state | −0.137 | −0.227 | −0.297 | −0.316 [−0.498, −0.143] |
| palette slot 1, front state | −0.096 | −0.248 | −0.382 | −0.400 [−0.560, −0.249] |

Run3's 360 train-min grew front1's gain by 15% and slot 0's by 31%. Run4's 720 grew them by 3% and 6%. Held pixel CE
has sat at .167 since 1410 train-min, which is 60,000 steps before the words fork. Run4's 90-min decay to 0 moved none
of it. A decay helps a run whose steps are noise-limited (learning 50), so its null points away from step noise.

## Where the gap is

The ladder on run2's best (part 1) gives the free draw's DINO FD32 gap by stage. The free draw reads 29.3 and the
real plan 20.8. With the real plan and palette it reads 19.3, against a 3.5 floor. So with both coarse stages
given, the pixel stage still owns the largest share of the realism gap. Follow is lost in the drawn palette
(.438 with the real one, .129 without).

**The hole redraws** (`probes/palette/one3_holes.py`, run4's end, EMA weights, 64 bench rows, the eval's sampler).
Each row keeps its real plan, palette and pixels outside one square hole, and phase B redraws the hole. Inside it,
the fill's same-slot regions over the real's:

| hole | rows | regions, fill / real | log ratio, 95% CI | lone share, fill − real | pixels equal to the real |
|---|---|---|---|---|---|
| 8 px | 64 | 1.20x | +0.182 [+0.102, +0.272] | +.039 | .834 |
| 16 px | 64 | 1.44x | +0.367 [+0.248, +0.502] | +.049 | .807 |

**These fills are partly the sampler's** (rule 99). draw() counts the given pixels in its schedule, so under the
eval's 32 steps at ps 2 a hole under 2% of the image is committed in the last pass or two, all at once. The 32 and 64
px holes were stopped for that reason. So the ratios above say how the eval sampler fills a small hole, not how much
the model knows about a shape.

The paired arm is EB-sampler at steps 64 (`eb=0.01,steps=64`), on the first 16 rows with the same holes. The
hole's own entropy is spread over its passes, about a pixel a pass. `probes/palette/holes_pair.py` pairs it by row
with the eval sampler:

| 8 px hole, 16 rows | regions, fill / real | log ratio | lone, fill − real |
|---|---|---|---|
| eval sampler (the hole in one pass or two) | 1.53x | +0.422 [+0.226, +0.634] | +.033 |
| EB-sampler, steps 64 (about a pixel a pass) | 0.85x | −0.165 [−0.336, −0.024] | −.041 |
| paired, EB minus eval | | −0.587 [−0.828, −0.362] | −.074 [−.125, −.036] |
| 16 px: eval sampler | 1.65x | +0.501 [+0.232, +0.793] | +.062 |
| 16 px: EB-sampler, steps 64 (about 4 pixels a pass) | 0.57x | −0.558 [−0.825, −0.320] | −.041 |
| 16 px: paired, EB minus eval | | −1.059 [−1.402, −0.722] | −.103 [−.159, −.055] |

- **Given real context, the pixel stage does not fragment.** Filled a few pixels a pass, the hole comes back with
  fewer pieces and fewer lone pixels than the real: slightly at 8 px (0.85x), clearly at 16 px (0.57x). Under EB the
  temperature sits at the slide's end (0.6) for the whole hole, so it picks modes and merges detail. The fragments go
  with the parallel commit; what is left is a temperature question, read at T 1 on the card. Nothing shows the stage
  lacking capacity to draw a shape it is shown the surroundings of.
- **What fragments the full draws is their own trajectory.** The eval arm here commits all 64 hole pixels at once,
  but a full 32-pass draw commits only about 2 to 6 pixels per 8 x 8 neighbourhood a pass. So the L5 fragments come
  from early commits made in thin context compounding over the draw (rule 95, part 43's dependence at the start),
  not from parallel commits among neighbours late in the draw. This is a sampler-and-exposure problem, read on the
  card at full draws, not a reason to widen the pixel path.

## The step noise

`probes/palette/one3_noise_scale.py` reads the gradient noise scale B_simple = tr(Σ) / |G|² (McCandlish et al.
2018). That is the batch above which a step is mostly signal. Each training term is backpropagated on its own
over 32 micro-batches of 4 rows, drawn as the trainer draws them, raw weights. The rows are the 256 training rows the
sparse local data v3 holds, about 30% captioned against the run's 50%. For the summed term a jackknife gives |G|² an
interval.

| checkpoint | total B_simple | trunk | palette | plan | pixels | step gradient norm |
|---|---|---|---|---|---|---|
| run5 last (step 230869, constant LR 1.2e-4) | 71 (≥ 33) | 107 (≥ 50) | 52 | 114 | 261 | 10.1 |
| run4 end (step 227074, after the decay to 0) | |G|² not resolved (≥ 266) | ≥ 438 | not resolved | not resolved | 6,775 | 4.7 |

- **At the constant LR the run's batch of 64 sits at the critical batch.** A step is about half signal. A larger
  batch would buy at most fewer steps for the same progress, never a lower floor. Only the pixel term is noise-heavy
  (B ~260), and the decay, which removes exactly that noise, left held pixel CE at .1677.
- **At run4's annealed end the mean gradient is below what 128 rows resolve** (|G|² −0.35, se 2.9). The decay found
  the bottom of its basin, and held CE there equals the constant-LR level. That is the signature of a net at its
  optimum for its size and design, not of one held back by its steps.
- Every step's gradient norm (4.7 to 10) is above `train.clip` 1.0, so every step is clipped. Under AdamW a clip is
  close to a rescale that the second moment absorbs, so it is not a lever.

## The tree leg

The free Colab T4 came at 01:13 (21 h after the last) and was reclaimed at 03:12, at 5012 of the leg's 5040
train-min. The held probe (the sum over groups; the tree changes the plan heads only), paired at matched train-min
with run4's session 3:

| train-min | 4897 | 4927 | 4952 | 4982 | 5002 |
|---|---|---|---|---|---|
| tree − run4 | +0.055 | +0.049 | +0.047 | +0.040 | +0.037 |

The distilled init costs 0.055 nats of plan CE, and the tree wins back 0.018 in 105 train-min while the decay is
already cutting the LR. It does not catch up by run4's end. Nothing here shows the tree head learning the plan
faster than the flat head, once its start is paid. The flat head stays in the next run.

**The end** (12-22 01:13-03:00, a free T4 after 17 h of retries): the leg reached 5040 train-min and its end eval
(cfg 2, the same draws), against run4's end at the same train-min:

| | held plan | held front1 | held pal | follow top5 | DINO FD32 | stat gap | struct AUC | plan agree 1 / 4 |
|---|---|---|---|---|---|---|---|---|
| tree | 1.049 | 1.343 | 1.129 | .125 | 32.1 | .872 | .774 | .684 / .463 |
| run4 | 1.008 | 1.425 | 1.137 | .160 | 29.8 | .728 | .741 | .745 / .651 |

The tree ends 0.041 nats behind on plan CE, the gap the probe showed, and behind on every draw read: DINO +2.3 (noise
about ±1), every critic further from the reals, the drawn plan's agreement down. Follow's −.035 is inside its ±.04
noise. Its first plan step reads 0.082 lower, but the deeper levels lose more than that. Closed: the flat heads
stay.

## What the home card should do

**What was ruled out tonight.** The plateau is not:
- step noise, since the batch sits at the critical batch and a decay to 0 bought nothing;
- too few captions, since each captioned row is drawn under once per 12 h of T4 (9,000 steps x 64 rows x half
  captioned, against 804k captioned rows);
- the soft or the contrastive targets (run5);
- the flat plan heads (the tree leg).

Train and held CE sit together, so it is not memorisation either: front1 1.380 against 1.425 at run4's end. What is
left is the net, at 47.5M parameters and 12 blocks, and the pixel stage's fragments. Rule 10 holds that a larger net
learns faster per step, and that objects and caption following come last. Every earlier capacity tie in this repo
was read within hours of a fork.

**1. A trunk twice as deep, grown from run4's end** (`pad/gen/recipes/one3_words_deep.toml`, 85.3M parameters).
`probes/palette/one3_grow.py` now deepens a trunk the way Net2Net's deeper nets do (Chen et al. 2016): old block i
becomes block 2i, and each new block's attention and MLP outputs start at zero, so it is the identity. The fork gate
passes on CPU. Under the eval's composed caption and under no words, the grown net's held CE equals run4's end to
the last digit on 64 bench rows. Under the sentence or tags alone it is within 0.006, the bf16 encoder's thread-count
rounding. `tests/test_gen_one3_words.py` proves the identity exactly. Everything else is one3_words', so the run tests
depth alone:
- *Cost:* about 1.8x the 12-block step. The home card runs one3 at 1.8x a T4 (0.83 s against 1.47 s on pyr8), so
  the deep net steps at about a T4's speed on the 12-block net, ~750 steps an hour.
- *Kill gate at 120 train-min:* the 10-minute held probe below 2.315, the annealed parent's own level. The 12-block
  net at the same constant LR sat at 2.33 (run4's session 1), so 2.315 at constant LR is 0.015 past it. This is
  a decision on held CE alone, which the deeper net has to move if capacity is the limit. If it fails, stop.
- *Yardstick at the end* (after the decay, matched steps): follow top5 and the ladder's L0 against run4's end,
  `cap_dino_fd32` no more than 1.0 worse; the hole fills at 8 and 16 px against run4's.

**2. The pixel stage's trajectory, on the eval tier.** The hole fills say the stage knows local shapes given real
context, so its fragments come from how a full draw builds that context. On the card, the reads are the ladder's L5
at 32, 128 and 256 passes and under the remask, with the fragment count of `one3_holes.py` applied to whole draws.
They run off the deep run's checkpoints at its evals, so they need no second card job, and they say whether the
next lever is the draw's start or training on the model's own partial draws (rules 26, 95).

**Not on the home card:** captioning the remaining 1.9M rows. Data is not binding (above), and Kaggle's free T4s
do it at no cost once the weekly quota resets. The tree leg ended on 12-22 (above).

**To start it** ([part 3](03-the-home-card.md) is the step-by-step handoff; the home box, from the repo checkout on this
branch, `uv sync`ed, logged in with `hf auth login`
under a write token): `colab/home_deep.sh 12`. It
- checks data v3 file by file against `pad-data`'s manifest sha256 and fetches what differs, and HF's caption cache
  as `caps_hf.npz`, from which it writes the run's `caps.npz`, with the store's captions added under `STORE_CAPS`
  (part 3); a replaced home file is moved aside, never deleted (`colab/home_fetch.py`);
- fetches run4's `last.pt` from `pad-runs` and grows it to 24 blocks on CPU (`one3_grow.py`), checking it is step
  227074;
- queues three jobs on the card queue (`pad/gen/jobs.py`), which stops `pad-pipeline.scope` for them and restarts it
  after: `words_deep_a`, the first 2 train-h at constant LR; `words_deep_b`, on to 12 train-h past run4 with the
  last quarter annealed, gated on a's last held probe below 2.315 (a job gate now reads a flat `probe.jsonl`); and
  `words_deep_sync`, which mirrors the run folder to `pad-runs` `one3_pyr13_colab/words/deep` every 10 minutes
  (`last.pt` every 2 h), so the cloud session reads the evals. The LR is a function of train time over `--hours`, so a
  then b is the one run.
