# One3's draws: the sampler, and where a draw fails (2026-12-11)

previous: [the basics](37-the-basics-task-data-model-loss.md) · [index](../8-any-vs-raster.md)

one3_s (`pad/gen/recipes/one3_s.toml`, part 37) is the first one-model run: palette and pixels in one net, no plan
group. Its scheduled evals draw with the plain sampler (32 steps, pixels committed linearly, temperature 1) and read
speckle at every step so far. This part asks what that speckle is: the net, or the draw. All probes run on CPU on
checkpoint copies, on held bench rows (`pad.gen.one3.bench`), with sheets beside every number.

## The in-run evals

| train-min | step | held pix CE | held pal CE | dino | clip | lone1 | colour AUC | taste | cap top5 |
|---|---|---|---|---|---|---|---|---|---|
| 30 | 3368 | 0.379 | 0.816 | 74.9 | 35.6 | 0.339 | 0.80 | 1.93 | 0.020 |
| 60 | 6834 | 0.259 | 0.746 | 76.9 | 34.2 | 0.309 | 0.78 | 1.95 | 0.023 |
| 120 | 13764 | 0.222 | 0.661 | 76.6 | 33.5 | 0.320 | 0.80 | 1.81 | 0.027 |
| 180 | 20579 | 0.206 | 0.644 | 72.4 | 31.6 | 0.330 | 0.81 | 1.74 | 0.031 |

The held CEs fall steadily; the draw metrics barely move, and every sheet is even speckle (real lone1 0.023).

## Fill-in is learned

`probes/palette/one3_tce.py` (60-min checkpoint, 64 rows) reads the net's accuracy on hidden pixels by hidden share
t, beside copying a visible neighbour: 0.843 against 0.812 at t 0.05, 0.819 against 0.775 at 0.5, 0.710 against 0.421
at 0.9. Training at rp 3 leans to mostly hidden, and the net still learned to fill in from context early. At t 1 the
palette is hidden too, so no number there has a known ceiling.

## The sampler sweep

`probes/palette/one3_sched.py` draws 8 held rows from their image vector, one column per sampler, and prints lone1
and the transparent share against the reals'. New `Draw` fields in `pad/gen/one3.py`: `ps` (pixels committed by
step k: (k / steps)^ps, a slow start), `tend` (the pixel temperature slides from `temp` to it over the draw),
`revise` (rule 49's redraw of a committed pixel whose own value reads below it) and `pclock` (below).

| sampler (120-min checkpoint unless noted) | lone1 | what the sheet shows |
|---|---|---|
| 32 steps linear (the in-run eval) | 0.239 | even speckle |
| ps 2 (palette ahead, see below) | 0.074 | flat regions and holes, some edges |
| ps 2, cfg 1.5 / 2 (90 min) | 0.090 / 0.112 | more speckle: guidance does not pay here (rule 77 was A's prior) |
| ps 2, revise 0.02 / 0.05 / 0.1 (90 min) | 0.054 / 0.041 / 0.035 | cleaner blobs; at 0.1 colours drift, one row empties |
| ps 3, temperature 0.9 / 0.8 / 0.7 | 0.020 / 0.003 / 0.002 | collapse: whole rows transparent or one flat fill |
| ps 2, temperature cooled 1 to 0.6 (`tend`) | 0.014 | the ps 2 layout, fewest specks |

Revision works although one3's loss never reads visible pixels: `probes/palette/one3_visible.py` swaps 5% of the
visible pixels at t 0.5 and reads the net's own-value probability at visible positions, AUC 0.929 (swapped median
0.010, correct 0.360). But 45% of correct pixels read below A's 0.3, so the threshold here is near 0.05.

**lone1 alone is gamed by an empty draw.** The cooled ps 3 columns read near 0 because few pixels are coloured. The
probe now prints the transparent share: every sampler leaves 0.52-0.62 of the canvas clear, against 0.22 for the
reals, with a per-row gap near 0.5.

## Palette first

`ps` first reshaped the pixel schedule only, so the palette kept the linear clock and ran ahead of the pixels.
Training ties them (`hide`: pixels t, palette t^pe of the same t), so a slow start drew off that curve. Tied as
trained, the draws got worse, not better: ps 2 lone1 0.356 against 0.074, the colours drifted off each row and the
speckle came back. The palette settled first is what made the pixels coherent. `Draw.pclock` keeps it as a choice:
the palette (and in one3_plan the plan) fully committed by step pclock x steps (1 is the old clock, 0 ties it
as trained). Clocks 1, 0.5 and 0.25
read alike (lone1 0.014 / 0.014 / 0.007) with the same blob layout under different colours.

The in-run eval now draws with `EVAL_DRAW` = ps 2, tend 0.6, pclock 1 (one3_plan's evals; one3_s keeps the plain
draw it loaded). `python -m pad.gen.one3 RECIPE --out DIR --eval-only CKPT --draw SPEC --tag T` re-reads a checkpoint
with any sampler, so one3_s's checkpoints can be read on one3_plan's terms.

## Where a draw fails: the start

`probes/palette/one3_clear.py` (120 min, 64 rows) asks whether the net knows the transparent share. With nothing
shown its mean p(CLEAR) follows the row at corr 0.61 (0.17 without the text), so the image vector carries part of it.
Shown k real pixels at random places it reads the rest almost exactly:

| real pixels shown | 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| corr with the real clear share | 0.759 | 0.949 | 0.975 | 0.995 | 0.999 |
| p(CLEAR) on opaque rows / mostly-clear rows | 0.15 / 0.63 | 0.05 / 0.75 | 0.02 / 0.75 | 0.01 / 0.78 | 0.01 / 0.78 |

`probes/palette/one3_complete.py` (180 min, 8 rows) gives the real palette and a share of real pixels and draws the
rest with `EVAL_DRAW`:

| given | pixels equal to the real | clear-share gap | the sheet |
|---|---|---|---|
| palette only | 0.217 | 0.313 | the right colours in blobs |
| palette + 1% | 0.681 | 0.002 | sprites in place, the scene's parts where they belong |
| palette + 5% | 0.798 | 0.003 | pine tiers, brick courses with mortar, clouds, the grass edge |
| palette + 20% / 50% | 0.900 / 0.961 | 0 | near copies |

So the net's local structure is there at 180 minutes, and 1% of the real pixels places a scene. Its own start
is not: with the real palette and none of the pixels, committing the first ones slower (64 steps ps 3, 128 steps ps
3 and ps 4) grows a few huge flat regions (pixels equal 0.232 / 0.162 / 0.144, worse as the start slows), not
objects. The first percent it draws from its own marginals carries no layout, where a real 1% does.

## G1's anneal: a decay tail pays

G1 (`pad/gen/one.py`, `one_g1.toml`) ran 360 min at a flat LR. g1d forks its last.pt (step 32443) and lets the LR
fall linearly to 0 over 12,000 steps (`--set train.decay_from=32443 --set train.decay_steps=12000`), with the same
draws and judges:

| g1d | ce50 | DINO | CLIP | stat gap | lone1 |
|---|---|---|---|---|---|
| fork start, step 32444 | 0.646 | 27.92 | 8.23 | 1.50 | 0.152 |
| step 37318, LR at 0.59 | 0.629 | 26.42 | 7.00 | 1.35 | 0.148 |
| end, step 44763, LR 0 | 0.605 | 24.92 | 6.69 | 1.57 | 0.158 |

DINO fell 3.0, about 2.5 times the 1.2 that one eval moves on the same weights, and CLIP fell 1.5. The sheet keeps
the same subjects and makes them cleaner: one bird keeps its colours, and one forest is less noisy. It is A's cooldown
again (part 23: 0.52 DINO), so one3_plan's recipe now ends with a decay tail. `decay = 0.25` lets the LR fall
linearly to 0 over the last quarter of the run's train time.

## one3_s re-read on EVAL_DRAW: one3_plan's baseline

Each of one3_s's six checkpoints, re-read with `--eval-only --draw` set to `EVAL_DRAW`, on the in-run bench and seed
(`scratchpad/one3_s_reread/`). The old column is the in-run eval, which used the linear sampler:

| train min | old DINO | DINO | old CLIP | CLIP | struct AUC | named AUC | colour AUC | lone1 |
|---|---|---|---|---|---|---|---|---|
| 60 | 76.9 | 58.5 | 34.2 | 24.9 | 0.79 | 0.82 | 0.80 | 0.008 |
| 120 | 76.6 | 50.2 | 33.5 | 17.9 | 0.78 | 0.81 | 0.78 | 0.006 |
| 180 | 72.4 | 51.7 | 31.6 | 17.6 | 0.81 | 0.81 | 0.75 | 0.008 |
| 240 | 74.3 | 56.7 | 32.4 | 16.4 | 0.84 | 0.86 | 0.73 | 0.010 |
| 300 | 71.0 | 50.3 | 32.2 | 16.0 | 0.82 | 0.82 | 0.74 | 0.010 |
| 360 | 70.9 | 53.2 | 32.3 | 15.5 | 0.83 | 0.84 | 0.67 | 0.013 |

The new sampler turns the speckle into regions at every checkpoint: DINO falls by about 20 and CLIP by half. On the new
sampler DINO moves between 50 and 57 from 120 min on with no trend, while CLIP falls at every checkpoint, colour AUC
falls from 0.80 to 0.67, and lone1 rises toward the reals' 0.055. The sheets side with CLIP, which is the owner's read
too. Seen next to the real and the earlier checkpoints, the draws go from scattered fragments (60 min) to cohesive
masses in the real's colours (300 min: the green ship drawn green), with more inner outlines and shading, and to upright
figure-like columns where the real is a standing person. There is still no recognisable object. one3_s was still
learning at 360 min. one3_plan is read against this table and these sheets at matching train time, and DINO alone cannot
call it.

## What follows

- **The plan group is the start's fix.** one3_plan predicts 16 x 16 layout codes jointly with the palette and pixels
  and commits them first (`pp` 2); the completion read says a placed layout is what the net lacks. Its evals use
  `EVAL_DRAW`, and so does its baseline, the re-read above.
- **The palette from the condition is the second gap.** Given the real palette, the colours are right; drawn from the
  image vector they miss the row (colour AUC 0.81). A text-only deploy needs it better; the plan may carry part.
- **Guidance stays at 1 for one3** until a plan run says otherwise.
- **A one3 run trains open-ended at full LR and decays only at its finish** (owner, part 39; `train.decay`).
