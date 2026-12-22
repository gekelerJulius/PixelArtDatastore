# The link ladder: when in the draw does A go wrong? (2026-11-20)

Follows [part 16](16-region-b-and-dither.md). With region B, A+B reads 11.7-12.1 DINO FD (fork A at 117 min) against
3.87 for region B on the real links, so about 8 of the 8.3 points left over the 3.55 floor are A's links: long stripy
regions, single wrong-colour areas. On real context A knows the link rules (part 15's `connect_probe.py`), so the error
comes from A's own drawn context. Part 11's pixel ladder found the old pixel model's error early in the draw; A's
links were never laddered.

## A does not over-join; it regresses to the mean (`probes/palette/join_share_probe.py`)

The eval line's "share 0.721 against real 0.683" compares the drawn right and down links (`stats`) with all four real
kinds; the diagonals join less. Like for like, the fork's links at 120 min (step 30360) are right on average:

| link kind | real | drawn |
|---|---|---|
| right | 0.746 | 0.736 |
| down | 0.699 | 0.706 |
| diagonal 1 | 0.641 | 0.646 |
| diagonal 2 | 0.646 | 0.644 |

Per window they are not. The drawn share follows the real one at correlation 0.72 and slope 0.67 (sd 0.130 against
0.140), off by 0.077 on average: windows with under 0.55 of their links joined get 0.068 more, and those over 0.8 get
0.046 fewer. The 60-min links read the same (0.730, slope 0.70), so training does not close it. Part 12 found the same
for A's region density at NL=2. So the coarse error is how busy a window is, not a global bias.

## The probe (`probes/palette/link_ladder.py`, owner-approved)

- A share KEEP of each bench window's real links, the first KEEP of A's random order, is given.
- A draws the rest from the step its linear 512-step schedule would be at, and region B colours the result.
- KEEP 0 is A's own draw, the plain eval of the same weights (checked: identical to `links_mdm3.draw`).
- KEEP 1 is region B on the real links (3.869 DINO FD in part 16).
- Arms: 0, 0.1, 0.3, 0.5, 0.7, 0.9, seed 0, on the fork's next 30-min save. It runs while the fork is paused
  (`scratchpad/handoff_ladder.sh`, `scratchpad/queue_ladder.sh`), and the fork resumes after.

## Expected, and what each outcome means

- **FD near 3.9 by KEEP 0.3-0.5:** the error is made early, with much hidden: the coarse layout of regions. Levers:
  training weight toward high hide rates, a coarse-first link order, a statistics term on early drawn context.
- **FD still high at KEEP 0.7-0.9:** the late, local predictions go wrong. Lever: train A on its own drawn context
  (rule 13 of [learnings](../../../learnings.md)).
- **FD falling evenly with KEEP:** the error builds up through the draw; the same lever, training on drawn context.

The join share and lone-pixel share are printed per arm, so the per-window error can be read beside the FD.

## The plan for each outcome (before the result)

The fork trains on while it improves (the stall rule). The change that fits the ladder's answer is built and checked on
the CPU meanwhile, and starts warm from the fork's best when the fork stalls. If one seed leaves the answer unclear, the
deciding arms get seed 100 at the next save.

| outcome (prior) | reading | change to A |
|---|---|---|
| early (35%) | FD 6 or less by KEEP 0.3; the join share right once 10-30% is given | condition A on the window's join share or region count (real in training, sampled from the data at draw time, as the colour count is); then more training weight on high hide rates |
| build-up (45%) | FD falls about linearly from 11.8 to 3.9 | train on drawn context: a share of batches is drawn by A from hide rate r1 to r2, and A learns the real links of the rest |
| late (20%) | FD still 8 or more at KEEP 0.7-0.9 | the same drawn-context training, at low hide rates only, which costs less; then a check of A's calibration on the last steps |

## Results

Fork A at 150 min (step 37950), region B, seed 0, 512 steps. *Gap closed* is the share of the way from KEEP 0 to
region B on the real links (3.869).

| KEEP given | DINO FD | CLIP FD | struct AUC | DINO probe | gap closed | per-window share corr / slope |
|---|---|---|---|---|---|---|
| 0 | 10.519 | 3.746 | 0.710 | 0.981 | 0% | 0.724 / 0.683 |
| 0.05 | 9.792 | 3.266 | 0.659 | 0.965 | 11% | |
| 0.1 | 9.477 | 3.082 | 0.628 | 0.951 | 16% | 0.994 / 0.986 |
| 0.2 | 8.009 | 2.534 | 0.596 | 0.911 | 38% | |
| 0.3 | 5.860 | 2.050 | 0.552 | 0.824 | 70% | |
| 0.4 | 5.443 | 1.789 | 0.550 | 0.819 | 76% | |
| 0.5 | 4.676 | 1.682 | 0.532 | 0.794 | 88% | 1.000 / 0.997 |
| 0.9 | 4.006 | 1.361 | 0.529 | 0.729 | 98% | 1.000 / 1.000 |
| 1 (real links) | 3.869 | 1.395 | 0.521 | 0.736 | 100% | |

**The error is made early.** A perfect A would read about 3.87 at every KEEP, so the rise over that is A's own error,
and the curve says where it is made: 70% of the gap closes once 30% of the links are given, and 88% by 50%. A goes
wrong while 70-100% is still hidden, laying down the coarse region layout. The sheets agree: KEEP 0 and 0.1 show the
same stripy, garish regions.

**It is not the join share.** With 10% given the per-window share is already right (corr 0.994, slope 0.986) while
FD has closed only 16%. So the share-conditioning change planned for this outcome would fix a number that is not what
the critics see; it is demoted. The lever is the region layout drawn from A's own early links.

**The change: drawn-context training at high hide rates** (`probes/palette/links_mdm7.py`). Of each batch of 32, the
first 8 windows are drawn by A itself (no grad, 16 chunks of its random order) down to a hide rate in 0.6-0.95, and A
learns the real links of the rest from that context; the others train as before. It wraps links_mdm6's trainer, so
`DRAWN=0` is links_mdm6. CPU-checked on the plain and the REGF net; a drawn step costs about 5x a plain one there.
Launch: `probes/palette/ab_region7.py`, `scratchpad/queue_dr1.sh`.

**Order (owner, 2026-11-20).** An early error compounds over A's own steps, so a moderately better A shrinks it a lot.
The fork trains on while it sets new bests. On a stall, the next lever is more weight on high hide rates (`RP` above 2,
no code). Drawn-context training is the last cleanup pass, like the LR cooldown, once the recipe is settled, so A
learns the data cleanly before it learns to work from its own mistakes. The owner set the end order on 2026-11-21:
best-of-k
scene plans, then the prior's colour count and value range, then an LR cooldown on every model (A, scene prior,
region B), then a ladder read of A's remaining error, and drawn-context training only if some remains. Each model
also gets an interface tune on its upstream model's draws (prior → A → B), run as the cooldown's data mix.

## The draw schedule is a lever after all (`link_ladder.py` with `SCHED`, owner 2026-11-20)

The ladder put the error in the first 30-40% of links, so the schedules that commit few links early were read on
A+B FD, which part 15 never did (its contradiction count is a late, local error). Fork A at 180 min (step 45536),
region B, KEEP 0, 512 steps; schedules from `draw_order_probe.schedule` (share of links committed by step fraction u):

| schedule | links at u = 0.25 / 0.5 / 0.75 | DINO FD s0 / s100 (mean) | CLIP FD s0 / s100 (mean) | struct AUC s0 / s100 |
|---|---|---|---|---|
| linear | 25% / 50% / 75% | 11.15 / 11.89 (11.52) | 3.68 / 3.75 (3.71) | 0.636 / 0.646 |
| knee:0.35:0.75 | 12% / 23% / 35% | 9.06 / 8.66 (8.86) | 3.24 / 3.41 (3.33) | 0.656 / 0.637 |
| ramp | ≈ linear after step 64 | 8.68 / 8.85 (8.76) | 3.28 / 3.61 (3.44) | 0.657 / 0.666 |
| sq (u²) | 6% / 25% / 56% | 7.15 / 8.35 (7.75) | 3.48 / 3.35 (3.41) | 0.646 / 0.655 |

The trainer's own linear eval of these weights read 11.37 / 3.67, so the probe reproduces it.

- **Every slow start beats linear on both seeds**, by 2.3-4.0 DINO points (seed spread within an arm ≤ 1.2). sq is
  best on DINO (−33%), knee and sq on CLIP (−9 to −10%). Struct AUC barely moves.
- **Ramp's gain says the first commits matter most.** It differs from linear only in the first ~64 steps, where
  linear commits about 30 links a step with no context at all; those are sampled independently, and the layout
  grows from them.
- **Part 15's "draw order is not the lever" is overturned for FD**: its metric counted late contradictions.

Slower starts at the 210-min save (step 53155, `scratchpad/queue_sched2.sh`):

| schedule | DINO FD s0 / s100 (mean) | CLIP FD s0 / s100 (mean) |
|---|---|---|
| sq (u²) | 7.66 / 7.78 (7.72) | 3.58 / 3.52 (3.55) |
| u³ | 7.64 / 8.35 (7.99) | 3.37 / 3.55 (3.46) |
| u⁴ | 7.21 / 8.12 (7.66) | 3.44 / 3.72 (3.58) |
| knee:0.2:0.75 | 8.28 / 7.93 (8.11) | 3.29 / 3.61 (3.45) |

- **Starting slower than u² buys nothing**: all four are within the seed spread (up to 0.9), so u² is kept, the
  plainest. Knees trade about 0.4 DINO for 0.1 CLIP.
- **u² reads the same at 180 and 210 min** (7.75 against 7.72), while linear's reading still moved, so the trainer's
  linear evals overstate how much training is still buying.
- The owner chose to add u² to the evals (2026-11-20); `scratchpad/queue_rf3.sh` runs the fork through
  `link_ladder.py` with `KEEP=0 SCHED=sq`, so its evals draw with u².

## More weight on high hide rates (`RP=3`, `scratchpad/queue_rp3.sh`, 2026-11-21)

The u² fork stalled at 240 min (held BCE at 50% hidden 0.0585 to 0.0582 over its last evals, DINO 11.42 on the
linear eval against a best of 11.37). As planned above, its weights (step 60721) were forked with `RP=3`: the hide
rate is u^(1/3), so the mean hide goes from 2/3 to 3/4. A fresh optimiser and a fresh clock; evals on u², real plans,
region B, one seed (card noise about 0.3 DINO):

| train-min | DINO FD | CLIP FD | struct AUC | stat_gap | held BCE 50% / 90% hidden | lone px (real 0.055) |
|---|---|---|---|---|---|---|
| 0 (RP=2 at 240) | 8.33 | 3.26 | 0.670 | 0.204 | 0.0582 / 0.2988 | 0.058 |
| 30 | 7.54 | 3.16 | 0.610 | 0.230 | 0.0588 / 0.2980 | 0.059 |
| 60 | 8.07 | 3.53 | 0.648 | 0.189 | 0.0586 / 0.2981 | 0.062 |
| 120 | 7.88 | 3.26 | 0.705 | 0.238 | 0.0585 / 0.2973 | 0.057 |
| 180 | 7.11 | 3.35 | 0.652 | 0.189 | 0.0581 / 0.2963 | 0.051 |
| 240 | 7.37 | 3.03 | 0.688 | 0.164 | 0.0581 / 0.2956 | 0.053 |
| 300 | 7.27 | 2.82 | 0.666 | 0.264 | 0.0579 / 0.2949 | 0.056 |
| 360 | 7.70 | 3.13 | 0.664 | 0.215 | 0.0579 / 0.2956 | 0.047 |
| 420 | 7.90 | 3.36 | 0.700 | 0.181 | 0.0576 / 0.2948 | 0.061 |
| 480 | 7.46 | 3.29 | 0.650 | 0.211 | 0.0576 / 0.2955 | 0.056 |
| 540 | 7.48 | 3.11 | 0.683 | 0.222 | 0.0576 / 0.2944 | 0.054 |

- **RP=3 restarted a stalled A.** The 90%-hidden loss falls at every eval, where RP=2's had flattened, and the
  50% loss holds. DINO and CLIP set new bests (7.11, 3.03) and stat_gap fell to 0.164. Struct AUC wanders 0.61-0.71.
- **480 and 540 set no new best** (the stall rule's two evals); only the 90%-hidden loss still falls. The 540 sheet
  reads as 480's. `scratchpad/queue_seedrp3.sh` reads seeds 100 and 200 on best.pt (180 min) and the 540 weights.
  Expected (70%): the two agree within the seed spread (about 0.9 DINO), so 7.11 was a good seed, the fork has
  stalled, and region B trains on (`handoff_seedrp3.sh` starts it). If 540 leads by more than the spread, B is
  stopped and the fork resumes.

| weights | DINO FD s0 / s100 / s200 (mean) | CLIP FD, mean of 3 | struct AUC, mean of 3 |
|---|---|---|---|
| best.pt, 180 min (step 45852) | 7.11 / 7.43 / 7.04 (7.19) | 3.25 | 0.634 |
| 540 min (step 137212) | 7.48 / 7.76 / 7.38 (7.54) | 3.13 | 0.669 |

- **The stall holds, and it set in by 180 min.** Six more hours lower the held loss (90% hidden 0.2962 to 0.2944)
  and CLIP FD by 0.12, but DINO rises 0.35 and struct AUC 0.035, all near the seed spread. The likelihood still
  gains a little where the samples do not; that is what a cooldown can turn into sample quality, so A's cooldown
  starts from the 540 weights, and its chain read uses best.pt. Region B trains on from 12:36 (`queue_breg2.sh`).
- The fork's chain read (scene prior + cold start by part, part 18) is `scratchpad/queue_coldrp3.sh` on its
  `best.pt`, after B stalls, so that one read covers both.
