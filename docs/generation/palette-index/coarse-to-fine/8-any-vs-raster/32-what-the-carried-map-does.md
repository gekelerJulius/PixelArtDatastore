# What A's carried map does: an iterative solver whose answer the first commits fix (2026-12-06)

previous: [An autoregressive A](31-an-autoregressive-a.md) · next: [On-policy reads and the coarse
code](33-on-policy-reads-and-the-coarse-code.md) · [index](../8-any-vs-raster.md)

Part 21 measured the carried map's worth (about 12 DINO). This part asks how it earns it, from map_anatomy and
from a discussion with the owner. It also re-reads the arms that trained A on its map. Related entries:
[todo/212](../../../../../todo/212-a-whole-window-seed.md) (the seed) and
[todo/213](../../../../../todo/213-deep-map-training-with-the-seed.md) (the deep map, retried).

## map_anatomy (hold1, 256 bench windows, real plans, two seeds)

`probes/palette/map_anatomy.py` writes `scratchpad/map_anatomy/hold1/result.json`. The forced arm commits the real
values, so the map's cross-entropy on the hidden real links is a clean calibration read. The free arm is the deploy
draw (sq 512, revise 0.3). Columns: "over" is cross-entropy minus entropy in bits a link (above 0: sharper than the
evidence allows), c is carried and f is fresh (a soft-free pass, then one on its map, as trained).

| step | hidden | forced: over (c / f) | lean=real (c / f) | implied regions (c / f) | free: implied regions (c / f) |
|---|---|---|---|---|---|
| 16 | 0.998 | +0.054 / +0.016 | 0.735 / 0.737 | 167 / 166 | 206 / 200 |
| 64 | 0.984 | +0.091 / +0.012 | 0.775 / 0.781 | 208 / 218 | 218 / 227 |
| 128 | 0.938 | +0.086 / +0.010 | 0.830 / 0.836 | 207 / 222 | 195 / 207 |
| 256 | 0.750 | +0.019 / +0.007 | 0.937 / 0.937 | 184 / 188 | 161 / 164 |

The final regions a window are 149.3 real and 138.2 in the free draw. The path arm takes 64 windows and branches one
draw at step t into 3 new commit seeds, with the map carried or dropped once. Agreement on the links hidden at t:

| t | committed | carried | reset |
|---|---|---|---|
| 0 (independent draws) | 0% | 0.674 | |
| 64 | 1.6% | 0.766 | 0.757 |
| 128 | 6.2% | 0.836 | 0.830 |
| 256 | 25% | 0.926 | 0.925 |

## How the map works (owner and Claude, 2026-12-06)

- **One pass is a blend, not an image.** A never knows which links will be committed next, and its per-link loss on
  random masks is minimised by each link's own marginal over all layouts that fit. Nothing rewards one pass for being
  consistent across links, and the fresh guess is calibrated (+0.01 bits). Commits drawn from it mix layouts.
- **Carrying the map compounds.** Each pass reads the last pass's leaning as if it were evidence and leans further the
  same way. The map sharpens faster than the commits justify (entropy 0.56 against 0.61 bits at step 64) and settles
  on one layout. The owner's picture is a running accumulation of what A guessed under each step's constraints. It
  is that, but sharpening, not averaging.
- **It is a solver, not a memory.** Dropped once, the map rebuilds from the commits to nearly the same layout (within
  0.009). Dropped every 4 passes it never gets there: part 21's reset arms read 13.97 / 8.97 / 7.45 DINO at every
  4 / 16 / 64 against 7.22 carried. So its worth is the depth of iteration on the current commits (about 16+ passes),
  not history. This refines rule 48's "memory between steps".
- **Its worth is the coherence of the commits.** Commits drawn from one settled layout agree with each other. That is
  why it is over-sharp (+0.09 bits) without being more right per link (0.775 against 0.781). Choosing one of several
  layouts is overconfident per link by construction, and a sampler needs it.
- **The first few percent of commits fix the layout.** By 1.6% committed, branches agree 0.766 against 0.674: 28% of
  the way to full agreement. By 6%, half. Those commits are drawn while the map is still at 0.5-0.7 bits a link, so
  they are the tie-break, and fewer draw steps would not change who makes it.
- **The bias is open boundaries, not too few cuts.** At equal commits the carried map implies about 10 fewer regions
  than a fresh guess, and the draw ends 7% short (138 against 149). Yet hold1's link share matches real (0.724 against
  0.722 on bmshare1). The cuts are there but do not close, and two regions leak into one. That is rule 21's broken
  relation, and the hole test's under-cut at 32 px (todo/211).

## The arms that trained A on its map, re-read

| run | setup | result | why it could have lost without the idea being wrong |
|---|---|---|---|
| chain1 (part 21) | persistent chains, real commits, each window 32 visits, 300 min | DINO 7.11 → 8.34 (seed 0) | 32-fold reuse overfit (held BCE up, train down); real commits |
| deep1 (by-day 11-22) | 8 gradient-free passes on real commits, fresh windows, stopped at 60 min | 10.25 vs 6.81, link share 0.756 (real 0.683) | stop signal was the first-guess BCE; 60 min; real commits; target vs map choice |
| samp1 (part 24) | a sampled map (kept noise), 75 min | 8.6 vs 5.9 | the noise was per link and unrelated to the window; short |

- **Teacher-forced commits teach A to trust its map.** On real commits the deep map is nearly always right, so A
  learns to follow it. At draw time A's own commits make it wrong, and following it compounds harder. That matches
  deep1's extra merging.
- **The real target can disagree with the map's choice.** Where the evidence leaves a layout open, the map leans to
  one, and BCE against the real one punishes following it. The seed removes this: in training the encoder's seed says
  which layout the real window took, so a map that follows the seed also follows the target.
- **No gradient through the passes.** A never learned how its map evolves, only to read a finished one.
- **The stop read the old task.** The held BCE scores the first-guess map, which a net learning deep maps may lose on
  while it adapts.

So deep-map training is open, best retried with the seed:
[todo/213](../../../../../todo/213-deep-map-training-with-the-seed.md).

## Noise on the map, diffusion style (owner question)

- In a diffusion sampler, fresh noise each step is how the draw stays stochastic and how it can undo earlier choices.
  Here the commits are already sampled, and revision (0.3) already undoes them.
- **Not run at draw time.** A was never trained on a noisy map, and kept noise at draw time read 18.0 DINO against 5.9.
  A loss at draw time could not rule out a trained version (samp1's draw-time read was 18, its fork 8.6), so the read
  decides nothing. `ADraw.map` has `jit:sd[:c]` (fresh noise each pass, one draw per c×c px) if a fork is wanted.
- **A trained fork is a weak bet.** It teaches A to trust its map less, which moves it toward map off (18.6 DINO).
  Zero-mean noise also does not close open boundaries. The coarse form (8 px cells) is the seed's idea without
  training shaping it, so the seed comes first.

## Range is not what A lacks

A's trunk already reaches the whole window in every block: 8 transformer blocks attend over all 1024 tokens (2×2
patches of the 64 px window). Dilated convolutions (dilation 1, 2, 1 before; 1, 2, 4, 1 after) run at full
resolution, and the plan is on every 4 px cell. Given real context, A fills 32 px holes at C2ST 0.521 (floor 0.50).
So more attention or dilation would duplicate what exists. Early in a draw there is little context, so A's quality at
high hide rates is what counts. That is where size shows: at 120 train-min the tiny A matches hold1's size at 50%
hidden (BCE 0.0729) but not at 90% (0.333 against 0.323). eqtime and tinyfull (todo/211) measure it.

## deepz1: the deep map with the seed, read (2026-12-08)

[todo/213](../../../../../todo/213-deep-map-training-with-the-seed.md) ran 6 train-h from zseed1's line (zcool1 best).
On 8 seeds it read 9.38 DINO against the start's 6.24. map_anatomy on both (prior seed; hold1 from above):

| A | forced over at 64 (c / f) | free entropy at 64 (c) | branch agreement t 64 / 128 | free final regions | DINO |
|---|---|---|---|---|---|
| hold1 | +0.091 / +0.012 | 0.56 | 0.766 / 0.836 | 138.2 | 6.81 |
| zcool1 | +0.090 / +0.007 | 0.505 | 0.759 / 0.836 | 95.9 | 6.24 |
| deepz1 | +0.028 / +0.007 | 0.555 | 0.741 / 0.812 | 104.7 | 9.38 |

- **Deep-map training calibrates the carried map, and that is the loss.** Its excess sharpness fell to a third, the
  draw commits less early, and branches agree less. The owner's guess holds: the passes add no evidence, only
  commitment, and a map trained to be honest gives the commitment up. "Teacher-forced commits teach A to trust its
  map" above is not what happened here: the excess link share (0.769) was the start's (0.763).
- **The seed line wins DINO with merged layouts.** zcool1 closes 96 regions a window against real 149 and hold1 138,
  and reads the best DINO. The critics see it (chain read, 6 seeds: struct 0.722 vs hold1 0.675, stroke 0.710 vs
  0.638, lone 0.030 vs 0.051), so DINO alone does not pick the deploy A.
- So a fix for the draw should keep the commitment and move what it commits to: on-policy, judged on whole draws.
