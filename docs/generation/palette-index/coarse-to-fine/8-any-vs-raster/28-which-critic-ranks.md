# pick2: which critic's verdict picks better draws

previous: [Every adversarial attempt reviewed](27-adversarial-attempts-reviewed.md) · [index](../8-any-vs-raster.md)

Run 2026-11-24, 22:56-00:21, `probes/palette/critic_pick.py` (VIEW links, then rgb; out `scratchpad/pick2`). The
deploy chain (A hold1, B coolb1, revise 0.3) drew 8 times on 256 bench windows. Two critics ranked the same draws.
Both are ConvNeXt-T, trained on 2048 training windows against one chain draw each, and kept at their best held AUC
over 4000 steps:
* **links:** sees only A's links (right, down, the diagonals' mean), so it can only judge layout. Held AUC 0.789,
  bench 0.774.
* **rgb:** sees the finished image. Held AUC 0.934, bench 0.908. pick1's shorter fit reached 0.926 held.

The oracle keeps each window's draw nearest its own real in DINO's space. It reads the real, so it is a ceiling for
choosing among 8, not a result. One seed, paired draws:

| arm | DINO FD | CLIP FD | struct AUC | stat_gap | lone | pixel AUC | regions / window |
|---|---|---|---|---|---|---|---|
| control (draw 0) | 5.51 | 2.67 | 0.613 | 0.178 | 0.056 | 0.589 | 268 |
| links best | 6.55 | 2.77 | 0.626 | 0.143 | 0.053 | 0.696 | 258 |
| links worst | 6.00 | 2.70 | 0.686 | 0.212 | 0.065 | 0.713 | 297 |
| **rgb best** | **5.19** | **2.28** | 0.649 | 0.190 | 0.049 | 0.578 | |
| rgb worst | 7.16 | 2.90 | 0.657 | 0.279 | 0.074 | 0.849 | |
| oracle | 4.31 | 2.18 | 0.600 | 0.149 | 0.051 | 0.617 | 246 |

## What it says

* **The 8 draws differ enough to matter:** choosing well among them is worth 1.2 DINO and 0.5 CLIP.
* **The links critic picks worse than no critic.** Its best and its worst both read worse DINO than the control.
  It sees layout only, and a layout tell is weak (AUC 0.79). Applied to every window, its one criterion moves the
  whole set toward a kind of draw that the pixel critic separates more easily (0.589 to 0.696). It leans toward
  fewer regions, as the oracle does (258 against 246), but that is not enough.
* **The stronger RGB critic now gains.** DINO -0.32, inside one read's noise but in the right direction, and CLIP
  -0.39, nearly the oracle's. pick1's weaker fit tied DINO. Struct AUC got worse (0.613 to 0.649): the RGB critic
  ranks on colour and texture first, and the picked layouts are no better.
* So a verdict carries only what its critic sees well, and a critic that sees only part of the image does not give
  a cleaner signal: it gives a weaker one. The tilt that works is the whole image's, and it is still short of the
  oracle by 0.9 DINO.

## pick4: the RGB pick on a second seed

Run 02:03-03:10 (`SEED=1`: fresh training draws, critic and bench draws; out `scratchpad/pick4`). Critic held AUC
0.929, bench 0.914.

| arm | DINO FD | CLIP FD | struct AUC | stat_gap | colour AUC | pixel AUC |
|---|---|---|---|---|---|---|
| control | 5.86 | 2.57 | 0.648 | 0.132 | 0.655 | 0.660 |
| **best** | **5.36** | **2.13** | 0.583 | 0.108 | 0.609 | 0.596 |
| worst | 7.20 | 2.79 | 0.664 | 0.239 | 0.664 | 0.786 |
| oracle | 4.35 | 1.90 | 0.637 | 0.160 | 0.660 | 0.668 |

Over the two seeds the RGB pick reads DINO -0.41 and CLIP -0.42 on average, both seeds in the same direction. That
is just short of the 0.5 bar for selection. Struct AUC moved both ways (worse on seed 0, better on seed 1), so the
pick's gain is not in layout. The oracle reads -1.4 DINO, so the critic finds about a third of what choosing among 8
can buy: its strength is the limit. pick56 trains one critic on both seeds' training draws (4096 each way) and
re-ranks both benches.

## pick56: a critic on twice the draws

Run 04:37-04:57. One RGB critic per bench trains on both seeds' training draws (4096 against 4096, 8000 steps) and
re-ranks that bench's cached draws: pick5 is pick2's bench, pick6 is pick4's.

| bench | critic held / bench AUC | best DINO | best CLIP | before (2048 draws) |
|---|---|---|---|---|
| seed 0 (pick5) | 0.954 / 0.919 | 5.30 | 2.46 | 5.19 / 2.28 |
| seed 1 (pick6) | 0.943 / 0.925 | 5.40 | 2.14 | 5.36 / 2.13 |

Twice the data lifts the critic's AUC by about 0.01-0.02 and the pick not at all (seed 0 is worse, with lone 0.066
against 0.056). The pick's gain sits near -0.4 DINO whatever the critic's AUC from 0.91 to 0.95: an RGB verdict
does not rank what DINO sees beyond that, and more of the same data does not change which tell the critic learns
(learning 17). Selection by this critic is settled at about -0.4.

## ddo_b1: DDO on B, one round

Run 03:10-04:37: B from coolb1, LR 1e-5, tau 0.1, alpha 1, batch 16, on the 2048-draw pool (`scratchpad/ddo_b1`).
d_fake drifted from -1.4 to -5 over the hour and d_real stayed near 0. B alone on the real links: DINO 2.37 to 2.04 at
30 min (the best), stat_gap 0.211 to 0.153, colour AUC 0.613 to 0.586, pixel AUC 0.576 to 0.554; at 60 min DINO had
turned up (2.13) while stat_gap and pixel AUC still fell. The deploy chain under A hold1, 4 seeds, paired with
hold1's read:

| B | DINO FD | CLIP FD | struct AUC | stat_gap | colour AUC | pixel AUC | lone |
|---|---|---|---|---|---|---|---|
| coolb1 | 5.93 | 2.58 | 0.628 | 0.186 | 0.644 | 0.643 | 0.0619 |
| **ddo_b1** | **5.78** | **2.38** | **0.610** | **0.160** | **0.607** | **0.598** | 0.0612 |

Every judge moves the right way, CLIP on all four seeds; DINO gains on three of four (seed 0 +0.07), -0.15 on the
mean, short of the 0.2 bar for a fine-tune. It costs nothing at deploy. The pool was seen about 45 times by the
best checkpoint, and the late turn in DINO is the pool being learned, so ddo_b2 repeats the round on a 6144-draw pool.

## ddo_b2: the same round on a 6144-draw pool

Run 04:57-07:25: 4096 more chain draws (seed 2) joined the pool, the recipe unchanged (`scratchpad/ddo_b2`). B alone:
DINO 1.97 at 30 min (the best; ddo_b1 2.04), 2.26 at 60, so the late turn is not the pool's size. On the chain under
A hold1, 4 seeds:

| B | DINO FD | CLIP FD | struct AUC | stat_gap | colour AUC | pixel AUC | lone |
|---|---|---|---|---|---|---|---|
| coolb1 | 5.93 | 2.58 | 0.628 | 0.186 | 0.644 | 0.643 | 0.0619 |
| **ddo_b2** | **5.59** | **2.37** | **0.610** | **0.156** | **0.609** | **0.603** | 0.0619 |

DINO gains on all four seeds (-0.54, -0.28, -0.31, -0.22), past the 0.2 bar for a fine-tune: **ddo_b2 is the deploy
B.** Round 2 (ddo_b3) draws a fresh pool with ddo_b2 itself and repeats 30 min from it.

## ddo_a2: DDO on A at tau 0.1, closed

Run 07:18-07:57: A from hold1, tau 0.1, LR 1e-5, batch 16, the 6144-draw pool, B coolb1 in its evals. d_fake reached
-10.7 by step 4000: A rated its pool's draws about 1 nat a window less likely than its frozen copy, five times
ddo_a1's move. At 30 min: DINO 5.74 to 8.31, CLIP 2.74 to 3.09, stat_gap 0.168 to 0.248, lone 0.0569 to 0.0630,
link share 0.729 to 0.713 (real 0.722). It is part 27's free-cell case: the cheapest way for A to make its own draws
unlikely is to move every link's rate and scatter lone links, which the judges read as worse. Both taus failed the
same way, so **DDO on A is closed**; A's remaining adversarial form is the positive-only one (todo/210 arm 5).

## pick3: B alone on the real links

Run 00:21-00:34 (`REAL_LINKS=1`, out `scratchpad/pick3`). B coloured the real links 8 times, and the RGB critic
learned the reals against B's colourings: held AUC **0.691**, bench 0.658, against 0.934 for the chain's draws.

| arm | DINO FD | CLIP FD | struct AUC | stat_gap | colour AUC | pixel AUC |
|---|---|---|---|---|---|---|
| control | 2.37 | 0.79 | 0.537 | 0.211 | 0.613 | 0.576 |
| best | 2.30 | 0.78 | 0.497 | 0.119 | 0.596 | 0.509 |
| worst | 2.78 | 1.05 | 0.529 | 0.199 | 0.665 | 0.648 |
| oracle | 1.27 | 0.58 | 0.513 | 0.193 | 0.589 | 0.533 |

Given real links, B's colourings are hard to tell from the data, and its best pick barely moves DINO. So the RGB
critic's 0.93 on the chain's draws is mostly A's links, seen through B's colours. The gain the critic finds is A's,
and DUO on B is not worth its code now. ddo_b1 moves behind ddo_a1.

## What follows

* RL on A by a links verdict is off (todo/210 arm 5): its selection, the RL ceiling, lost.
* The RGB pick holds on two seeds (pick4). A best-of-8 at deploy costs 8x A's draw time, which is the owner's call.
* pick3 asks the same of B alone, and ddo_b1 and ddo_a1 train against the model's own likelihood, which no
  outside critic limits.

next: [A step back on A](29-options-for-a.md)
