# 211. A tiny A, and the hole test: is A's gap capacity, its local drawing, or its whole draw?

* **Status quo** - Deploy A is hold1: 15.9M params, DINO FD 5.80 and pixel AUC 0.589 on the real plan. It is about
  2.4-2.85 DINO over the new-scene floor on the deploy chain. A plan cannot close the rest: an oracle layout buys at
  most ~1-1.3 DINO and none of the pixel tell (learning 67). No read has ever said whether A's error is capacity, its
  local conditionals, or drift across its own draw
  ([idea-survey 09](../docs/generation/idea-survey/09-the-gap-audited-2026-12-06.md)).
* **Improvement** - Two reads pick the next line of work on A. This entry fixes nothing by itself.
  * **The tiny A:** d 96, w 24, depth 6, 0.94M params (1/17 of hold1), from scratch on `edgecol_a.toml`, read on the
    deploy eval (8 seeds 100-800, bmshare1 B, revise 0.3) against hold1.
    * Within 0.5 DINO of hold1 with the pixel AUC no worse than 0.02: capacity is ruled out.
    * Over 1.5 DINO worse: a quarter-size A next, then a larger one.
  * **The hole test:** a real window's links kept everywhere except one square hole (4, 8, 16, 32 px) on a boundary;
    A redraws only the hole, B paints it, and the hole is judged against the real window.
    * A small hole caught: A's local conditionals are wrong (a representation fix, I6).
    * Only big holes caught: the draw compounds (I14).
* **Code ready** - yes, both queued on 2026-12-06.
  * The tiny A is recipe overrides only, in `scratchpad/queue_tiny.sh`.
  * The hole test is `draw_a(..., known=)`: preset real links that revision leaves alone, with
    `tests/test_gen_edgecol.py::test_known_links_stay_real` and the goldens unchanged.
  * Its probe is [`probes/palette/hole_ladder.py`](../probes/palette/hole_ladder.py), queued as
    `scratchpad/queue_hole.sh` after the reads.
  * Smoke on hold1 (one seed, 8 px, 512 holes): the noise control is caught at C2ST 0.785, and hold1's holes read 0.506
    against a floor of 0.507. That is too few holes to call.
* **Time** - the tiny A: 2.5 train-h at constant LR 1e-3, a 30-min cooldown fork, then about 40 card-min of reads.
  At 10.4 steps/s and batch 32 the card is 94% busy; larger batches and `torch.compile` were measured and gain
  nothing worth a change. The hole test: about 2 h of code and about 1 card-h for hold1 and the tiny A.

## Notes

* **The tiny A's LR is 1e-3, not hold1's 3e-4.** A quarter-width net under Adam takes about 4x the LR (muP), and an
  under-trained tiny net would read as "capacity matters" when it does not.
* **hold1's lineage is not a clean curve to compare against.** It ran links_mdm from scratch, then an RP=3 fork
  (`linksrp3`, 541 train-min), then `cool1` and then `hold1`, and the recipe changed along the way. So the comparison
  is the final deploy read, not equal train-minutes.
* **Throughput, measured on 2026-12-06** (tiny A, batch 32):
  * data + plan 52 ms and net 49 ms a step;
  * flat at 316-340 windows/s from batch 32 to 256, at 93-94% GPU utilisation;
  * `torch.compile` +6%.

  The DINOv3 planner is the same cost hold1 paid. It cannot be cached, because crops are random.

## Results (2026-12-06)

* **The B was not the deploy B.** Both reads ran on `bmshare1/best.pt`, not the deploy `last.pt` with merge on. There
  hold1 reads 6.79 DINO / pixel 0.738, not 5.80 / 0.589. The comparison is paired, so the verdicts stand.
* **The tiny A** (`scratchpad/tinya1c`, 8 seeds): DINO 15.96, CLIP 6.49, pixel 0.934, struct 0.743, bce50 0.0721,
  against hold1's 6.79, 2.82, 0.738, 0.667 and 0.0566. That is 9.2 DINO worse, so the rule says a quarter-size A next.
* **The hole test** (`probes/palette/hole_ladder.py`, `scratchpad/hole/*`, C2ST with 95% CI, floor about 0.50):

  | hole | hold1 | tiny A | cut, hold1 / tiny / real |
  |---|---|---|---|
  | 4 px | 0.503 | 0.497 | 0.453 / 0.435 / 0.462 |
  | 8 px | 0.499 | 0.507 [0.501, 0.512] | 0.416 / 0.394 / 0.422 |
  | 16 px | 0.502 | 0.546 [0.536, 0.558] | 0.394 / 0.344 / 0.396 |
  | 32 px | 0.521 [0.512, 0.531] | 0.596 [0.579, 0.613] | 0.329 / 0.242 / 0.360 |

  * hold1: small holes pass and only 32 px is caught. So its error is at layout scale, and it grows within one
    hole's own draw (the rule's compounding case).
  * The tiny A is caught from 8 px, and fails the same way, by under-cutting. 17x the parameters moved the scale
    where A is caught up by two hole sizes and cut its 32 px excess from 0.097 to 0.022. So capacity matters up to
    hold1, and whether it still matters above is open: wide1 (part 23) tied, but it was a 73-min widen fork.
* **Next:** the own-draw (I14) line has failed every time (idea-survey 09), so the compounding branch goes to
  [212](212-a-whole-window-seed.md), a trained layout choice. The quarter-size A follows it to place the curve.

## eqtime: hold1's size at the tiny A's train-minutes (2026-12-07)

`links2c/at120.pt` (15.9M, 120 train-min) on bmshare1, 4 seeds: DINO 11.41, pixel 0.865, bce50 0.0682. Hole test
C2ST 0.564 at 16 px and 0.590 at 32 px, against the tiny A's 0.546 / 0.596. At equal train-minutes the 17x larger A is
no better at holes, so most of the gap to hold1 is training time. Caveat: at120 is a Nov 19 run on an older recipe, and
it draws 45-50 cuts a 1k hidden links inside one region (hold1 0.2-0.6, tiny A 0.5-2), so it is not a clean twin.
tinyfull (the tiny A on a plateau LR schedule) reads 11.43 at 240 train-min on one seed.

## tinyfull: the tiny A on a plateau schedule (2026-12-07)

`scratchpad/tinyfull` forks tinya1 (150 min at 1e-3) with LR x0.3 on a held-BCE plateau; it stopped once the LR fell
under 1e-5, at about 430 train-min. Reads on bmshare1, 8 seeds:

| checkpoint | DINO | link share (real 0.722) | lone1 | bce50 |
|---|---|---|---|---|
| best (360 min) | 10.68 | 0.723 | 0.062 | 0.0668 |
| last (~430 min) | 12.54 | 0.683 | 0.098 | 0.0663 |

* **The stop signal and the draw diverged.** The held BCE kept falling (0.4082 to 0.4081), yet last is worse than
  best on all 8 seeds: it under-cuts and strays. The same gap as part 32's: the held BCE scores one pass, not a draw.
* **Hole test on best.pt:** 16 px C2ST 0.536 [0.528, 0.545] (tinya1c 0.546, eqtime 0.564, hold1 0.502), with open
  cuts nearly gone (1.4 a 1k). 32 px C2ST 0.619 [0.604, 0.639] (tinya1c 0.596, eqtime 0.590, hold1 0.521): cut 0.220
  against 0.360 real and regions_px 0.037 against 0.068, so big holes are filled with about half the regions.
  More training helped small holes and hurt the layout-scale ones.
* **Reading:** 10.68 is the limit of this schedule at ~430 train-min, not of the net. The regular A's plateaus broke
  with more training more than once, so longer training (a constant LR, or a restart) stays an open confound for any
  verdict on the tiny A's size. It is not a deploy candidate either way.
