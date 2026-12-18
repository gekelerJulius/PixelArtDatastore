# Learnings: sampling and the draw

[index](../learnings.md) · previous: [designing](3-designing.md) · next: [critics](5-critics.md)

- **14. Judge at T 1.0, and sweep only close calls.** Routine evals hold each stage's T and cfg fixed, at 1.0 for the
  stage judged, because that is the model's own distribution. When two candidates differ by less than T moves the
  metric (about 3 FD32), sweep each to its best, choose on one seed set and report on another. Cool by part, not by
  stage: the prior's plan cells at T 0.8 and A at T 0.9, each for the first 30% only, read DINO 7.50 against
  10.07 uncooled and kept the colours. Cooled palette slots lose colours (13 against 20.4), and a logit bias in
  the cold phase shatters regions. [8](../palette-index/coarse-to-fine/8-any-vs-raster.md)
- **44. When no temperature matches two statistics at once, stop sweeping and train.** One temperature moves all of a
  sampler's statistics along one curve. The scene prior's plans matched the real code count at T 0.85 and the
  real smoothness at 0.95, never both. The codes sit in the wrong places, which is a joint error the model must
  learn.
  [19](../palette-index/coarse-to-fine/8-any-vs-raster/19-prior-palette-plan-cooling-and-a-s-regions.md)
- **54. In an AR draw, put what cooling would shrink before what you cool.** The AR scene prior drew its palette last,
  after cells at T 0.8, and its draws lost colours (stat_gap 0.36). Drawn first (arp3), the palette read 0.21 with
  DINO tied, on all six seeds. A later token conditions on cooled ones and inherits their narrowness.
  [25](../palette-index/coarse-to-fine/8-any-vs-raster/25-an-autoregressive-prior.md)
- **21. Parallel draws of a relation break its logic.** A's cuts sit inside joined regions 17-23% of the time (real
  0%). Enforcing the relation exactly flips over-merge to over-split, so calibrate the marginals as well. A raster
  AR breaks it too (rule 65).
  [13](../palette-index/coarse-to-fine/8-any-vs-raster/13-draw-steps-and-link-logic.md)
- **40. Judge a sampler change on the metric the critics read, at the stage where the error is made.** Draw order moves
  an error count, not the distribution. A slow-start ramp cut A's contradictions by 19%, and every order still drew
  107-145 regions against 173.6 real. The leak cut removed 35% of contradictions and still lost FD. Part 15 had
  dropped slow-start schedules on late contradictions. Read on A+B FD after the ladder placed the error early,
  every slow start beat linear, u² by a third (DINO FD 11.5 to 7.8). (This rule absorbs 38.)
  [15](../palette-index/coarse-to-fine/8-any-vs-raster/15-a-to-840-draw-order-and-the-oracle.md),
  [17](../palette-index/coarse-to-fine/8-any-vs-raster/17-the-link-ladder.md)
- **49. Let a masked model revise its committed tokens in place, by its own disagreement.** Each step, A's draw
  re-reads every committed link and flips one it now gives below 0.3: DINO FD 6.67 to 6.10, at no draw cost. Above
  0.3 the struct critic sees it, and re-hiding and redrawing scatters lone pixels. Training A to revise, on random
  flips or on its own guesses, made every judge worse in 30 min. Revision stays a draw-time rule.
  [23](../palette-index/coarse-to-fine/8-any-vs-raster/23-width-and-revision.md)
- **56. Before you buy draw time, check that the sampler is what fails, and tune each stage's steps on its own.**
  hold1 at 2048 steps read 5.74 DINO against 5.93 at 512 on four seeds, which is inside the noise, with CLIP and
  struct worse. An older A had gained 2.6 from the same doubling. Once revision and a slow early schedule are in,
  a masked model's remaining gap is its conditional. B is best at 8-16 steps and loses 0.6 DINO FD at 256. (This
  rule absorbs the second rule 20, whose "A gains to 2048 steps" no longer holds.)
  [26](../palette-index/coarse-to-fine/8-any-vs-raster/26-where-a-s-gap-is.md),
  [13](../palette-index/coarse-to-fine/8-any-vs-raster/13-draw-steps-and-link-logic.md)
- **70. A self-conditioned masked draw's map is an iterative solver: its worth is the coherence of the commits, and
  the first few percent of commits fix the layout.** One pass gives per-link marginals that blend layouts. Iterating
  on its own map compounds the leaning into one layout, sharper than the evidence (+0.09 bits) and no more right per
  link. Dropped once, it rebuilds from the commits within 0.009 agreement. By 1.6% committed, branches of one draw
  agree 0.766 against 0.674 for independent draws, and by 6% half the way to full. So the tie-break is the first
  commits, drawn at 0.5-0.7 bits a link. A fix for the layout acts there (the seed), not on the step count.
  [32](../palette-index/coarse-to-fine/8-any-vs-raster/32-what-the-carried-map-does.md)
- **73. A masked model's one-pass guess cannot choose what to revise, and block redraws in drawn context cost.** Read
  from its surround, A disagrees more with a real cell's links than with its own draw's (top 8: 0.918 against 0.866),
  because one pass blends layouts and real detail is what it cannot predict. Redrawing 4 random 16 px cells of a
  finished draw cost 0.87 DINO on 4 of 4 seeds, although A fills the same holes as well as real given real context.
  A selector for revision must know what A does not, and a whole-window critic's 16 px map did not: its cells read
  7.60 against random's 7.70, both worse than no revision (6.83).
  [33](../palette-index/coarse-to-fine/8-any-vs-raster/33-on-policy-reads-and-the-coarse-code.md)
- **74. Cool a stage whose inputs settle its answer: its spread is model error. Guard the colour statistics.** B, given
  A's regions and the window's palette, drew DINO 3.87 at T 0.3 against 5.68 at 1.0, better on 4/4 seeds and held out.
  Its CE is best at T 0.8, so B is calibrated, and the gain is the draw's. At T 1.0 it paints 1.6 times the real
  share in rare colours; by 0.5 the share is real. Below 0.5 whole colours vanish (20.0 a window at 0.3, 22.6 real)
  and stat_gap, struct and stroke turn worse while DINO keeps falling. A stage whose minority choice is the content
  (A's cuts) loses detail when cooled.
  [34](../palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
- **76. A masked model commits in an order it was trained on.** A was trained on uniformly random masks. On top of
  B 0.3, surest-first collapsed to flat fields (DINO 15.86 against 3.87); with Gumbel noise it kept the region count
  and changed the subjects (+1.42), raster order collapsed worse (36.15), centre-out read +2.34 and far-apart-first
  +0.31, all worse on 4/4 seeds. A fixed order hands A contexts it never saw: surest-first gives every easy join and
  no cut, raster gives only the rows above. Train the order before drawing in it.
  [34](../palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
- **77. Caption guidance on the scene prior pays to 2 and overshoots by 3, and the palette carries the cost.** On
  the deploy chain, guidance 1.5 on the AR prior's cells and palette read -0.28 DINO on 4/4 seeds and brought
  stat_gap to the real-input level; 2 read +0.21 and 3 +2.66, busier plans and more lone pixels. Caption top5 rose
  37% (unguided) to 51%, 56% and 57%: identity saturates at 2 while DINO keeps paying. The palette's weight carries
  most of the overshoot (palette 3 +1.95, cells 3 +0.56) and the stat_gap fix, and guiding the cells alone loses 6
  points of identity. Weight both alike; deploy takes 2. Cooling the cells to T 0.7 lost (+0.38).
  [35](../palette-index/coarse-to-fine/8-any-vs-raster/35-caption-guidance-on-the-prior.md)
- **80. Before tuning a masked draw's start, complete from a few real tokens.** one3_s at 180 min, given its real
  palette and 1% of the real pixels at random places, drew sprites in place and at 5% pine tiers, brick courses and
  clouds (0.80 of pixels equal to the real); from its own start it drew blobs at every schedule, and a slower start
  only grew the blobs (0.23 to 0.14 equal). Its local structure was learned; a real 1% carries a layout its own
  first draws do not. No schedule supplies that: a jointly drawn plan does.
  [38](../palette-index/coarse-to-fine/8-any-vs-raster/38-one3-draws-and-its-start.md)
- **81. Settle the palette before the pixels, and read lone1 beside the clear share.** In one3, a palette committed
  on the plain clock ahead of a slow pixel start (ps 2) made coherent regions (lone1 0.074); tied to the pixels as
  training ties them, the same start read 0.356 with the colours off the row. A cooled tail (temperature 1 to 0.6)
  then brings lone1 to the reals' level. Cooling the whole draw or a steeper start drives lone1 to 0 by emptying the
  canvas, so a lone-pixel share needs the transparent share next to it.
  [38](../palette-index/coarse-to-fine/8-any-vs-raster/38-one3-draws-and-its-start.md)
- **83. Don't cool a code group whose empty class is its biggest: an unsure cell turns empty.** one3_pyr's plan levels
  hold 1024 codes and CLEAR, and CLEAR is the single biggest class. At T 0.7 the plan's near-empty draws of full
  reals rose from 13 to 20 of 128, and the drawn 16 x 16 CLEAR share from 0.39 to 0.50 (real 0.43). At T 1.0 the
  shares match the real at every level. Rule 14's minority loss, seen from the other side.
  [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md)
- **87. Don't revise a many-class group by a fixed probability cut: the one empty class absorbs the redraws.** A
  committed plan code (of 1024) redrawn below 0.3 rarely holds 0.3, while CLEAR does once its neighbours are CLEAR:
  near-empty draws went from 3 to 61 of 128, CLEAR at 2 x 2 from 0.13 to 0.94. Rule 49's cut came from a group of a
  few classes; cut relative to the top choice or exempt the empty class.
  [39](../palette-index/coarse-to-fine/8-any-vs-raster/39-the-plan-pyramid.md)
- **92. A carried self-conditioning map can cost at every step count: read it against carry off at equal steps.**
  one3_pyr7s at 1140 train-min: carry off 32.8 DINO at 32 steps, 28.3 at 128; carry on 38.9, 34.3 and 33.5 at 32,
  128 and 512. A map made exactly as training makes it, a fresh first pass at each step's own state, read 35.5;
  moving the map halfway to uniform read worse (43.0 at 32 steps, 39.5 at 128). More steps help with the map off
  as much as with it on. A's carried map paid (rule 48) after far longer training; re-read as the run trains.
  [41](../palette-index/coarse-to-fine/8-any-vs-raster/41-captions-and-the-carried-map.md)
- **94. Spend a masked draw's passes where its context is thin, not by entropy; what parallel commits still share is
  too small for a head.** On one3_pyr13's teacher-forced contexts (32 rows, counted per row), an entropy budget paced
  to about 128 passes (eb32, 141) committed with twice the cross-half dependence of the fixed slow start at 128
  (s128p2): 30.3 nats an image against 14.1. s128p2's 14.1 is 0.5% of the pixel CE, half of it between adjacent
  pixels, so a learned dependence head has about 7 nats an image to win. Real dependence is under 4% of the
  summed-entropy bound, so a budget sized as an error bound is far stricter than needed. Most of the dependence is in
  the first commits: a short warm-up cut eb8's by 60%. A fixed budget at a cap dumps the rest on its last pass (lone
  pixels .14 against .01 to .04). A budget's passes vary by row: count them per row, never from a pooled step size,
  which first read the budget as a tenth of the dependence. Compare commit rules at the same temperature for the
  same share committed: a slide keyed to the bare share ran eb32 hotter than s128p2 (.80 against .73), and it lost
  with four times the lone pixels. Matched, it still lost to s128p2 on own (−.023 [−.042, −.005]) and lone (+.032
  [+.021, +.047]). [43](../palette-index/coarse-to-fine/8-any-vs-raster/43-the-pixel-commit-rule.md)
- **95. A masked model's own draw compounds its doubt over the first half, and keeps pixels it later rejects.** On
  one3_pyr13 (2970 train-min, real plan and palette given, s32p2), the pixel model's summed entropy on its own partial
  images was 1.7 times that on the real image's (+3,218 nats an image [+817, +6,084]). Per row the ratio grew from
  1.56 in the first tenth of the order to about 2.9 by the middle, and held there (log ratio of the last fifth over
  the first +.48 [+.04, +.97]). Pooled sums hide the growth, because busy rows with small ratios dominate them. The
  finished draw, re-scored in a fresh order, reads CE over H 1.10 [1.04, 1.18] against .96 on reals: some committed
  pixels are unlikely given the whole image. Training on its own guesses lost (rule 26), so correct at draw time: hide
  such pixels again and redraw them with the context drawn since (ReMDM), choosing them as rule 87 says. Hiding
  committed pixels again at random, about twice each and at no extra passes (`Draw.remask` 2), raised own over the
  same fixed schedule by +.014 [+.002, +.025] on the L5 ladder (32 rows), and tied the slow start s128p4 within ±.019.
  It cut the finished draws' rescored CE over H from 1.09 to 1.05 (log −.041 [−.056, −.026]), about a third of the way
  to real's .97. Adding the slow start on top (remask 2 on s128p4) moved own by no more than ±.017 and lost mrr to
  remask 2 alone (−.102 [−.205, −.009]): once early commits can be taken back, committing fewer of them early buys
  nothing more. Remasking four times instead of two took a further 30% of the lone pixels (−.0055 [−.0086, −.0029])
  and gave nothing on own (−.007 [−.018, +.003]).
  [43](../palette-index/coarse-to-fine/8-any-vs-raster/43-the-pixel-commit-rule.md)
