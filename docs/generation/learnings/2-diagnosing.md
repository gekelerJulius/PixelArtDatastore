# Learnings: diagnosing a gap

[index](../learnings.md) · previous: [measuring](1-measuring.md) · next: [designing](3-designing.md)

- **6. Feed each stage the real input before you redesign the chain or blame the stage upstream.** G9 kept 0.975 of
  the variety, L2 kept 0.65, and L4 halved it again. B on the real links read DINO FD 27.6 uncorrected, as bad as
  on A's links (28.3), so B's error had hidden A's. (This rule absorbs half of 37.)
  [5](../palette-index/coarse-to-fine/5-l4-and-l2.md),
  [15](../palette-index/coarse-to-fine/8-any-vs-raster/15-a-to-840-draw-order-and-the-oracle.md)
- **34. A repair or a finish hides an error.** Score with and without it, each against its own baseline, and track
  the rate it fixes. The finish alone moved reals by pixel +0.165 and SigLIP +0.155. `draw_c` took B from 27.6 to
  7.1 DINO and hid A's 6.4. A's contradictions fell from 0.229 to 0.140 over 720 train-minutes. (This rule absorbs
  5 and the other half of 37.) [paradigm](../paradigm.md),
  [14](../palette-index/coarse-to-fine/8-any-vs-raster/14-a-to-720-and-the-tells.md),
  [15](../palette-index/coarse-to-fine/8-any-vs-raster/15-a-to-840-draw-order-and-the-oracle.md)
- **7. Check that a condition is read before you tune anything that relies on it.** A shuffled condition sat within
  0.1-1.5% of the true one at every stage, and three "ignored conditions" were pairing bugs. A condition the
  stage's input already carries is not read: L2's SigLIP vector moved held-out loss by 0.01%. A small gap alone
  does not mean unread, because CE drops only by the condition's few bits. So score adherence on the draws, as a
  trend, once objects are drawn. [palette-index](../palette-index.md),
  [8](../palette-index/coarse-to-fine/8-any-vs-raster.md)
- **8. Count each stage's card share and steps before you blame its design.** L2 had 7k steps against L4's 33.5k,
  and evaluation took 20% of the card against a budget of 10%.
  [6](../palette-index/coarse-to-fine/6-chain-review.md)
- **10. A short run's tie does not rule out capacity, data or a text encoder.** A bigger student, 1.6x the data and a
  4B text encoder all tied, and A at twice the width (59.5M, a function-preserving fork) tied at 73 train-min. Each
  was a fine-tune or a fork read within hours. Image generators are widely reported to learn colour and texture
  first and coherent objects and caption following last, and a larger net learns faster per step, so an early tie
  understates it. (Owner 2026-12-14: the earlier wording, "not the lever", over-read these ties.)
  - While the draws still move, train on (88) and judge these levers once they stop. one3_pyr13 moved over 5k
    steps near 1620 train-min: cap DINO 33.6 to 30.1, cap_follow_top5 0.048 to 0.071 (real 0.43).
  - A tie at length is still a verdict. Caption following also needs a condition that is read (7).
  [time-budget](../time-budget.md), [moonshots](../moonshots.md)
- **33. Bin a generator's error by the content's detail before you blame capacity.** Links drawn from a 4x4 plan
  track each window's detail at only +0.35. The flattest windows get 2.4x their regions and the densest 0.42x.
  [12](../palette-index/coarse-to-fine/8-any-vs-raster/12-model-state-and-options.md)
- **39. Read the oracle gap, and ladder against an oracle stage, before choosing a fix.** (This rule
  absorbs 23.)
  - Giving A a share of the real links and letting it draw the rest put 70% of its FD gap in the first 30% of its
    draw.
  - The per-window join share was already right with 10% given, while FD had closed only 16%. So a share input
    would have fixed a number the critics do not read.
  - Real plans had led drawn ones by only about 0.02 of a 0.13 struct_auc gap.
  - Compare like with like: the "over-joining" was drawn right and down links against all four real kinds.
  [17](../palette-index/coarse-to-fine/8-any-vs-raster/17-the-link-ladder.md),
  [6](../palette-index/coarse-to-fine/8-any-vs-raster/06-the-64-px-stage.md)
- **51. Matching a statistic is not matching the image.** Before you build a deploy source for an input, run the
  input as an oracle, and a tie ends it. (This rule absorbs 9.) Three cases:
  - Given the real lone-pixel share, A tracked each window's speck count far better (r 0.63 to 0.85), and the
    judges tied to the hundredth (DINO 5.93 both).
  - A prior sampler that matched the real plan statistics moved no pixel AUC.
  - A post-process matched every named statistic, and SigLIP stayed put.
  [24](../palette-index/coarse-to-fine/8-any-vs-raster/24-detail-and-belief.md),
  [where-we-stand](../where-we-stand.md)
- **96. Re-run the oracle ladder when the condition or its ruler changes.** On one3_pyr13's vector caption (reals
  .438) the real plan and palette bought no caption following, which put the gap in the pixel stage. The words
  model, read on its sentence (reals .859), put 86% of the follow gap in the drawn palette: L4 .129, L5 .438, L0
  .078. Its held palette CE gains 0.05 nats from the sentence, against 1.3 at the first plan level.
  [todo 222](../../../todo/222-every-word-into-the-model.md)
- **52. Read the deploy chain, not only the stage.** A gained 1.3 DINO on real plans and palettes over three days.
  The chain on the scene prior's plans and palettes read the same before and after (6.99 / 7.04, then
  6.97 / 6.98). Again 2026-12-10 (chain4): the bench went 5.83 to 3.72 in two weeks and the chain on the prior's
  inputs 6.40 to 5.35; it had gone unread for 16 days.
  [24](../palette-index/coarse-to-fine/8-any-vs-raster/24-detail-and-belief.md),
  [34](../palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
- **25. Held-out CE does not show a free-running draw's errors.** Teacher forcing hands the model the true context, so
  judge on
  free-running draws, and test a plan by giving the stage a real one. (This rule absorbs 20.)
  - L4's CE was flat for 11 h while its draws held no objects.
  - At 64 px, the bottom quarter's edge CE was lower than the top's (1.08 against 1.21), while the draws lost
    16-27% of the reals' colour changes there.
  - 1.6x the data moved CE from 0.5075 to 0.4958 and moved the draws not at all.
  [4](../palette-index/coarse-to-fine/8-any-vs-raster/04-review-l4-cannot-plan-objects.md),
  [7](../palette-index/coarse-to-fine/8-any-vs-raster/07-exposure-bias.md)
- **60. A's remaining error is invisible to every one-step test, and shows only across the draw.** An LSD head taught
  the trunk region shape (probe R² 0.30-0.84 to 0.62-0.97) and moved nothing in the draws. hold1 already matches
  the reals' 13x13 shape statistics, and its gap is at region scale: 143 regions against 149. On true context,
  hold1 and lsd1 are calibrated alike at 50, 90 and 99% hidden.
  [29](../palette-index/coarse-to-fine/8-any-vs-raster/29-options-for-a.md)
- **27. Audit each loss term's gradient on a shared trunk, and A/B an auxiliary head from one checkpoint at equal
  train time.** The editor's gradient was 5x the pixel loss's and nearly all noise. A CE trend across resumes is
  not evidence: each resume had thrown the EMA away, which faked a plateau and then a recovery.
  [7](../palette-index/coarse-to-fine/8-any-vs-raster/07-exposure-bias.md)
- **68. Redraw real holes of growing size to find the scale of a generator's error.** Keep everything real but one
  square hole, redraw it, and judge it against the real window. The smallest hole the judge catches is the scale
  where the model errs, and model size moves it: hold1 is caught only at 32 px (C2ST 0.521, under-cut 9%), and an
  A at 1/17 the size from 8 px (0.596 at 32 px). A random-share ladder never separates those scales.
  [09](../idea-survey/09-the-gap-audited-2026-12-06.md)
- **69. A lost arm is a clue, not a verdict: before you drop an idea, list why that run could have lost with the idea
  still right.** Check whether it was too short for a new input to be learned, and whether the stop signal scored the
  old task. Look for confounds: data reuse, teacher-forced inputs the deploy never gives, a target at odds with the
  input. Then either name the variant that removes them, or write down why none can. deep1 and chain1 had read as
  "A cannot be trained on its own map". Re-read, deep1 had stopped at 60 min on a first-guess BCE, with real commits
  and a target that can disagree with the map's choice. chain1 had overfit on 32-fold reuse. Retried with the seed
  (todo/213). (Owner, 2026-12-06.)
  [32](../palette-index/coarse-to-fine/8-any-vs-raster/32-what-the-carried-map-does.md)
- **71. Before adding range to a net, check the reach it has and whether it fails given real context.** A's every
  block already attends over the whole window, and it fills real 32 px holes at C2ST 0.521. Its layout error is
  the draw's early, context-free steps, where the lever is quality at high hide rates (size, the seed), not reach.
  [32](../palette-index/coarse-to-fine/8-any-vs-raster/32-what-the-carried-map-does.md)
- **75. After a large change downstream, re-judge the upstream knobs: a win may have been paying for the stage you
  just fixed.** At B T 1.0, A T 0.9 read -0.43 DINO and pow:3 -0.24; on top of B T 0.3 they read +0.29 and +0.02.
  Cooled, A joins more (link share 0.745 against 0.726, real 0.722): figures lose interior lines, which hid B's
  wrong colours inside them; once B stopped painting those, the lost lines were a pure loss. Stack wins only after
  reading each one on the new chain.
  [34](../palette-index/coarse-to-fine/8-any-vs-raster/34-b-cooled-and-the-sampler-resweep.md)
- **100. A plateau that survives a decay to 0, with the batch near its critical size, is the net's: read the noise
  scale before buying steps or batch.** After run3 the words model's draw metrics and held CE sat flat for 1,080
  train-min (follow top5 +.005 [−.025, +.034] per 1,000 train-min); run4's decay to 0 moved none of it. B_simple
  read 71 (≥ 33) at run5's constant LR against a batch of 64, and at run4's annealed end the mean gradient was below
  what 128 rows resolve (B ≥ 266). Train and held CE sat together. [todo
  222](../../../todo/222-every-word-into-the-model/02-the-plateau.md)
