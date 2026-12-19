# 214. A on its own draws: a guarded yardstick, why GRPO's long runs lose, and critic revision

* **Status quo** - hold1 reads 6.79 DINO (8 seeds, bmshare1 best, revise 0.3). Training A on its own loss no longer
  moves it: zctl1, zcool1's cooldown and deepz1 ([todo/213](213-deep-map-training-with-the-seed.md)) tied or lost.
  Each beat hold1 in DINO only at a cost another critic sees. GRPO on whole draws (`pad.gen.edgecol.grpo`, I14) is the
  one route that beat it on DINO:

  | run | updates | 8-seed DINO | stroke | pixel | link share (real 0.722) |
  |---|---|---|---|---|---|
  | hold1 | 0 | 6.792 | 0.636 | 0.738 | 0.724 |
  | grpo1 last | 30 | 6.396 | 0.677 | 0.688 | 0.735 |
  | grpo2 last | 116 | 6.595 | 0.627 | 0.669 | 0.743 |

  grpo3 (w_share 60) read 6.33 / 6.59 / 7.52 at 30 / 60 / 120 min on one seed, while pixel AUC rose 0.68 → 0.81. It
  was stopped at update 133 for grpo4.
* **Improvement** - three arms.
  1. **A guarded multi-seed yardstick** (done 2026-12-08).
     * The problem: one seed's DINO swings by about 0.8, and the gains sought are 0.2-0.5. In four runs best.pt stayed
       at step 0.
     * The fix: `eval.guarded` reads several seeds. best.pt follows the mean DINO, but only while pixel, stroke and
       struct AUC (+0.03), link share (±0.02) and regions (-5%) hold against the run's own step-0 read. It is used by
       `grpo.py` (4 seeds) and by `train.py --guard`.
     * `eval.evaluate` now also reports regions a window (real 149.3).
     * Bug found: grpo1-3's in-run evals drew with revise 0, while the updates and the 8-seed reads used 0.3. So their
       curves, best.pt and the link-share brake read another draw. Fixed.
  2. **Why GRPO's short runs read better than its long ones.**
     * Candidates:
       * the curves were noise on the wrong draw (arm 1);
       * the refitted critic is exploited, so draws improve against a moving critic but not a fixed one;
       * link share or regions drift;
       * the early gain itself is noise (grpo1 against grpo2 per seed: 6 of 8).
     * grpo4 is grpo3's recipe with guarded 4-seed evals on the deploy draw, the step-0 critic frozen beside the live
       one (its logit is logged each update as `critic0`), and EMA snapshots every 10 updates.
     * Yardstick: the guarded curve with its standard error. If the live critic's logit falls while critic0's does not,
       that is exploitation.
  3. **Critic revision** (`probes/palette/critic_revise.py`).
     * The hole test says A fills 16 px holes as real (C2ST 0.502) given real context. The error is at layout scale,
       and the draw ends short on regions (138 against 149).
     * A ConvNeXt critic map (4 × 4 cells of 16 px) picks the worst cell of a finished draw, and A redraws it in its
       own context. This runs 4 rounds against random cells and against none, on 4 seeds paired.
     * Rule: critic beats random by 0.2 DINO with regions toward real's means a trained revision is worth building.
       critic ≈ random < none means more iteration helps but the choice does not. No gain means own context is the
       problem.
* **Code ready** - yes (2026-12-08): `eval.guarded` / `ref_metrics` / `GUARDS`, `grpo.py --eval-seeds --snap-every`
  with critic0, `draw_a(init=)`, `evaluate(links=)`, `critic_revise.py`. Tests:
  `test_guards_break_on_the_other_critics`, `test_init_gives_the_known_links`.
* **Time** - crev1 about 1 card-h; grpo4 parked.
* **Results (2026-12-08)**, in
  [part 33](../docs/generation/palette-index/coarse-to-fine/8-any-vs-raster/33-on-policy-reads-and-the-coarse-code.md).
  * **Arm 2 is answered without grpo4** (parked by the owner, `scratchpad/queue_grpo4_parked.sh`).
    * grpo3 on 8 seeds: update 29 ties hold1 (6.740 against 6.792), and update 133 reads 6.967.
    * The short-run gain was the revise-0 curve plus noise.
    * Over a long run the pixel critic, which is not in the reward, agrees with GRPO (0.664, the best of any A), while
      DINO slips 0.2 and link share drifts to 0.734.
    * GRPO with a local critic buys local realism and erodes layout.
  * **Regions on the deploy draw:** hold1 145.4 against real 149.3 (8 seeds, 136-160 a seed), not part 32's 138.
  * **Arm 3, block redraws:** random cells cost 0.87 DINO (7.698 against 6.828, worse on 4 of 4 seeds) while regions
    move to real (147.5). Critic cells tie random (7.604, regions 146.2) and lose to none on 4 of 4 seeds:
    arm 3 closes (2026-12-08).
  * **Single links chosen by A, refuted on CPU** (`probes/palette/flip_gate.py`). A's one-pass disagreement is
    stronger on real links than on its draws (top 8: 0.918 against 0.866).
  * **Not built: the per-link critic** (owner). It was to follow only if critic cells beat random; a 16 px map that
    cannot localise leaves a per-link one less signal. The coarse code (todo/215, cq1) is the next bet.
