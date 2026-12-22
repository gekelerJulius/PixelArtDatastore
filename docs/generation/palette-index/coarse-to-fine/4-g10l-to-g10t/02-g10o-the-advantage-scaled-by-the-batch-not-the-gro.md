# G10o: the advantage scaled by the batch, not the group (queue22)

previous: [G10l: the coarse map at 4 px (todo/198's ceiling),
2026-11-13](01-g10l-the-coarse-map-at-4-px-todo-198-s-ceiling-202.md) · part 2 of [Coarse to fine, part 4: G10l to G10t:
structure, PG and the sampler's own states (2026-11-13)](../4-g10l-to-g10t.md) · next: [G10s: training on the sampler's
own states (queue26)](03-g10s-training-on-the-sampler-s-own-states-queue26.md)

G10n from G10j's EMA again, with `PG_ADV=batch`. The advantage is still the group-centred verdict, but it is divided
by the std over all 16 draws (Dr. GRPO, Liu et al. 2025, drops the per-group std for the same bias). A group whose
draws the critic cannot tell apart now gets almost no push, and a group with a real difference gets one in
proportion.

**Expectation:** advantages shrink where `spread` is low, so the drift is slower than G10n's. Bench lone cells stay
within 0.01 of the reals' through two hours (checked with `bench_lone.py` at each eval if the backstop is quiet).
Raw struct_auc and named_auc drift down from G10j's 0.942 / 0.792, as G10n's step-300 weights did before the speckle
(0.886 at 1 px, named_auc 0.664).

**Next steps by outcome:**
* Speckle stays away and the judges improve: keep training, then raise PGW to 0.3.
* Speckle returns: the noise is in the estimator itself, not the scaling. Next are larger groups (`PG_G` 8) and a KL
  term to G10j's EMA (RLHF's reference anchor).
* No speckle and no movement: the push is now too small. Raise PGW to 0.3-1.

**Result: the speckle came back on the same clock.** At step 150, stray cells were 0.058 against the reals' 0.057. At
step
300 they were 0.191 and at step 350 0.301, and the backstop stopped the run at 0.163 against 0.045. Its raw suite at
the stop: stat_gap 0.935 (worst stat `hf`, the high-frequency energy speckle adds), FD32 35.4, struct 0.944. The
step-150 raw suite had been the best raw point of the series: stat_gap 0.392, named_auc 0.655, FD32 30.6, struct
0.933. Its EMA barely moved (struct 0.943, named 0.778). So rescaling the advantage did not change *when* the speckle
starts: step ~300 in G10n and in G10o. Over the same steps the trunk's REPA cosine fell from 0.77 to 0.64. That
points to drift in the trunk, and the push is only one candidate for it. The warm restart is another: a fresh Adam
state with the LR still warming up to 3e-4.

### G10p: the control, no push (queue23)

G10o with `PGW=0`. The draws, the critic refits and the stray-cell count are all the same; only the push is zero. It
answers the one question the next fix depends on.

**Expectation:** stray cells stay at the reals' level past step 400 (the push is the cause), 70%.

**Next steps by outcome:**
* Clean past 400: the push makes the speckle. Next is G10q = G10o + `PG_KL` (new flag, KL(m || EMA) on the states
  the push acts on; the EMA is still G10j to struct 0.943, and it costs one forward pass and no memory). Start at
  `PG_KL=1` and watch the `kl` column.
* Speckles anyway: the CE fine-tune of the restart makes it, and the PG results so far are confounded. Next is a
  restart with the saved Adam state of G10j (or a lower LR), before any further PG run.

**Result: clean without the push.** Stray cells stayed at the reals' level through step 450 (0.046 against 0.048;
G10o was at 0.30 by step 350), and REPA cos held at 0.75-0.78. Its first EMA suite was G10j's own (struct 0.942,
named 0.797, FD32 32.4). So the push makes the speckle, and the restart does not. G10q (queue24) is G10o plus
`PG_KL=1`.

### G10q: the push with a KL anchor to the EMA (queue24)

**Expectation:** the `kl` column stays small (<0.05 a cell) and stray cells stay within 1.5x the reals' past step
400, while the raw suite keeps G10o's step-150 gains (stat_gap ~0.4, FD32 ~30.6). 55%.

**Next steps by outcome:**
* Clean and the gains hold: train on; at two clean evals, raise PGW to 0.3 with the same anchor.
* Clean, no gains (the anchor eats the push): PG_KL 0.3.
* Speckles anyway: the push's direction itself is the problem, not its size. Next is a critic that sees per-cell
  noise as a feature (a stray-cell penalty in the reward, or groups of 8 so the advantage is not noise).

**Result at the second eval (step ~560): the anchor delays the speckle, it does not stop it.** It was clean through
step 500 (lone 0.035 against 0.040, kl <= 0.046), but at step 550 stray cells were 0.075 against 0.049, kl 0.078, and
the raw held-out loss had jumped from 0.7955 to 0.8349. Raw suite: stat_gap 0.369, named 0.709, FD32 31.7, struct
0.946. The EMA was unchanged from G10j (struct 0.943, FD32 31.1, named 0.776). At the first eval (step ~150), G10q's
raw suite was within the noise of the no-push control: FD32 30.4 against 30.6, struct 0.939 against 0.939.

**What all four push runs say.** The critic ranks speckle as fake (crit_pref, G10n), and the push makes speckle
anyway, under group std, batch std and a KL anchor. The no-push control does not speckle. The common factor is the
negative half of the advantage. Pushing a pick's log p down does not move its mass to a better pick; it spreads the
mass over every other slot of the cell. That raises the per-cell entropy, and independent per-cell sampling turns
entropy into stray cells. The raw held-out loss rising with the speckle fits flatter conditionals.

### G10r: push only the better draws (queue25, chained after queue24)

G10q with `PG_ADV=pos`: the batch-scaled advantage is clipped at 0, so only the draws the critic rates above their
group's mean are pushed up. This is reward-filtered self-training (RAFT, Dong et al. 2023; ReST, Gulcehre et al.
2023). It can only sharpen the conditionals, never flatten them. The KL anchor stays.

**Expectation:** stray cells stay at the reals' level and the raw held-out loss stays within 0.005 of 0.795 through
two evals. Whether the judges move is the open question: the positive half alone carries half the signal. 50%.

**Next steps by outcome:**
* Clean and the judges improve: train on, then PGW 0.3.
* Clean and nothing moves: the critic's verdict at this resolution has nothing left to teach a model already at
  G10j's EMA. Then step back: the remaining gap is not a per-cell problem, and the next lever is the representation
  or the sampler (for example the CONF draw order), not the reward.
* Speckles anyway: the speckle is not entropy, and the KL to a frozen copy of G10j (not the drifting EMA) is next.

**G10q, steps 600-900 and its end.** The spike passed: stray cells were back at or under the reals' from step 600
(0.036 against 0.044 at 850), and kl rose to 0.11 and fell to 0.004. So the anchor pulled the drift back, rather than
only slowing it. But the third eval (step ~900) had no gains. Raw: stat_gap 0.809, named 0.821, FD32 32.2, struct
0.941, held-out 0.842. EMA: struct 0.946, FD32 31.3, named 0.776, held-out 0.7958 (G10j 0.7948). Stopped for G10r
(owner, 2026-11-13).

**G10r, first two evals.** Step ~150: raw struct 0.932, stat_gap 0.934, named 0.813, held-out 0.7951; EMA 0.944 /
FD32 31.4 / named 0.795. Step ~560: the same spike as G10q at the same step (lone 0.070 against 0.049, kl 0.234,
raw held-out 0.8262), so a positive-only push drifts too, and the entropy story is at best half of it. But the EMA moved
the right way on all
three judges for the first time: struct 0.938, FD32 30.9, named 0.772 (G10j 0.942 / 31.9 / 0.792). It sits at
the edge of the EMA range of G10o-G10q (0.942-0.948, 31.1-32.4, 0.776-0.797), so it is a weak signal and not a
result. Kept running, because G10q recovered from the same spike. Third eval decides.

**G10r, third eval (step ~950): the hint did not hold.** Raw: struct 0.949, FD32 32.4, named 0.765, stat_gap 0.530,
held-out 0.8306. EMA: struct 0.940, FD32 31.4, named 0.770, stat_gap 0.621, held-out 0.7958 (G10j 0.942 / 31.9 /
0.792 / 0.593 / 0.7948). Every number is inside the EMA range of G10o-G10q. Like G10q, it recovered from its spike
(lone 0.025 against 0.036 at step 900).

**Where the PG line stands.** Over five variants (G10m-G10r) the push either speckled or, once anchored, held the
EMA at G10j's numbers within noise for ~1 h of training. The critic stays ahead (cacc 0.8-1.0), so the verdict exists.
It does not turn into a better model at PGW 0.1 under a KL anchor. A larger push speckles. So the critic's per-window
verdict, through this estimator, is not the lever that closes the gap. G10r keeps the card while the step-back review
picks the next lever.

### What could still stop G10r learning the data (review, 2026-11-13)

After five PG runs that did not move the EMA, the review traced what the model sees at the steps where the sampler
decides the hard cells. `scratchpad/mask_shift.py` (CPU, G10j best.pt EMA, 32 bench windows, `mask_shift.out`): the
same real windows, the same t, and the same committed share. The committed cells are chosen either uniformly at
random, as CLEAN trains, or by the model's own confidence, as CONF draws. "Hard" cells are the ones the confidence
order leaves open, and both arms are scored on the same hard cells.

| committed share (t) | hard-cell acc, random context | hard-cell acc, confident context | reading its own x_t |
|---|---|---|---|
| 0.50 (0.39) | 0.546 | 0.436 | 0.101 |
| 0.80 (0.67) | 0.391 | 0.304 | 0.148 |
| 0.95 (0.89) | 0.378 | 0.360 | **0.396** |

1. **Training never shows the steps where the sampler decides the hard cells.**
   * *Evidence:* at the last steps, the model does worse on the hard cells than the nearest slot to its own noisy
     input (0.360 against 0.396). Mid-draw, the confidence-ordered context costs 0.09-0.11 accuracy on the same
     cells. The sampler commits the hardest ~12% of cells at t > 0.8 (the cosine count reaches 0.88 at that step).
     Training puts 4.5% of steps there (SHIFT 3, TMIX 0.2), and on half of those CLEAN's mask is random, so a hard
     cell is open with its easy neighbours committed in almost no training step.
   * *Mechanism:* the outlines and details are drawn in a regime the loss barely visits. There the model has not
     learned to read its own input or a flat committed surround, so it repeats the surround. This is the CONF /
     random / CBAR dial above, and the last review's point 1, given a cause.
   * *Fix:* train on the sampler's own states. On CLEAN's steps, draw the sampler step i in proportion to the cells
     it commits (the `pstep` weights PG already uses), set t = tgrid[i], and commit the top share of cells by a no-grad
     pass's own max log p. That is CONF's ranking without the truth. (`CLEAN=2`; plain CLEAN stays.)
   * *Cost:* ~20 lines, plus one no-grad forward on half the steps (~+20% a step). Warm start from G10j, ~2 h card.
   * *Yardstick:* mask_shift's hard-cell accuracy at 0.95 rises well past reading its own input (> 0.5), then the
     suite's
     struct_auc and the strokes.
2. **PG gives one scalar to ~1000 cell decisions a window.**
   * *Evidence:* the critic computes a 16x16 map of verdicts and then averages it into one logit (`critic()`).
     Every committed pick in a window gets the same advantage, so a good outline and a stray cell in the same window
     are pushed together. The five runs either drifted on that noise (speckle) or, once anchored, did nothing.
   * *Fix:* a dense reward. Take the map before the pool (PatchGAN, Isola et al. 2017), centre each region over the
     group's draws, and weight each cell's log p by its own region's advantage. That is a ~256x smaller credit
     set a scalar.
   * *Cost:* ~15 lines. Warm start, ~1.5 h. It ranks below point 1 because it sharpens a push that point 1 may make
     unnecessary.

Looked at and cleared:
* Eval noise: the EMA held struct 0.938-0.948 across five runs that did nothing, so a 0.01+ gain shows.
* Same-step neighbours: CHECK was null.
* The G9 hop: on the real 2 px map it matches 0.717 of pixels with the reals' stats.

The hard cells are also intrinsically hard (p(true) ~0.35 with 95% given). How much of that is palette-slot
ambiguity is not measured here.

Owner's answers: build point 1 now, and build point 2 to follow it. G10r was stopped at step 1250. Its flow loss had
climbed from 0.70 to 1.33 over 250 steps while its critic went back to 100%, and its evals never left G10j's noise band.
