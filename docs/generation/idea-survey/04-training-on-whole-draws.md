# Training on whole draws: GRPO, SCST, RTB and on-policy distillation

[index](../idea-survey.md) · previous: [the masked A](03-the-masked-a.md) · next: [new
representations](05-new-representations.md)

Learning 60 says A's error exists only across its own draw. Every training route tried on A so far has learned on
teacher-forced masks:

* the BCE, LSD and MALIS losses, on real windows;
* RAFT and refit, on picked draws re-masked at random;
* DDO, through a one-step ratio on a pool.

So none of them saw the states A's draw visits. The routes below train on those states, with a whole-image verdict
(learning 17), never a gradient.

## I14. GRPO on hold1, on its own trajectories (Mask-GRPO, MaskGRPO, Co-GRPO)

**Sources.** Mask-GRPO ([2510.13418](https://arxiv.org/abs/2510.13418)) is the first GRPO for masked image
generators: it redefines the transition probability of an unmasking step and gains on Show-o. MaskGRPO (ICLR
2026, [2510.02880](https://arxiv.org/abs/2510.02880)) works around the intractable importance ratio of
non-autoregressive draws and reports twice the RL gain. Co-GRPO ([2512.22288](https://arxiv.org/abs/2512.22288))
treats the model and its inference schedule as one decision process. A March 2026 survey
([2603.06623](https://arxiv.org/abs/2603.06623)) finds that schedules and masking policies dominate the outcome.

**Adapted.**

* **Actions.** Each step's committed links (and revision's flips) are the actions. log π is the sum of
  log p(value) over a step's commits, given that step's state: the known links plus the carried soft map.
* **Storage.** Store the masks and soft maps at 16 sampled steps of each 512-step draw. Re-run hold1 on those
  steps only, weighted as Mask-GRPO does.
* **Groups.** 8 draws per (plan, palette), and B (bmshare1, frozen) paints each draw.
* **Reward.** The RGB critic's logit on the painted window. That is pick7's critic (AUC 0.93), and it is neither
  DINO nor CLIP (learning 18). The advantage is the group-relative z-score.

**Why it is not RAFT or DDO again.**

* RAFT trained the picked draws' links as if they were real, at random masks: states the draw never visits. It
  also had no negative term.
* DDO's ratio was one-step and teacher-forced, so the drawn rate slipped past a rate hold (learning 59).
* Here the gradient lives on the visited states, with negatives. A drawn statistic (the per-window link share and
  region count against the plan's real target) can go into the reward as a penalty. Measured on the draws
  themselves, it binds, where ddo_a3's teacher-forced hold did not.

**Learning 57's three conditions.**

1. **A brake.** KL to frozen hold1 on each sampled step's commits, and LR 1e-5.
2. **A critic that keeps learning.** Refit the RGB critic on the latest draws every few updates.
3. **No free cell.** The reward is whole-window, so one flipped link pays only if the painted image moves.

Credit is spread over about 16k links a window, so the variance is the risk. Groups of 8 and the region-count
penalty limit it.

**Gate.** A 2 card-h run, then the paired read on seeds 100-800 against hold1 + bmshare1, with a paired visual
sheet. Stop at once if the link share leaves 0.722 ± 0.01.

**Cost.** About 1 day of code. VRAM: hold1 at batch 32 with 16 stored steps should fit, but measure it (cap about
10.7 GB). **Odds** 30% for -0.3 to -1.0 DINO, the only training route on hold1 with that ceiling.

**Code (2026-11-29).** `pad/gen/edgecol/grpo.py`, recipe `pad/gen/recipes/edgecol_grpo.toml`. The re-run of a
recorded step replays the draw's RNG state, so regfeat's region ids match and log p is the draw's own forward
(`tests/test_gen_edgecol_grpo.py`). Revision's flips are thresholds, so they are the environment, not actions.
Two choices differ from the plan above. The LR is 2e-5, because a night holds about 300 updates of 64 draws. The
share band is centred on the run's own step-0 read, because hold1's seed-0 share already sits 0.008 off the real
one. First run: the night of 2026-11-30.

## I15. Self-critical sequence training (SCST) or GRPO on the AR A

**Source.** MIXER (Ranzato et al. 2016) and SCST (Rennie et al. 2017) fixed seq2seq exposure bias by RL on the
model's own rollouts, and SCST's baseline is the model's own greedy draw. GRPO's group mean is the same idea. An AR
is the case RLHF was built for: one teacher-forced pass over a drawn window gives every token's exact log-prob.

**Adapted.** The same reward, critic refresh and KL brake as I14, on arl2 (I1) rather than arl1. A step is much
cheaper than in I14: no stored states, one forward pass over the drawn tokens. Exposure bias is the AR's measured
failure (learning 25, part 31), and on-policy RL is the textbook cure for it.

**When.** After I1-I4 bring arl within about 3 DINO of hold1. RL polishes and does not rescue a 2.7x gap.
**Odds** 35% for -1 DINO or more from there.

## I16. DPO on the AR from ranked pools (cheap and offline)

**Source.** DPO (Rafailov et al. 2023) and its diffusion form (Wallace et al. 2024) need a likelihood ratio on
chosen and rejected samples. For a masked model that ratio is an ELBO surrogate, which is teacher-forced again. For
an AR it is exact.

**Adapted.** Draw k = 8 per plan from arl2, rank them with the RGB critic, form (best, worst) pairs, and train with
the DPO loss against frozen arl2 at β about 0.1. It uses the same draws a best-of-8 read makes, so it runs between
I15's online rounds or instead of them. **Rules:** unlike RAFT it pushes the rejected draw down too, and it trains
on whole-window log-likelihoods, not re-masks. **Odds** 25%. **Cost:** half a day.

## I17. Reward-tilted fine-tuning with trajectory balance (RTB, Trust-PCL)

**Source.** Relative trajectory balance ([2405.20971](https://arxiv.org/abs/2405.20971)) trains a diffusion model
toward p_ref·exp(r/β), and it ran on discrete diffusion. It is Trust-PCL, a KL-regularised RL method, up to a
constant ([2509.01632](https://arxiv.org/abs/2509.01632)). f-trajectory balance
([2605.15417](https://arxiv.org/abs/2605.15417)) widens the divergence.

**Adapted.** For the AR the loss is (log Z + log p_θ(x) − log p_ref(x) − r(x)/β)² over draws, reals and hold1's
draws: it is off-policy, so any of them can feed it. It targets the tilt exactly, which keeps variety that GRPO's
mode-seeking can lose. **Use it** if I15 lowers stat_gap variety or the colour count, the scene prior's known
failure under cooling (learning 54). **Odds** as I15, slower.

## I18. On-policy distillation, hold1 into the AR (GKD)

**Source.** Generalised knowledge distillation (Agarwal et al. 2024): the student samples, and the teacher gives
the target distribution at the student's own prefixes. The student learns to continue from its own mistakes,
which is exposure bias's cure without a reward.

**Adapted.** arl draws a window. At 32 random cut points t, hold1 is shown the prefix (links before t known, the
rest hidden) and gives p(token t | prefix) as its four link marginals, renormalised under I1's mask. arl trains
on KL to that.

**The caveat to check first (CPU).** Raster-prefix masks are far from hold1's training masks. Read hold1's
calibration on them, as learning 60's test did at random masks, before trusting it as a teacher. The ceiling is
hold1's conditionals, which are good. hold1's draw is what is bad, and the AR's sequential draw is what this keeps.
**Odds** 20%. **Cost:** 1 day.
