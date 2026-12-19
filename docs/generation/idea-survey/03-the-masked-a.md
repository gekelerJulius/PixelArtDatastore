# The masked A (hold1): guidance, energies and samplers

[index](../idea-survey.md) · previous: [the AR A](02-the-ar-a.md) · next: [training on whole
draws](04-training-on-whole-draws.md)

hold1's sampler is tuned, and more steps tie (learning 56). The ideas here change what the draw is steered by, not
how many steps it takes. I9 and I10 need no training.

## I9. Autoguidance with a weaker A (Karras et al. 2024)

**Source.** Guide a model with a weaker version of itself: logits = bad + w·(good − bad). A weaker model trained on
the same task makes the same errors, only larger. Extrapolating away from it removes the direction of those errors
and keeps variety, where CFG narrows it. It was tried here only on Iris against SigLIP (todo/160, todo/174: no
help), a different model and judge. It has never been run on A or B.

**Adapted.** The guide is any A with hold1's inputs that is worse in the same ways. In order of preference:

* an early hold1 checkpoint (60-120 train-min), if one was kept;
* a pre-cooldown hold1;
* a 2x-narrower A trained 1 h.

Apply it to the link logits at each step, and keep the carried soft map from the good model only. The masked
guidance papers ([2506.10971](https://arxiv.org/abs/2506.10971), [2507.08965](https://arxiv.org/abs/2507.08965))
find that guidance acts mostly early in a masked draw and is better scheduled than constant. The ladder puts 70% of
A's gap in the first 30% of the draw (learning 39), so guide only that first 30%.

**Rules.** Learning 14: sweep w at T 1, choosing on one seed set and reporting on another. Read the link share and
the region count beside the judges, because guidance moves rates (learning 61's warning, for logits).

**Gate.** w ∈ {1.3, 1.6, 2.0}, early-only and constant, on seeds 100-400, then 500-800 for the best. **Cost** 1-2 h
of code (a second net in `draw.py`, behind a knob), about 2x draw time while guided. **Odds** 25% for -0.2 to -0.5
DINO. A regression to the mean detail level (learning 33) is the kind of error autoguidance is said to fix.

## I10. Plan guidance on hold1 (free if the plan is dropped in training)

`probes/palette/plan_cfg.py` (2026-11-21) wrote plan CFG for the older `links_mdm3` A, from part 19's finding that
A does not fully draw what its plan says (region maps 0.80 under the DINO probe with the real plan). I found no
recorded result for it. On the raster stage, pcfg 1.5 led and then tied (part 06), but that was a different model.
If hold1's recipe drops the plan (`plan_drop`), plan CFG on hold1 is one read. **Gate:** pcfg 1.25 and 1.5,
early-only as in I9, 4 seeds. **Odds** 15%. Run it in the same session as I9, since they share the code path.

## I11. The AR's likelihood as a judge of hold1's draws (EDLM)

**Source.** EDLM ([2410.21357](https://arxiv.org/abs/2410.21357)) puts a residual energy over a masked diffusion's
parallel draws. An AR's likelihood serves as that energy, and importance-resampling k candidates by exp(−E) recovers
the joint that the factorised steps lose. A small k already gave a clear gain.

**Adapted.** arl1 assigns an exact log-likelihood to any link map, including hold1's. AR models often score well and
sample badly, because exposure bias hits the draw and not the likelihood. So arl1 may know hold1's tell even though
its own draws are poor.

**Gate (CPU or card minutes, no training).** Per-token NLL under arl1 for hold1's saved draws against held real
windows on the same plans. Read the AUC of NLL as a draw-vs-real classifier, and its rank correlation with the RGB
critic. Then pick by arl1 NLL in hold1's best-of-8 (pick7's draws are saved) and compare with the RGB pick
(-0.83).

**What it decides.** An AUC above 0.8 and a pick that pays make arl1 a usable energy for I13 and a teacher for part
4's on-policy distillation. Best-of-k at deploy stays the owner's call. **Odds** 35% that the AUC is above 0.8.

## I12. Twisted SMC with a critic on the carried soft map (draw time, the owner's call)

**Source.** Test-time SMC for discrete diffusion ([2505.22524](https://arxiv.org/abs/2505.22524)) and particle
Gibbs ([2507.08390](https://arxiv.org/abs/2507.08390)) beat best-of-n at equal particles, and FK steering
([2501.06848](https://arxiv.org/abs/2501.06848)) is already cited here. A 2026 closed-form analysis (NeurIPS 2026,
"How reliable are intermediate rewards for SMC-based guidance in masked discrete diffusion models?") warns that
scoring partial states through samples from the factorised marginals works poorly.

**Adapted.** hold1's carried soft map is a better partial state than a factorised sample, since it carries doubt
(learning 55). Score it with a critic trained on soft maps of real windows at the same hidden share, which is cheap
to make. Resample 4 particles at 10, 20 and 30% of the draw, where the error is made. Unlike todo/207's draft
particles, the weights come from a whole-image judge, not from A itself (learning 56: particles that only re-sample
spend time). **Odds** 30% for -0.4 at 4x draw time. It is a deploy option, not a fix to A.

## I13. Swendsen-Wang region moves under an energy (draw time, the owner's call)

**Source.** Swendsen-Wang cuts (Barbu and Zhu 2003-2005; Tu 2005) sample partitions by turning bonds off at random,
taking a connected component, and relabelling or merging it as a whole, with a Metropolis-Hastings accept. The
bonds here are A's links, and the moves are whole regions: the scale of A's error.

**Adapted.** After hold1's draw, propose moves with bond probabilities taken from hold1's own link probabilities:
merge a region into a neighbour, or split it along its weakest bonds. Accept under an energy that sees regions,
such as arl's log-likelihood (if I11 says it ranks) or a critic. In stationary form this targets p_A·exp(E), like
learning 30's tilt.

**Owner rule.** As a post-process it is a correction, which is ruled out as the fix. It earns a place only as a
diagnostic of how far region-scale moves alone go, and then as a teacher for part 4. **Odds** 20%.

## Closed, with the evidence

* **Uniform or mixed noise (GIDD [2503.04482](https://arxiv.org/abs/2503.04482), Duo II
  [2602.21185](https://arxiv.org/abs/2602.21185), SCDD [2603.02230](https://arxiv.org/abs/2603.02230)).** These
  train a model to revise its committed tokens. Learning 49 measured exactly this for A: random flips taught
  smoothing, and self-drawn flips (rev3) were worse still. Revision stays a draw-time rule. Overturning it needs a
  corruption that looks like A's own region-scale errors. That is I4's idea, moved to the AR, where targets can be
  re-quantised.
* **A learned unmasking order (P2 [2502.03540](https://arxiv.org/abs/2502.03540), Where-to-Unmask
  [2602.09501](https://arxiv.org/abs/2602.09501)).** Learning 40 (draw order moves an error count, not the
  distribution) and the any-order tie at 2048 steps (part 29) close it for hold1.
* **One-step distillation (Di[M]O [2503.15457](https://arxiv.org/abs/2503.15457), fixed-point
  [2605.21484](https://arxiv.org/abs/2605.21484)).** These buy speed, not quality, and A's draw time is not the
  limit. Keep them for after the gap closes.
