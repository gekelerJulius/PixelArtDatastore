# Why 15 h was worse than 8 h, and the recipe that fixes it (2026-10-25)

previous: [The 8-hour bench, and REPA's switch-off reversed
(2026-10-25)](08-the-8-hour-bench-and-repa-s-switch-off-reversed-20.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [A metric during training, and
a cheaper release (2026-10-25)](10-a-metric-during-training-and-a-cheaper-release-202.md)

**What the draws changed** (`probes/regress_stats.py best_9h repa_54k last_36k`, paired over scene128's 128 jobs,
with 10 h as the control). The 15 h draws are flatter (3x3 fill share +0.053 [+0.038, +0.069]; control +0.016),
more saturated (+0.038 [+0.024, +0.054]), lower in high-frequency energy (-0.012 [-0.021, -0.003]; control
+0.015) and use fewer colours (log -0.092 [-0.141, -0.046]). The key share did not move (+0.004 [-0.014, +0.025]).
The jobs that regressed most are the ones that gained chroma (rho +0.40), saturation (+0.36) and soft edges (+0.29)
and lost hf (-0.26). They are also the ones whose real image is busy (rho -0.37 against the real's flat share). A
CNN trained to tell the 8 h draws from the 15 h ones scored 0.39-0.48: there is no new artefact, just smoother
and brighter versions of the same pictures. That is what a wider average does to drifting weights. So the first
suspect was the EMA.

**The EMA is not it.** EDM2's power average keeps a window that is a fixed share of all training, about 11% at
sigma_rel 0.10. At 15 h that is 1.7 h, and it reaches back across REPA's return at 46.8k s. At t 0.6 its
predictions' hf fell 0.0105 below the raw weights', against 0.0007 at 8 h (`probes/student_guidance.py`). Every
checkpoint was drawn by `probes/student_swap.py` under the same prompts and noise and benched paired:

| arm | pixel_ens | vs 8 h EMA | vs 15 h EMA |
|---|---|---|---|
| 8 h, sigma 0.10 (best_9h) | 0.726 | -- | -0.073 [-0.098, -0.048] |
| 8 h, raw weights | 0.777 | +0.075 [+0.022, +0.131] | +0.003 [-0.048, +0.058] |
| 15 h, sigma 0.10 (repa_54k) | 0.798 | +0.073 [+0.048, +0.098] | -- |
| 15 h, sigma 0.05 | 0.763 | +0.061 [+0.030, +0.095] | -0.012 [-0.037, +0.015] |
| 15 h, raw weights | 0.738 | +0.049 [-0.011, +0.111] | -0.023 [-0.079, +0.035] |
| **15 h + 5,400 s WSD decay, raw** (cool) | **0.665** | -0.030 [-0.084, +0.027] | **-0.102 [-0.155, -0.046]** |

The narrow average and the raw weights recover at most a third of the gap, and neither is significant. The raw
weights did not regress at all: 0.777 at 8 h, 0.738 at 15 h. What changed is that averaging helped at 8 h
(-0.075 against raw) and stopped helping by 15 h. A constant LR keeps the iterate on its noise floor, and how much an
average of it is worth depends on where the floor happens to wander. The 8 h EMA was a good draw, not a level the
run later lost. The decay is what EDM2 paired its average with and what MiniCPM's WSD exists for: 1.5 h of LR
falling to zero gave the best checkpoint the run has made, past the 8 h one, and from weights that were no better
than 8 h's.

**The recipe.** The trunk stays at constant LR, REPA on, so it can always be resumed. It is never sampled for a
release. Every 6 h of train time a 5,400 s WSD branch forks off it, and the branch is the release and the number
quoted (`scratchpad/chain_cycle.sh`). Costs: a branch is 1.5 h of card per 6 h of trunk (25%), and it is a dead end,
because training on from a decayed checkpoint means rewarming the LR and losing the gain. What it buys: a release
that is at least as good as anything the trunk has passed, plus a trend that can be read, because each release is
compared with the last. The trunk's EMA says little about the samples, but its eval loss shows when it stalls (next
section). A fixed
half-life EMA (EMA_HL) was written and removed unused: sigma 0.05 bought -0.012 [-0.037, +0.015], and nothing
supports a knob for it.

**What a release is.** The branch's raw weights, not its average. The cooldown's sigma 0.10 EMA scored 0.759
against the raw weights' 0.665, because the average still holds the pre-decay weights. At 8 h the order was the
reverse (sigma 0.10 0.726, 0.05 0.734, raw 0.777). **With the pref mix** (half of each draw from rows the refit
taste head puts at >= 3.5, `chain_coolpref.sh`): +0.007 [-0.033, +0.047] on scene128 against the plain cooldown,
equivalent within a third of the regression, and -0.039 [-0.082, +0.003] on pref128's high-pref reals. On pref128 that
is -0.069 [-0.129, -0.010] against the 15 h trunk, where the plain cooldown was -0.030 [-0.080, +0.020]. The mix
costs nothing measurable and leans toward what the owner rates, so the releases use it (`scratchpad/release.env`).
