# Restarts with a falling peak, and WSD-S adopted (2026-10-25)

previous: [A metric during training, and a cheaper release
(2026-10-25)](10-a-metric-during-training-and-a-cheaper-release-202.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [Guidance scale and
noise-split sampling are not a lever (2026-10-25)](12-guidance-scale-and-noise-split-sampling-are-not-a.md)

The owner asked whether a step schedule with restarts fits: decay to a floor, jump back up to a peak lower than the
last one, and repeat, to get the low-LR gain and escape local minima. The shape is SGDR's warm restarts
(1608.03983) with a decaying peak. The literature keeps half of it.

* *Not the minima.* Gotmare et al. (1810.13243) looked for the escape and did not find it. The river-valley account
  (2410.05192) fits our trunk's numbers better: the high-LR time advances along the valley, and a decay only shows
  how far it got. A restart brings the bounce back and keeps the advance.
* *Not the slow decay.* Cyclic cosine loses to WSD-S by 4e-2 loss at 0.6B in the same paper, and the authors trace it
  to the hours spent at middling LR, not to the spikes. WSD-S decays for about 10% of the run and jumps straight back
  to the same peak. At 0.1B and 25k steps plain WSD won, so a smaller model is the case where WSD-S can lose.
* *Rewarming costs something.* Ibrahim et al. (2403.08763) see a loss jump and some forgetting even when the data does
  not change, and recovery takes a while. That is the risk to watch in the release-to-release bench.
* *The falling peak* is option 2 above, applied once per cycle. It is right only if the trunk has stalled at 2e-4,
  which the gate's g8-against-g15 bench decides.

**What fits here** is the WSD-S half. Each release becomes trunk time instead of a dead-end branch, so nothing is
spent on the metric, and a release every 3.5 h costs what one every 6.5 h did. `REWARM_S` in `probes/student.py`
ramps the LR back up after a resume. Our decay goes to 0 and the paper's stops at 0.1x, and the warmup reads the step
count, so without the ramp a resume jumped from 0 straight to 2e-4. `scratchpad/chain_wsds.sh` runs it: 3 h at the
peak, a 1,800 s sqrt release with the pref mix, the release copied back as the trunk, and each release benched
against the last one and against `cool_r`. `scratchpad/release.env` is re-read each cycle, so the cooldown length
and `TRUNK_EXTRA="LR=..."` (the falling peak) change without a restart. There is no constant-trunk control arm. If
the releases stop improving, the fallback is the old constant trunk with branches.
