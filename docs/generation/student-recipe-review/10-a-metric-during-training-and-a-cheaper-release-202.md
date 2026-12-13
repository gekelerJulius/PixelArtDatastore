# A metric during training, and a cheaper release (2026-10-25)

previous: [Why 15 h was worse than 8 h, and the recipe that fixes it
(2026-10-25)](09-why-15-h-was-worse-than-8-h-and-the-recipe-that-fi.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [Restarts with a falling peak,
and WSD-S adopted (2026-10-25)](11-restarts-with-a-falling-peak-and-wsd-s-adopted-202.md)

The recipe above spends 25% of the card on branches and leaves the trunk with no number. Two things change that.

**The trunk's held-out loss is a metric, and it said the trunk had stopped.** `evaluate()`'s L_S uses fixed images and
fixed noise, so it moves only when the weights do, and it costs nothing. The mean eval loss went 0.1517 at 21,600 s,
0.1444 at 36,000 s, and then 0.1439-0.1447 at every eval to 54,004 s. That is five hours flat, with t = 0.95 getting
worse (0.1467 to 0.1478-0.1490). The 5,400 s decay took it to 0.1408 (0.1407 with the pref mix). That drop is half of
what the trunk gained between 6 h and 10 h. So the eval loss was not uninformative. It was the first sign of the
regression, five hours before the samples showed it. The noise floor at LR 2e-4 had caught up with the progress, and
from about 10 h the constant-LR trunk was either standing still or moving by less than its own jitter. This is the
river-valley picture (Wen et al. 2024, 2410.05192). A high LR still advances along the valley floor while it bounces
across the valley. Only a decay shows whether it advanced. A flat trunk loss does not say which.

**The options, ranked.**

1. *Shorter, sqrt-shaped eval cooldowns* (Hägele et al. 2024, 2405.18392). Their decays recover most of the gain in
   10-20% of the run, and 1 - sqrt beats linear. If 1,800 s does what 5,400 s did, the overhead is 8% instead of
   25%, or a reading every 3 h for the same 25%. The long decay is kept for releases that ship. `COOL_SQRT=1` in
   `probes/student.py`.
2. *Answer whether the trunk still moves.* Run the same short decay off 8 h and 15 h. If they tie, the 2e-4 trunk
   has stalled. Then the fix is a lower plateau LR (a step down to 1e-4, or a bigger batch through accumulation,
   which has the same effect on the noise floor) and not more hours at 2e-4. A lower LR also brings the trunk's
   loss and samples back to meaning something between decays. The cost is slower absorption of corpus changes.
3. *WSD-S* (same paper): keep training from the decayed checkpoint instead of the pre-decay one. The decay then
   counts toward the trunk and nothing is a dead end. The paper's 0.1-1.2B runs match tuned cosine with it. The
   risk is the rewarm. Our warmup reads the step count, so a resume jumps straight back to 2e-4. Test it on one
   release before adopting it.
4. *Averaging instead of decay* (SWA, EMA, PMA 2505.12082). Ruled out here by measurement. Sigma 0.05 and 0.10
   recovered at most a third of the regression, and the cooldown's own EMA was worse than its raw weights (0.759
   against 0.665).

**The gate** (`scratchpad/chain_gate.sh`) runs 1,800 s 1-sqrt decays off `repa_54k` (15 h) and `last_36k` (8 h) on the
repaired corpus, then resumes the cycle. g15 is benched against `cool_r`, which ran before the corpus repair, so the
corpus is a known confound. g8 is benched against g15. The two arms cost 1 h of card.
