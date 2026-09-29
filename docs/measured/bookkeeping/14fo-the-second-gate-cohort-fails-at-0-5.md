## 14fo. The second `:gate` cohort fails at 0.5 and clears at 0.45, and its pixilart reads 4.7x the first

*2026-09-29, `probes/gate_cohorts.py`. Entry 76.*

The 360 cards dealt on 2026-09-25 (40 per EDGES band over 0.05-0.5, the same
v4 round) are all answered. They are scored the way `gate_loss` scores the
pool: each band's 95% upper bound on pixel art, times the band's live
population, over `_pixpop` (5.79M). Bands under 0.05, which cohort two never
dealt, borrow cohort one's rate.

| cut | cohort one ub share | cohort two ub share |
|---|---|---|
| 0.30 | 0.0097 | 0.0259 |
| 0.40 | 0.0166 | 0.0395 |
| **0.45** | 0.0199 | **0.0475** |
| **0.50** | 0.0233 | **0.0532** (fails `LOSS` 0.05) |

**One cohort is a measurement and two is a rule, and the two disagree.** Over
0.05-0.5, cohort one reads 310/2,202 pixel art, 14.1% [12.7, 15.6]. Cohort
two reads 113/360, **31.4% [26.6, 36.5]**, and is flat across the bands. The
source mix does not explain it. Pixilart alone went from **22/355, 6.2%
[3.9, 9.2]** in cohort one to **98/335, 29.3% [24.4, 34.4]** in cohort two,
with the same round, the same bands and the same source. Two things did
change:

* **The population.** Cohort two was drawn from what the gate holds back
  *after* the 2026-09-22 fire, which is arrivals since then (the live pool
  under 0.5 is ~660k again). Cohort one was drawn from the corpus before it.
* **The answer date.** Cohort one was answered 2026-09-21/22 and cohort two
  2026-09-28/29. Twenty of cohort one's gate cards happen to have been
  re-asked since, and 2 of their 17 "not pixel art" answers came back pixel
  art. That is too few to tell drift from noise.

The test that tells them apart is dealt: 100 blind re-asks of cohort one's
pixilart gate cards (band `gate1:pixilart`, seed 76, at the front of
`/label?q=again`). If they come back near 29% pixel art, the owner's standard
moved, § 14ej's 4.52% understates what the fire lost, and the fire's pixilart
retirements are worth a restore pass. If they come back near 6%, the arrivals
are different, and a standing rule would cut at 0.45 on this read.

Nothing was armed or retired. `medium.RETIRE` stays 0.5 for the one fire it
recorded, and the gate does not run per round. The 200 fresh `:random` cards
that fix `_pixpop`'s denominator are still unanswered, so every share above
is still measured against the old, pre-borderline denominator.
