# § 14hi. A cohort stop saves 6.3% of the cards: only two decks have a bar the interval settles (2026-10-08)

TODO entry 124. The proposal was to skip a `/label` cohort once a peeked
interval over its answers puts the bound on one side of its bar, with a fixed
look schedule (a look every 25 cards) and a stricter level per look. The
kill-gate the entry set for itself is a replay of the finished cohorts in
`answers` in dealt order, no cards: the stop must reach the same verdict on all
of them and save ≥ 25% of their cards; under 10% the entry is dropped.

**It saves 6.31% [5.33%, 7.39%]** — 141 of the 2,236 cards in the four
finished bar-bearing cohorts. The upper bound is under the 10% that drops the
entry, so nothing was wired: no bar in `browse_label.QUEUE`, no stop, no test.

| cohort | cards | bar | full deck | stop | saved |
|---|---|---|---|---|---|
| 59's gate cohort (`v2:gate`, 2026-09-15) | 104 | not-pixel share ≥ 0.95 | clears, lb 0.965 | clears at look 100 | 4 (3.8%) |
| 76's cohort 2 (`v4:gate`, 2026-09-25) | 360 | band-weighted loss ≤ 0.05 | bound [0.0256, 0.0987] straddles | no stop at any look | 0 |
| 100's uniform band (`reask:medium`, 2026-09-27) | 162 | flip ≤ 0.03 | fails, 14/162 [0.048, 0.141] | fails at look 25 | 137 (84.6%) |
| 96's readgate deck (`f:pref`) | 1,610 | share(4-5) ≤ 0.02 | bound straddles | no stop at any look | 0 |

Agreement with the full deck: **4/4, bound [0.398, 1.0]** — the stop is not
wrong, it is late, and on the two cohorts holding the most cards it never
fires. Over every answer in the log the saved share is 141/171,904 = **0.0008
[0.00069, 0.00097]** across 16 decks.

**Why the two big cohorts never stop.** A band-weighted loss and a 2% rule are
bars a 95% interval straddles at every n the deck reaches: 76's loss bound
[0.0256, 0.0987] crosses 0.05 at the deck's own end, so no earlier look can
settle it, and 96's 2% rule sits inside the noise of a 1,610-card deck. A
cohort only saves cards when its bar is far from the point estimate — 100's
flip bar (0.03) against a 8.6% rate, and 59's 0.95 floor against 104/104. The
entry's own example (0 losses settles `loss <= 0.05` at n = 72) is the nominal
95% one-sided interval; at Pocock's K = 5 level the same bar needs **n = 95**,
so the look schedule costs more than the entry assumed.

**The levels, computed rather than quoted.** Pocock's level per look from the
Armitage-McPherson-Rowe recursion over the Brownian density (t_k = k/K,
correlation sqrt(t_i/t_j)), checked against `multivariate_normal.cdf` and a
400k Monte Carlo: K1 0.0500, K2 0.0294, K3 0.0222, K4 0.0183, K5 0.0158, K6
0.0142, K7 0.0129, K8 0.0121. The entry's "0.0158 for four looks" is the K = 5
level; four looks is 0.0182.

**Three traps the replay walked into and named in its comments.** A band pool
is already a fraction of `pixpop`: dividing by `pixpop` again put 76's loss
bound at ~1e-7 and stopped that cohort on the first look, saving 335 cards on
a bug. `gate_loss` skips empty bands (`if n:`), and a stop must keep every band
in the sum at rate 1, because cohort 2 never samples the bands below 0.05
(0.33% of `pixpop`). `medium.lost_art(hm, at)` returns the folded head string,
not a bool.

Script: `probes/cohort_stop.py` (`pocock`, `verdict`, `share`, `loss`,
`replay`, `band_pools`, `gate_rows`, `flip_rows`, `cohorts`). Read-only over
`answers`, `image_facts` and `images`.
