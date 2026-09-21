## 76. Fire the medium gate at 0.15, once 10,800 cards are answered

* **Status quo** - the criterion is rewritten and dry-runs clean, and the
  only thing between here and 804,296 retirements is a labelling session that
  is **already dealt**. `medium.RETIRE = 0.15` / `LOSS = 0.05`;
  `pad medium --retire-gate` reads 127,595 pixel art lost at the 95% upper
  bound = **2.01% of the corpus's, against a 5% budget**
  (docs/measured/bookkeeping.md § 14eb). `GATE = 0.05` stays what it was, the
  captioners' skip, measured for its own question.
* **Improvement** - retire everything under `RETIRE` and keep the gate
  standing per round. Yardstick: `gate_loss`'s banded upper bound stays under
  `LOSS` on the refreshed cards, and the cut is then the **highest** EDGES
  boundary that still clears - today's 97-card bands cannot tell 0.15 from 0.4,
  and the difference is ~700k images.
* **What it is waiting on, and nothing else** - **10,800 `:gate` cards**,
  dealt 2026-09-21 in nine 0.05-wide bands over 0.05-0.50, 1,200 apiece, at the
  front of `/label`'s deck (`browse_label.DECK` leads with `gate`). At 1,200 a
  band the upper bound sits ~1.3 points above the point estimate against ~10 on
  the 97-card bands; 0.10-0.15's gap alone is 58,272 of the 127,595 currently
  charged.
* **Then, in order**: re-read `pad medium --retire-gate` per EDGES boundary and
  take the highest that clears; **deal 200 fresh `:random` cards** to replace
  `_pixpop`'s pre-borderline denominator, which over-counts pixel art and so
  understates every loss share (§ 14eb's open caveat); `--apply`; and a second
  fresh cohort before it is standing per round, as entry 43 requires of any
  rule that rejects without asking.
* **Code ready** - **yes, all of it**: `gate_loss`, `retire_gate`, `_pixpop`,
  `deal_gate(cut=, floor=)`, `dupes.high`, the `:gate` stratum,
  `/label?q=medium` and the three-arm test in `tests/test_medium.py`.
* **Time** - the labelling session, then minutes of CPU. No card.
