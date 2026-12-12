# What to watch in the run

previous: [Pictures past 512 px (added the same day)](04-pictures-past-512-px-added-the-same-day.md) · part of [The
student's training recipe, reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next:
[The first bench, at the swap (2026-10-24)](06-the-first-bench-at-the-swap-2026-10-24.md)

* `rho` at each 30-minute eval, and the step at which `REPA off` prints. If it never prints in 48 h, REPA was
  helping the whole way. If it prints within the first hours, check that the following evals' `L_S` did not jump.
* `L_S` (EMA weights) should fall monotonically between evals. It is now the number that names best.pt.
* The rows print: `180 train rows dropped as near a held-out one`, or whatever count the current `dupe_edges` gives.
