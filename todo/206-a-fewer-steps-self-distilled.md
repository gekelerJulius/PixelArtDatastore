# 206. A in fewer steps: distil the 512-step chain into itself

* **Status quo** - A draws its links in 512 passes (sq schedule, carried soft map): 418 s for a batch of 32
  windows of 64 px on the 4070. A 400 px scene is about 40 such windows. The carried map converges: extra commit-free
  passes (warm-up, settle) tie (part 21's soft2), so most of the 512 passes re-confirm a settled guess.
* **Improvement** - train A, at a chain state of step t, to predict its own chain's final links (A's converged guess).
  The target agrees with the input by construction, so this is not the drawn-context mismatch. Then draw in 64-128
  steps. Yardstick: DINO FD, CLIP FD, struct AUC and stat_gap at the shorter draw within the seed spread of the 512-step
  draw, and the two-seed agreement read (`probes/palette/seed_agree_read.py`) unchanged.
* **Code ready** - no. The chain draw exists (`probes/palette/link_ladder.py`, `soft_warm_read.py`) and can save
  states and finals.
* **Time** - owner 2026-11-22: **only when the small scenes are solved and we scale up**. About 1 h of code and a
  few card-hours.
