## 148. Re-measure the transparent rows' `aa` on black

* **Status quo** — `measure` reads colour through `features.on_black` since
  2026-10-17 (it was `convert("RGB")`, which scored the junk under alpha=0
  and a semi-transparent pixel at full strength). The 2,855,360 transparent
  live rows measured before still hold the old `aa`/`dither`. The gate
  (probes/aa_dither_alpha.py, n=2,000): `aa` moves > 0.01 on **2.85%**
  [2.2%, 3.7%] of them - past the 1% bar, so about 81k rows - and `dither` on
  0.05%, so dither's half is closed. Masking alpha out, the fix this entry
  first proposed, lost: **-0.056 [-0.102, -0.018]** AUC on the owner's edges
  answers, because a sprite on transparency anti-aliases through alpha.
* **Improvement** — re-pend `measure` for live rows with `alpha_ratio > 0`
  (`UPDATE images SET measured_at = NULL WHERE state = 'live' AND
  alpha_ratio > 0`), so the column means one thing. Nothing is stamped off
  `measured_at`, but `reject` waits on it, so an un-rejected arrival in the
  set waits for the lane; and each row re-runs `snow.retire`. Yardstick: aa's AUC on the 293 anti-aliased-vs-hard
  answers is **+0.0088 [-0.0015, +0.0297]** on black against stored 0.8076 -
  it cannot cost more than 0.0015, and it is not a measured gain either. So
  this buys consistency, not accuracy.
  **Booked 2026-10-18**: the CPU lane is idle (`measure` 0 pending), so the
  15.6 h is otherwise unused. The re-run cannot retire through `snow`, which
  reads the raw image and not `on_black`: of 2,072 sampled transparent rows,
  0 moved by > 0.01 and 0 newly crossed `snow.CUT`, which bounds it at 0.18%
  (upper bound).
* **Code ready** — yes; the UPDATE above, then the CPU lane does the rest.
* **Time** — 2 min of work; **~15.6 h of the CPU lane** at `measure`'s 50.8
  rows/s, and a 2.86M-row UPDATE on `images` (do it in id-range batches).
