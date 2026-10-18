## 151. A standing eval of every stored head

* **Status quo** — each head (medium, reject, scene, noun head, taste) is
  scored once, by the probe that fit it, and never again. Drift is found by
  accident: `stats.notpix` was stale on 28.5% of rows before anyone looked
  (§ 14de), and a re-embed or a new source can move a head's inputs silently.
* **Improvement** — `pad evals`: re-score every stored head on its frozen
  eval ids and the owner's labels since its fit, append `(head, date, metric,
  lo, hi)` to a table, run nightly from the pipeline's idle slot. Yardstick:
  it flags a planted drift (one head scored on shuffled vectors) and stays
  under 5 min of CPU a night.
* **Code ready** — partial: each head's eval lives in its probe; they are
  not callable as one function and not stored.
* **Time** — ~1 day to fold the evals behind one interface; then free.

**Done 2026-10-17** — `pad evals` (`pad/evals.py`, table `evals`, revision
0025). One pass is 3.3 s over the live store, and a shuffled column flags
(`tests/test_evals.py`). See docs/measured/bookkeeping.md § 14ji. It is not
scheduled. Nightly is one line of cron or a user timer:
`.venv/bin/python -m pad evals`.
