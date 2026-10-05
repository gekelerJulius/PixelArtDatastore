## 124. Stop a cohort deck when its interval has already decided the question

* **Status quo** — a cohort in `/label`'s `QUEUE` (target `None`) is served
  until it is dealt out, whatever its answers say. Most cohorts exist to put
  a proportion on one side of a bar - 76's gate loss, 48's kept share,
  100's flip rate - and a lopsided run settles that before the deck ends:
  0 losses in n puts `util.ci`'s (Clopper-Pearson) upper bound under 5% at
  n = 72. A deck sized for its bar gains nothing (59's 104/104 against
  lb 0.965 needed all 104); one sized for a point estimate's width does.
* **Improvement** — a cohort carries its bar (`("gate", None, None, why,
  ("loss", "<=", 0.05))`), and the queue skips it once `util.ci` over its
  answers puts the bound on one side. A deliberately peeked interval
  inflates the error, so the stop uses a fixed look schedule (every 25
  cards) and a stricter level per look (an alpha-spending bound, e.g.
  Pocock's 0.0158 for four looks), stated in the comment. Yardstick: replay
  every finished cohort in `answers` in dealt order; the stop reaches the
  same verdict on all of them and saves ≥ 25% of their cards; under 10%
  and the entry is dropped.
* **Code ready** — no. `util.ci` and `answers` hold everything the replay
  needs; the replay is the kill-gate and costs no cards.
* **Time** — ~1h for the replay, ~1h more to wire it if it passes.
