## 100. Blind re-asks in every deck, and a soft label weighted towards the newest answer

* **Status quo** - one deck measures its own label noise: the reject deck's
  `again` cards (entry 47, `suspects.draw_reask`). You agreed with your
  earlier answer **87/100** on uniform cards and 79/100 on uncertain ones, and
  the flips ran **30 to 4 towards reject** - a stricter standard, not noise
  (§ 14cw). Every other label is one answer that is never checked: medium,
  kind, the SEEN four, pref, pairs. And the tables cannot hold a second one:
  `image_facts` is keyed (image, attr, source), `verdicts` (image, model), and
  `human_medium` is one column, so a re-ask today either overwrites or needs
  its own attr name (which is what `reject_suspect:again` is). The owner has
  said the medium labels are noisy and that their judgement has sharpened.
* **Improvement** -
  1. **An append-only answer log**: `answers(image_id, task, value, at,
     deck, reask)`. Every save in `browse_label` appends to it; the existing
     columns become what the log resolves to, so no reader changes. Nothing is
     deleted - a superseded answer is a row, as a retired image is.
  2. **5% of every deck's cards are blind re-asks** of the same task, drawn
     from answers at least 7 days old, rendered like any fresh card (the
     suspects deck's `AGAIN` flag is the pattern).
  3. **The label is soft, weighted linearly by recency**: the newest answer
     on an image weighs **twice the oldest**, the ones between evenly spaced -
     answer i of n weighs 1 + (i-1)/(n-1), so three answers are **1, 1.5, 2**
     (owner, 2026-09-27; replaced Fibonacci 1, 2, 3, 5, 8 the same day as too
     steep). One answer is that answer; not pixel art then pixel art is 2/3
     pixel art; pixel, pixel, not is (1+1.5)/4.5 = 5/9. For a multi-class task the
     label is the weighted vote share per class. Heads that take a weight
     (LightGBM, the logistic) train on the soft label; the rest take the
     argmax.
  4. **A per-task flip rate** on the dashboard, with its interval, split by
     direction (entry 47's table, for every task).
  5. **`medium:again` first, as a scheduled deck (entry 99)**: 200 uniform
     re-asks give the medium flip rate; then the old medium answers ranked by
     disagreement with the head's out-of-fold probability and with the
     deterministic evidence (`cleanlab.find_label_issues`, a dependency; and
     rules like "lossless, > 256 colours, no grid" from entry 104), served
     until the flip rate in the ranked band falls to the uniform one.
* **Yardstick** - the uniform flip rate per task. **Relabelling is worth hours
  where it is high**: at 3% the heads cannot hear it, at 15% it is the largest
  lever on the list. And the medium heads refit on the soft labels against the
  old ones, scored on the re-asked rows' newest answers, paired.
* **Code ready** - partial. `suspects.draw_reask` / `again_tally` do this for
  one deck; the `again` card rendering is blind already. Missing: the log
  table (`pad/pg.py` + `pad migrate`, pipeline stopped), the backfill of every
  existing human answer into it with its original `at`, the 5% mixer in
  `label_items`, the resolver, the dashboard line.
* **Time** - ~a day: the table, backfill and resolver half a day, the mixer
  and dashboard the rest. The medium re-ask deck is then a labelling session.
