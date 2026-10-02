## 68. How many preference scores are enough, and does the person agree with themselves?

* **Status quo** - the deck is a uniform random draw over live images with a
  cleaned file (rejection sampling on the id space, 7ms a draw), so the scores
  *are* a corpus sample and the histogram is an unbiased estimate of the
  corpus's score distribution. Nothing bounds either that histogram or the
  person's self-agreement, and § 14cw already measured that the suspects deck's
  answers drift stricter over time - a 1-5 scale has more room to drift than a
  keep/reject does.
* **Improvement** - (1) the count at which each bin's share is known to +-2%,
  which is the number a session should be planned against, and (2) a re-ask
  deck in the shape `?q=again` already has: a slice of scored images dealt back
  blind, scored again, read as exact agreement and as mean absolute difference
  on the 1-5 scale. Yardstick: if |second - first| is above ~0.5 on average,
  the scale is finer than the judgement and 1-5 should collapse to three
  levels before any head is fitted on it.
* **Code ready** - no. `suspects.draw_reask` and `again_tally` are the shape;
  the deck's `?q=again` plumbing is reusable almost as it stands.
* **Time** - ~3h plus the labelling. No card.

**2026-09-27 — part (2) is now entry 100 for every deck**: 5% blind re-asks and
a soft label weighted linearly from 1x (oldest) to 2x (newest answer),
owner's choice. What stays here is part (1), the count per bin, which entry 99's target
for `prefhi` should be sized from.

**2026-10-02 — part (1) answered (§ 14fx).** The uniform deck is 2,441 cards
and the widest bin needs 1,875 for +-0.02, so nothing more is owed. The 5s
are 0.020 [0.015, 0.027], which is why `prefhi` and not the uniform draw
finds them.
