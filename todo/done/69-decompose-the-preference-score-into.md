## 69. Decompose the preference score into what it is made of (low priority)

* **Status quo** - one number carries style, subject, colour and execution at
  once, which is what makes it cheap to give and opaque to explain. `attrs`
  already computes the facets a decomposition would use, and `image_facets` is
  where they are read.
* **Improvement** - entry 67's head is deployed and is an ordering, not a
  classifier (§ 14em): ask what it learned: the
  score's partial dependence on each `attrs` facet, and per-facet mean scores
  with intervals. Only then, if the single number is measurably ambiguous
  (entry 68's self-agreement is the test), a second deck asking two or three
  sub-scores. Deliberately behind both: a sub-score deck triples the cost of a
  card and nothing yet says the single number is insufficient.
* **Code ready** - no.
* **Time** - ~a day; 68 is done (§ 14fx).

**Ruled out 2026-10-09.** § 14hj (`probes/pref_decompose.py`): `attrs` has
facts on **1,991** images and **1 of the 7,255 labelled pref cards** carries
any facet, so the decomposition is out-of-sample by construction. The best
facet explains **5.8% [5.8, 11.0]** of the size-adjusted score variance
(subject-presence; perspective 3.8%, style 2.4%); scenery and time_of_day are
size proxies (raw 0.059 → 0.000, 0.080 → 0.014). **At least 89% of the
ordering is not attributable to any `attrs` facet.** Self-agreement on 130
real re-asks: mean |second − first| **0.131 [0.069, 0.200]** = 26% of entry
68's 0.5 yardstick, so the single number is not measurably ambiguous and no
sub-score deck is booked.
