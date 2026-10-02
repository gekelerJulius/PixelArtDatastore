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
