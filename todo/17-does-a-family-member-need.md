## 17. Does a family member need its own merged caption?

* **Status quo** — a non-representative member gets no `attrs` call; it keeps
  its own `florence2`/`wd-tagger` captions and exact palette. 5 members hold a
  `merged` caption corpus-wide (§ 13d), so the comparison arm does not exist.
* **Improvement** — subj@12 and R@1 of family facets plus the member's palette
  and cheap captions, against a per-member merge, paired.
* **Code ready** — partial: `/label?q=members` collects the arm as entry 14's
  labels arrive.
* **Time** — blocked on entry 14's labels, nothing else. Not the fix: telling
  captioners to drop colour (fixed-weight models, colour-defined subjects, and
  a leak is worse than a gap).

**2026-10-04 - answered without entry 14 (§ 14gx).** Yes, and it need not be a
merge. A recolour cannot inherit its rep's caption (the rep's reads as the
other image 87% of the time), but the rep's caption with its colour words
rewritten off the exact colour map picks the member 0.595 of the time against
0.814 for a merge of its own, at a text call (241/min) instead of a vision
one (62/min). **Left**: the owner's call on booking it as a stage - 8,769
members have a merged rep today (36 min of card), 166,253 once every rep is
merged (11.5h) - and whether a better colour vocabulary is worth a round first.
