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
