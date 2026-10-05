## 123. One queue for every owed card: `/label` deals `/style` and `/pairs` too

* **Status quo** — a card costs 0.7-2.7s at the median (§ 14hg), and the
  owner-blocked entries owe ~6,500 cards, ~3 hours. Entry 99's queue serves
  only `/label` decks. 103's 360 style triplets (`/style`, which 98's store
  waits on), 109's 500 "same hand?" cards (`/pairs?draw=hand`) and 39's ~96
  frame verdicts (`/pairs`) live on pages the queue never reaches, so they
  are dealt only when someone remembers the url - and these three gate the
  most downstream work.
* **Improvement** — a queue row may name another page:
  `("page:/style", None, None, "entry 103's triplets")`. When the queue
  reaches it, `/label` answers with a redirect there, and that page's
  "done" or "deck empty" links back to `/label`. Order the cohorts by the
  TODO rank of the entry they unblock, with a comment saying which. Yardstick:
  the three decks are dealt out within a week of normal labelling, with no
  url typed (`answers` counts per task by day).
* **Code ready** — no. `QUEUE` and its `have_counts` exist; the pages need
  a back link and a "dealt out" test each. `test_browse_reachable.py` must
  stay green.
* **Time** — ~2h.
