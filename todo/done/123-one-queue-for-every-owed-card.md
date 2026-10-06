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

**Done (2026-10-06), as cards rather than redirects.** A redirect would have
sent the phone to three pages with their own keys and layouts. Instead the
three decks are `/label` sub-decks: `hand`, `style` and `pair`
(`browse_label.multi_items`). Each is a card with two or three images and one
question, saved where the old page saved it (`multi_save`) and undone with
`u` (`multi_undo`). They are ordered by the TODO rank of the entry each one
unblocks. `hand` (109) and `style` (103) come after `again`, and `pair` (39)
comes after `content`.

* `pair` splits a star into one-against-one cards, one per member,
  proved recolours included. Writing the exact test's proof as an answer
  unseen would let `dupes.agreement` score the proof against itself.
  A SAME answer that bridges two frames groups folds them into one
  (`group_save`), and `u` keeps a member that another SAME answer still
  ties to its group.
* Sheet A/B (95) is not a deck: § 14ev closed it on cost, and its texts
  come from a superseded captioner prompt.
* `/style` and `/pairs?draw=hand` redirect to `/label`.
* The navbar dropped `/pairs`, `/cuts`, `/ab` and `/style`. Their entries
  (16, 38, 95) are closed, and the first three pages are linked from
  `/label`'s "stats & help".
* The yardstick still applies: check `answers` per task by day on
  2026-10-13.
