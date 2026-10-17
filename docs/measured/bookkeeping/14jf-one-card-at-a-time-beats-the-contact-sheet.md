## 14jf. A model reads one card at a time better than a contact sheet, and still does not clear the hand or reject bars

*2026-10-17, `probes/blind_view.py` (draw, then `--score`), labels in
`probes/blind_view_labels.txt`, each line committed in the conversation
before scoring. Follows § 14je, whose cards it excludes.*

§ 14je labelled every deck from contact sheets: 5 hand cards or 8 images per
sheet, each image 200-240px. Here a fresh draw (seed `blind-view-2026-10-17`)
was split by hash. Half went on the same sheets (G). The other half went one
card per file at up to 512px, integer NEAREST (S). The draw was 40 `hand`
cards, 40 reject cards (20/20) and 36 `f:pref` cards (6 per score plus 6
`notpix`).

**Unpaired, G against S:**

| deck | grid | single |
|---|---|---|
| hand, both decided | 5/13 [0.14, 0.68] | 12/16 [0.48, 0.93] |
| reject | 13/22 [0.36, 0.79] | 13/18 [0.47, 0.90] |
| pref exact | 5/17 [0.10, 0.56] | 12/19 [0.38, 0.84] |

Pooled, that is 23/52 against 37/53, Fisher p = 0.011. The split is not
balanced on difficulty, though. The grid half drew more owner-"same" hand
cards (8 of the 13 decided) and more 1-2 pref cards, which are the cards I
miss. So the grid cards were looked at again one at a time (P), after the
grid labels were committed.

**Paired, the same 57 cards:** 17 labels changed. **13 moved to the owner's
answer and 4 moved away**, a net +9/57 = **+0.158 [+0.022, +0.294]**, and the
sign test p = 0.049. This is a lower bound. A second look remembers the
first, so it pulls toward the old label.

| deck | grid | the same cards singly | changed (fixed / broke) |
|---|---|---|---|
| hand | 5/13 | 8/11 | 7 of 18 (4 / 0) |
| reject | 13/22 | 15/22 | 6 of 22 (4 / 2) |
| pref exact | 5/17 | 8/17, MAE 0.846 -> 0.615 | 8 of 17 (5 / 2) |

So a sheet costs real accuracy. Any future model labelling, and any
re-reading of § 14je's numbers, uses one card per view.

**One at a time is still not enough for the two decks it was meant to free:**

* **hand (109).** The merge bar is a 95% upper bound of wrong merges <= 5%.
  Across § 14je and both single looks, my "same" was the owner's "same" on
  15 of 17 independent cards. That puts wrong merges at 2/17, ub 0.36.
  Clearing 5% would take about 60 correct "same" calls in a row, and the
  misses are already two. Overall hand agreement on single views was 20/27
  [0.54, 0.89].
* **reject (48, 50).** On single views it was 28/40 [0.53, 0.83]. That is
  above § 14je's chance-level 24/40, but at around 30% wrong it cannot stand
  in for the owner's line.
* **pref (86).** I am not needed here. The taste head is already MAE 0.576
  held out by family against 0.846 for a constant (§ 14fu), and its top 432
  were 423/432 truly 4-5 (§ 14em). My single-view MAE was 0.43 (n = 14) and
  0.62 (n = 13). That is the same order as the head, so my scores add nothing
  to it. Entry 86's yardstick is the owner scoring the head's cut set, which
  is an independent check on the head and cannot be answered by another
  model.
