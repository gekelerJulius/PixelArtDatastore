# § 14hg. A card is one to two seconds: the owed labels are hours, not weeks (2026-10-05)

TODO entries 123-125. Read off `answers` (`at` per answer, gaps between
consecutive answers in one task, gaps over 60s dropped as breaks); bulk rows
(`bulk:sdgundam`, 112,735 `f:pref`) excluded.

**Median seconds per card**:

| task | s/card | | task | s/card |
|---|---|---|---|---|
| reject (suspects) | 0.70 | | pair | 1.67 |
| obj | 1.00 | | dither | 2.09 |
| is_pixel_art | 1.14 | | viewpoint | 2.31 |
| noun | 1.33 | | outline | 2.69 |
| medium | 1.46 | | edges | 4.66 |
| pref | 1.51 | | | |

Real cards so far: `v:reject_suspect` 19,322, `f:pref` 7,833, `v:noun`
5,376, `v:is_pixel_art` 4,647, `medium` 1,616; `pair_verdicts` copy 284,
recolour 76, different 32, frame 22. The last five weeks ran 1,285 / 16,585 /
7,230 / 17,692 / 790 non-bulk cards.

**What is owed.** The entries in TODO.md whose only blocker is the owner's
cards (100, 76, 13, 109, 103, 48, 39, 30, 104, 118, 119, 117) ask for about
**6,500 cards together, ~3 hours at these medians**. The binding constraint
is not the owner's time per card but the number of separate places a card
is dealt from: `/label`'s queue (entry 99) serves only `/label` decks, while
the 360 style triplets (`/style`), the 500 same-hand cards
(`/pairs?draw=hand`) and the ~96 frame verdicts (`/pairs`) each sit on their
own page that nothing points at. Two of those three gate a booked pass (98
waits on 103; 109's author space on its 500).

**The pricing rule this gives TODO.md.** A "Time" line in cards converts at
~1.5 s/card (4.7 s for edges): 200 cards is five minutes, not a session.
