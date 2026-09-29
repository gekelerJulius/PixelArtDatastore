# 96. Read what the v4 gate retired from the older sources

**Done 2026-09-29** (§ 14fl). The 990 cards are read. Four strata fail the 2%
rule, and v4 ranks its own retirements at AUC 0.47, so no cut along its p
restores keeps faster than 1s. Each card scored 2-5 was restored on its own
answer. **v5**, refit with the cards, is armed (`reject_gate:v5 p>=0.718
pixilart p>=0.773 spriters p>=0.824 reddit-authors p>=0.913`), and v4's other
retirements stay retired. The SD Gundam rip (113k) was scored 3 in bulk and
restored, and `bulk:` answers never train (`answers.NOT_BULK`). v6 (+ the
border and v5low decks) showed no gain on 17 goods and is not armed. Step 4's
periodic uniform deck is the one open item. It needs no entry until the
source mix moves: `gate_deck.py --v5low`'s uniform half is the instrument.

* **Status quo** - **v4 is armed on the whole corpus** (2026-09-23): every
  source p >= 0.71 (`reject.DEFAULT`), pixilart p >= 0.77, no date bound,
  `REASON` `reject_gate:v4 p>=0.71 pixilart p>=0.77`; the first batch (arrivals
  since 09-09, spriters and pixilart) is `reject_gate:v4 spriters p>=0.71
  pixilart p>=0.77`. Reddit and pixeljoint lose no goods at 0.71 out of fold;
  reddit-authors' own 200-card deck over p >= 0.71 (`gate_deck.py --authors`)
  scored 187 / 10 / 3 / 0 / 0. Its first 20k-row chunk (newest pixilart)
  retired 8,604 (43%) - above the 36% the deck keeps implied, but 200 of
  them read blind (`gate_deck.py --retired`, `/label?q=again`) were 185
  rejects / 15 keeps, 0.925 bad (Wilson [0.880, 0.954]); every keep sat under
  p 0.95 (15 of 124, none of 76 above). The 15 are restored. The rest of the
  corpus is being scored by `pad reject-gate --backlog` (the lane alone was ~2
  days). Out of fold, spriters
  retires 90% / 62% / 13% / 1.6% / 0 of scores 1-5 (44% of arrivals, 73% of
  their rejects, 9.2% of their keeps), pixilart 90% / 30% / 13% / 1.5% / 0
  (36% of its 338 unscored deck keeps). v2 was armed on pixilart at 0.86
  before it; undo either with `pad restore --reason` on its reason.
* **Update 2026-09-25** - the backlog pass has run: **3,251,999** retired as
  `reject_gate:v4`, and 46,944 of 5,032,125 live rows are unscored. The only
  blind read of what it retired is the 200-card deck from the first chunk,
  which was all newest pixilart. Every older source was retired on an
  out-of-fold number alone, so step 4 is now the whole entry.
* **Improvement** - a gate for spriters, and a looser pixilart cut. **The
  yardstick changed 2026-09-23** (the owner): every answer is a score 1-5 - pref
  as given, a manual reject 1, an image answered both ways 2 - and a gate is
  accepted when it retires most of 1-2, some of 3 and almost none of 4-5
  (`probes/gate_five.py`, per source). The 0.897 precision bar is gone.
* **Code ready** - v3 (`.gate_combined_v3.pkl`, `gate_five.py --freeze`) is
  v2's recipe fit on the five scores with the 600 spriters cards in it; not
  armed. Out of fold at 1% 4-5 loss: spriters p >= 0.81 retires 82% of 1s,
  53% of 2s, 9% of 3s, 0 of 75 4-5s (54% of spriters arrivals' rejects, 2.9%
  of their keeps); pixilart p >= 0.83 retires 84% / 20% / 6% / 1 of 166. The
  cut is read off 75 and 166 goods, so two runs of the same fit put the 2%
  pixilart edge at 0.68 and 0.81: quote the 1% and 5% rows, not 2%.
  The 600 `prefhi` cards (`gate_deck.py --pref`) are answered and did not
  test the cut: the 374 ranked spriters 4-5s all sit at out-of-fold p < 0.5
  (median 0.009), yet they pulled spriters' 1% cut to p >= 0.69 (90% / 65% /
  12% of 1 / 2 / 3), where 4 of the 77 older goods are lost and arrivals lose
  7.0% of their keeps. Pixilart's uniform 200 added 9 goods (1% cut 0.795:
  87% / 26% / 12%, 2 of 201). The 400 near-cut cards (`gate_deck.py
  --near`, source `gate_near`, all answered 2026-09-23) are v3's held-out
  test: spriters above p 0.56 hold 4 of 180 at 4, no 5, 8 at 3; pixilart
  above 0.58 hold no 4-5 in 80. **v4** (`.gate_combined_v4.pkl`, frozen with
  them in) out of fold at 1% 4-5 loss: spriters p >= 0.723 retires 89% / 61%
  / 13% / 0.9% / 0 of 1-5 (43% of arrivals, 72% of their rejects, 8.1% of
  their keeps); pixilart p >= 0.733 retires 92% / 37% / 17% / 1.5% / 0, but
  also 41% of pixilart's 338 unscored deck keeps. The owner took spriters 0.71 and pixilart 0.77.
* **Time** - one labelling session: `pad reask --readgate` (2026-09-27) moved
  the 990 unanswered `gate:v4:<src>:near|high` cards to `/label?q=readgate`,
  blind, scored 1-5 (a 1 stays retired, 2-5 restore that image). Then
  `probes/gate_read.py`: a stratum over 2% at 4-5 fails, and that source's
  cut rises as far as the band it restores holds <= 10% 1s (owner,
  2026-09-27); `--apply` restores it and rewrites `reject.CUT`. No card.

## Resume here, in order

1. **Settled 2026-09-23: the draws differ.** The blind re-ask
   (`probes/gate_deck.py --again`, 120 `reject_suspect:again` cards, 40
   spriters + 20 pixilart per look, shuffled) was answered in one session.
   Look two's keeps held (12 of 13 spriters, 4 of 5 pixilart), so it was not
   hurried. Look one's spriters rejects mostly held (31 of 36), and the
   softening that did happen hit both looks alike (look two 6 of 27; pixilart
   2 of 18 and 2 of 15), so the standard did not move *between* the looks. In
   the one session the gap stands: spriters 0.775 bad from look one against
   0.550 from look two, difference 0.225, 90% CI [0.056, 0.394]. The top
   band's spriters arrivals changed (whole sheets then, median 1,658px; 534px
   now), so **look two is the gate's current precision**, and today's standard
   reads it ~0.1 lower still. Per source in look two: pixilart 0.806 (lb
   0.750), spriters 0.659 (lb 0.596).
2. **Look three, read 2026-09-23** (`probes/gate_bands.py
   certify:arrivals:band3`, 360 cards from v2 at 90 per top-5% band, p edges
   0.984 / 0.959 / 0.919 / 0.861). Pooled: 0.878 / 0.794 / 0.767 / 0.753
   cumulative. Per source, cumulative: pixilart 1.000 / 1.000 / 0.959 (lb
   0.916) / 0.933 (lb 0.891); spriters 0.744 / 0.632 / 0.591 / 0.586. The
   owner armed pixilart at the 20% edge. Undo is `pad restore --reason
   'reject_gate:v2 pixilart p>=0.86'`, then the `: recolour of %` form.
3. **Why spriters is bad** (2026-09-23): not a lack of labels - v2 was fit
   on 5,289 spriters answers and scores them at AUC 0.922 out of fold (652
   from arrivals decks: 0.883). The arrivals are what differ: spriters is 38%
   of arrivals, and look three's spriters keeps are *large, many-colour* images
   (median 512px, 6,149 colours; rejects 255px, 214), which is the direction
   every other source calls bad. Most are visual-novel CGs and portraits with
   expression sheets, and the same kind of image was answered both ways (a
   Nino Nakano portrait kept, an Ichika Nakano one of the same set rejected).
   A spriters model can't be more consistent than its labels, so the deck is
   also the chance to settle a rule for HD game art.
4. Re-deal a small uniform arrivals deck every few weeks: the source mix moves
   (the cut's share went 15% -> 20.3% in nine hours on 2026-09-23).
   The first retired deck was all pixilart; deal the next from the backlog
   pass's older sources (`gate_deck.py --retired`) once it has run.

Ruled out on the way: embedding before `clean` (§ 14er); the aspect-ratio
rule (dropped by the owner).

**Dealt 2026-09-25:** step 4's deck, 990 cards on `/label?q=again`
(`gate_deck.py --older`): spriters 150+150, pixilart backlog 100+100,
reddit-authors / reddit 75+75, pixeljoint 50+50, and every itch (52) and
knownworld (38), each split at p 0.9 into `gate:v4:<source>:near|high`.
`suspects.again_tally` reads it by stratum.
