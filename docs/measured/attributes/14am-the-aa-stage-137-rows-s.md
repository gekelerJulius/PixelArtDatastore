# § 14am. The `aa` stage is ~137 rows/s in the lane, and the label deck got a loupe (2026-09-07)


**The scratch bench was a floor and the burst rate was a lie**, which is the
pair worth writing down. `probes/aa.py` measured 104.5 img/s in a single
process, so § 14al booked 2.8h corpus-wide. Through `util.imap` the stage did
103k rows in its first seven minutes - **~250/s**, which would have been a 70
minute pass - and then settled to **~137/s sustained**, 181k rows in 22
minutes, a **~2.1h** pass. Both readings are real: the head of the corpus by id
is small sprites and the tail is not, so an early rate on an id-ordered stage
measures the image size distribution and not the stage. The bench was the
honest number all along (1.3x, not 2.4x). Quote a single-process bench as a
floor for these stages; never quote the first five minutes of a pass at all.

**The pass finished at 15:50**: `stats.aa` holds **1,037,348** rows, 7 of them
`FAILED` (-1.0) for an undecodable file. The failures are written rather than
skipped, so they leave the pending set and cannot stall the stages below - the
pending count is 0, not 7.

Migration and pass ran with the GPU lane up throughout: `stats.aa` is one
`ALTER TABLE` with no index, so `pad migrate` was seconds of exclusive lock, and
`aa` is CPU work in the lane that is idle while `attrs` holds the card.

**The label deck can now be read on a phone.** Every deterministic instrument
in this file is calibrated against labels typed on a 6-inch screen, and until
today the only way to see a 24px sprite's actual pixels was to open the file in
a new tab and lose the card. The pane already spends the horizontal gesture on
yes/no and the vertical one on the page, so the free gesture is the **long
press**: hold anywhere on the image and a 5x loupe rides above the finger and
tracks it, release and it is gone. No zoom state to undo before the next card,
which is why this rather than pinch-and-pan - the deck's whole cost model is
that a card is one reflex.

It is a CSS `background-image` at `image-rendering: pixelated` on the file the
page has already decoded, so there is no canvas, no second fetch and no
library; the alpha checker is the second background layer. The touch point is
mapped through the image's natural size before it becomes a background offset -
`contain` means the element's box is not the image's box, and skipping that
step puts the loupe on the wrong pixel for every sprite that is not exactly the
pane's aspect. `touch-action` is now `pan-y pinch-zoom`, so the browser's own
pinch stays available as the fallback it costs nothing to keep.

**The browser's own long-press had to go, and only one of three fixes worked
everywhere.** A long press on an image opens the save/share menu, which covers
the loupe the instant it appears. `-webkit-touch-callout: none` handles iOS;
`preventDefault()` on `contextmenu` handles Android Chrome; **Android Firefox
honours neither**, because Gecko's long-tap menu is attached to the image
element itself and fires outside the cancellable event. So `#shot` is a `div`
with a `background-image` rather than an `<img>` - a background carries no such
affordance on any browser - and an off-screen `Image()` keeps the prefetch and
reports the natural size the mapping needs. The other two fixes stay: they cost
nothing and they are the ones that document why the div is a div.
