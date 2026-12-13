# § 14ir. The palette tag is on every gated row: 152,590 of 5,732,745, 2.66% (2026-10-13)

TODO entry 58, closed. § 14hm's "not run" was stale and its code was gone, and
both were found by trying to run the pass.

**The pass had run, on 2026-10-09**: 8,516,091 rows stamped between 10:53 and
12:25, 92 minutes, 1,543 rows/s - § 14hm's 1.4 h, to the minute. Nothing
recorded it. **Then commit 2793841 overwrote `pad/palette.py` and
`tests/test_palette.py`** with the colour-use columns of § 14ia, a different
module under the same name, so `pad palette` raised on `palette.run` and
`probes/palette_match.py` on `palette.TOL` from that commit on. The suite
stayed green because the matcher's tests went with it. The matcher and its
five tests are restored from 32ed9e9 unchanged; the colour-use reader is
`pad/palette_use.py` (`tests/test_palette_use.py`, `probes/palette_features.py`).

**The arrivals since**: 862,623 gated rows had no stamp four days later.
`pad palette --batch 5000` on cores 8-19 beside a running pipeline: 14m49s,
**970 rows/s** wall with 3m08s of it in Python - the other four fifths is
Postgres (the keyset select and the stamp's UPDATE), so the rate is the
store's, not numpy's. Pending is now 0 of 5,732,745.

**Corpus-wide: 152,590 of 5,732,745 gated live rows = 2.66% [2.65%, 2.67%]**,
inside § 14hm's sample interval [2.59%, 3.56%] at its low end. The arrivals
match at half the rate of the rows before them - 12,484 / 862,623 = 1.45%
against 140,106 / 4,870,122 = 2.88% - so the share is still falling with the
scrape. Per palette, of gated live rows: endesga-64 61,785 (1.08%), aap-64
31,491, nes 21,722, db32 17,728, resurrect-64 5,498, pico-8 4,394, 2x2x2
4,102, zx-spectrum 2,338, endesga-32 2,253, db16 744, gameboy 444, fourbit
77, gameboy-pocket 14. The sample's zeros (db16, both Game Boys) are 1,202
rows at corpus size, which a 4,990-row sample could not see.

By source it is not one population: pixilart 1.83% of 4,100,723, spriters
3.02%, pixeljoint 3.97%, reddit:PixelArt 7.41%, reddit-authors 7.93%,
reddit:PixelDungeon **24.61%** of 18,793 (one game's tileset). § 14hm's
caveats stand unread here: the tag at tolerance 12 is a filter, the 1-2 colour
band is trivial, and nobody has graded its precision.

**It is a pass, not a stage.** `palette_at` has no entry in `pg.PENDING`, so
rows arriving after today are untagged until `pad palette` is run again
(resumable, ~15 min per 860k). `clean` clears the stamp when it rewrites the
colour set. `/images?palette=nes` serves 21,722 rows in 1.09s.

Store: +12,484 `image_facts` rows (`attr = source = 'palette'`), 862,623
`palette_at` stamps. No schema change.
