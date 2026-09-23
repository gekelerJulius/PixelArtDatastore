# § 14ag. Entry 31 was two different bugs, and neither was the detector's threshold (2026-09-06)


The entry read "the splitter looked at a 5x6 grid of captioned sprites and said
'not a sheet'... an hour to see why, unknown to fix". Both halves of it were
misdiagnosed, in opposite directions.

**`pixelgpt-contactsheet` is not artwork.** The 151 rows' `path` is
`PixelGPT-24x24-20K-Free-v1.0/contact_sheets/categories/*.png` - the *vendor's
own index pages* over the 19,966 `pixelgpt` sprites this corpus already holds
individually. Four captions read off the first sheet's cells ("leopard frog
jumping", "frog with fly on ton", "spotted frog", "newt tail blob") each match
exactly one `source='pixelgpt'` row. Splitting them would have manufactured
duplicates of rows we have; the entry's "make `sheet` mean what it says" would
have kept 151 index pages in every embedding table and every pending set.
**Retired** through `ingest.retire` (reason: "vendor contact sheet: index page
over pixelgpt sprites already ingested individually"), so the files stay on disk
and `pad restore` reverses it. The 27 attribute answers on them survive as
orphans - `attributes` is not in retire's delete list, by the same rule that
exempts `verdicts` and `gt-%` captions.

**`hf:lpc-4view` is a detector that is 3.4% consistent on a uniform source.**
1,731 rows detected as `sheet=4`; **48,038 identically-shaped rows missed**. Not
a borderline call - the source is uniform to the pixel:

* every row is 128x128, and the 1,731 that *were* cut all cut on the same 2x2
  grid into 64x64 cells (`cell` is `[0,0] [0,1] [1,0] [1,1]`, 1,690-1,715 of
  each);
* 300 sampled missed rows: **0 with an empty quadrant**, per-quadrant mean ink
  0.215-0.265, minimum coverage over all 1,200 quadrants 0.181;
* 24 sampled visually are all one character in four views.

This is `detect_sheet`'s documented blind spot, not a tuning error - the four
views are packed edge to edge and **a packed sheet has no gutters to find**. The
seam detector that would find them was tried and removed for good reason (16
ordinary artworks flagged to win 10 real sheets). So the fix is not in the
detector at all: `groups.SOURCE_GRIDS` is one dict entry saying this source is
2x2 by construction, checked before any geometry runs. Exact where a threshold
change would have been a corpus-wide risk.

**What the split costs, measured before it was booked.** 48,032 sheets x 4 =
~192,000 new 64x64 rows. The split pass itself is **~30 minutes of CPU** (20
sheets cut in 0.6s of work). Downstream, at the rates already on this file:
embed-image + embed-naflex 2 x 192k / 61.5 img/s = **1.7h**, florence2 +
wd-tagger at ~55 img/s **~2h**, `attrs` at the pipeline's observed 137 rows/min
**23.4h** - which is +43% on the current 54h `attrs` backlog and the whole of
the cost. `caption-joycaption` inherits 192k more of an 844k backlog it has not
started (9 of the 6,807 existing lpc cells have one). **~27h of card, ~87% of it
`attrs`.** One thing that could cut it and is not yet known: `attrs` runs once
per variant family, and four views of one character may cluster into one family.

Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad split --redo \
  --where "source='hf:lpc-4view' AND coalesce(sheet,-9) <> 4"
```
