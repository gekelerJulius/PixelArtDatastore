# § 14bj. § 14bg's "3 of 108" was a join bug: 82 of 166 pairs have both sides live, and 23 of them are `frame`/`different` (2026-09-08)


**Corrects § 14bg.** That section concluded `pair_verdicts` "can never be an
instrument of this kind" from a count of 3 pairs with both sides live. The
count was wrong and the conclusion with it.

A `pair_verdicts` row is keyed by the path `/pairs` *displayed*, which is
`coalesce(clean_path, path)` - the derived file for a live image, the original
for a retired one. Joining on `images.path` alone therefore misses every live
image that has been cleaned, which is nearly all of them.

| kind | both sides live | judged |
|---|---|---|
| copy | 15 | 84 |
| recolour | 44 | 49 |
| frame | **16** | 17 |
| different | **7** | 16 |
| **total** | **82** | **166** |

All 163 distinct images in those 82 pairs have an `emb_image` vector - 163 of
163, no attrition at all. Confirmed three ways: a path->id map built in one
pass over `images` (both columns), a direct `i.path=v.a OR i.clean_path=v.a`
join, and a temp table, all agreeing.

**The half of § 14bg that survives.** A GIF is one `images` row, so an
animation-frame pair still cannot be derived from the columns; `frame` exists
only where a pack shipped the frames as separate files, and `pair_verdicts` is
the only place it is written down. That was the reason the class was missing
from § 14bg's two populations, and it stands.

**The half that does not.** "A labelled pair has a retired member by
construction" is true of `copy` and only of `copy` - 15 of 84 - because
judging a copy is the act that retires one side. `recolour` is kept on purpose
(CLAUDE.md: a recolour is a second answer to the colour half of `attrs`), and
`frame` and `different` are 16 of 17 and 7 of 16, so the hand labels are a
small but usable vector population, including the one class nothing else has.

23 `frame`/`different` pairs is a tiny arm and any AUC off it needs the
interval quoted beside it, per § 14bg's own third correction. But "tiny" is a
different claim from "impossible", and § 14bg made the second one.

Found by the session working entry 16, which is also scoring those 23 pairs
(`probes/pairs_sep.py`, reusing `dupes_sep`'s `stored`/`fresh`/`cosines`/`auc`
so the numbers are comparable to § 14bg's). `probes/dupes_sep.py`'s docstring
is corrected in place - it is code, not the log.
