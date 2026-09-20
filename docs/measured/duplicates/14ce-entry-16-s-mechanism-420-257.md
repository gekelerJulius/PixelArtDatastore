# § 14ce. Entry 16's mechanism: 420,257 edges by path, every runner works a suspect last, and 277,508 images are back (2026-09-11)


§ 14by and § 14bz settled what the 2026-08-31 `dupes --apply` was worth; this
is what replaces it. A duplicate is now recorded and worked last, never
retired on a cosine.

**The graph, snapshotted by path.** `dupe_edges (path, keeper_id, keeper,
relation, cos, origin, at)` holds one row per "this image duplicates that
one". By path, because `ingest.restore` re-adds a file under a new id and
deletes the `rejects` row whose reason was the only place the keeper was
named - § 14ca lost 12,930 edges exactly that way. `pad dupes --snapshot`
copies every `duplicate of <id>` retirement in, resolving the keeper's path
through the live store and then through a decompressed backup:

| source | edges |
|---|---|
| live `rejects` | 404,338 |
| `library-20260910-0438` (before § 14ca's restore at 12:31) | +12,930 |
| `library-20260904-0437` (retirements restored between the two) | +2,989 |
| **total** | **420,257** |

Keepers no store names any more: all **87,714** of the rows `variants.audit`
never reached (their keeper was retired before the oldest backup), and 4
others. `ingest.restore` now writes a duplicate's edge in the same transaction
that deletes its rejects row, so this cannot recur.

**The ordering.** `dupes.last()` is the first `ORDER BY` key of all fourteen
runner selections: 1 for a row with an edge whose keeper is in the corpus (or
unnamed), whose cosine on today's vectors is NULL or at least `VETO`, and that
no person has called a frame or a different drawing. An ORDER BY and never a
WHERE, so every stage still reaches zero. Priced before and after the table
existed:

| selection | without | with |
|---|---|---|
| a prototype over all 1.2M rows, a quarter suspect (temp table) | - | 1.18s |
| the same ordering read off the live `dupes` table instead | - | **12.0s** |
| `attrs` (78k pending) | 1.57s | 2.00s |
| `embed-text` (103k pending) | 0.66s | 0.87s |
| `embed-image` (34k pending) | 1.15s | 1.37s |

The 12.0s is why proposals are copied into the edge table (`dupes.propose`)
rather than joined at read time. Against the chunk each selection feeds, the
cost is small everywhere except `embed-text`, whose ~1.74s chunk (§ 10c) now
carries +0.21s; `embed-image` ran 256 rows every 7.5s at 100% card right after
the restart. `tests/test_pipeline.py` pins that every runner orders on it.

**`--apply` retires proved copies only** (equal non-empty `pix_sha`), and
writes the edge first. `rescore` puts today's cosine on every edge whose two
sides have vectors, and `propose` replaces the `veto` edges from the live
pairs; neither has run yet, because the restored rows have no vectors until
`embed-image` reaches them.

**The restore.** `pad restore --reason 'duplicate of %' --relation-not copy`:
**277,508** images (189,794 `moved`, 87,714 unaudited), **0** rejected again,
in **343s - 809 rows/s**, with feature extraction moved onto 8 threads. § 14ca
was 26 rows/s on the calling thread; the mix here is mostly small
opengameart sprites, so read the rate as a property of this pass, not a
constant. The corpus is **1,491,649**, of which **290,379** sort as suspects
(293,427 carry an edge; the rest have a keeper that is gone or a verdict that
cleared them); § 14ci corrects both.

**The yardstick holds within a stage.** Pending rows split by `dupes.last()`,
at 15:05 with the pipeline up, after § 14ci (`probes/dupes_last.py`):

| stage | pending | suspects | originals |
|---|---|---|---|
| `stats` | 21,190 | 21,190 | **0** |
| `embed-image` | 79,951 | 79,951 | **0** |
| `sign`, `dither`, `aa`, `caption-wd-tagger` | 138,694 | 136,580 | 2,114 |
| `caption-florence2` | 138,339 | 136,580 | 1,759 |
| `embed-text` | 111,296 | 0 | 111,296 |
| `attrs` | 70,595 | 2,446 | 68,149 |

The two stages being worked have no original left while 101,141 suspects
drain. The 2,114 originals in the stages below `stats` are waiting on the
scheduler, not on this order: `dupes.last()` sorts inside a stage, and the CPU
lane still runs a suspect's `stats` before an original's `sign`. Neither the
suspects nor the originals are stuck, since every stage reaches zero either way.
`attrs`' 2,446 pending suspects are rows captioned before today, now suspects
under the snapshot, so they neither confirm nor refute anything; the restored
rows reach `attrs` only through the captioners, which are ordering them last.
