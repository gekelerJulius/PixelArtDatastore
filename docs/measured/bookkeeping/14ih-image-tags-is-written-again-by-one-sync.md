# § 14ih `image_tags` is written again, by one sync

2026-10-13. Entry 131. `content_tags`' `kind = 'tag'` arm reads `image_tags`,
and no stage had written that table since 2026-09-15: 14,216,590 rows over
746,146 images, highest id 3,210,238, against 3,933,204 `wd-tagger` rows in
`captions`. A tag query through the documented view missed 81% of tagged
images.

**The table stays; the view does not unnest the list.** `WHERE tag = 'robot'`
over `unnest(string_to_array(text, ', '))` plans as a parallel seq scan of
`captions` (cost 1,083,375), because the predicate does not push through the
unnest. The same question through `idx_tag` is an index-only scan, cost 2,550.

**One writer.** `ingest.sync_tags(db, ids)` deletes the wd-tagger rows of
`ids` and re-inserts them from the comma list, in the caller's transaction.
`caption._write` calls it for the tagger's batch, `ingest.retire_captions`
after its delete, and `pad sync-tags` over every id window, which is the
backfill and what follows a restore from `captions_retired`.

| | before | after |
|---|---|---|
| rows | 14,216,590 | 75,471,589 |
| images under `kind = 'tag'` | 746,146 | 3,933,204 |
| `wd-tagger` captions with a non-empty list | 3,933,204 | 3,933,204 |
| tag rows with no caption behind them | - | 0 |
| live images | - | 2,203,603 |
| table + indexes | 2.1 GB | 14 GB |

`EXPLAIN ANALYZE` of `SELECT image_id FROM content_tags WHERE kind = 'tag' AND
tag = 'robot'`: index-only scan of `idx_tag`, 99,786 rows in 101.7 ms, no
scan of `captions` or `images`. Both halves of the entry's yardstick hold.

**Cost.** The backfill ran beside the pipeline in 2,048 s, 36,850 tags/s. At
19.2 tags an image that is 0.52 ms an image on the tagger's write thread, 3%
of the 17.4 ms an image the stage takes at 57.4 img/s (§ 14hq). That is
derived from the backfill; the stage's own rate was not re-read, because
`caption-wd-tagger` did not hold the card during the pass.

**Not fixed here.** Without `kind`, the view's other arms still scan:
`image_side` for the uploader's tags and `image_facets` for the facets. That
was true before and is not this entry's yardstick.

`tests/test_ingest_retire_captions.py` holds the sync and the retirement.
