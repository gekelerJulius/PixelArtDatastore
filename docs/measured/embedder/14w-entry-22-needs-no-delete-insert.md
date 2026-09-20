# § 14w. Entry 22 needs no delete, and `INSERT OR REPLACE` never worked on vec0 (2026-09-05)


Entry 22 said "`DELETE FROM emb_image` in batches, then the `embed-image` stage
the pipeline already runs", and that "no new code is wanted: the delete *is*
the whole change". Both halves are wrong, and the second is why the first
looked necessary.

`embed.run_images` pends on `id NOT IN (SELECT image_id FROM emb_image)`, so
**the delete was only ever a way to make rows pend** - not a requirement of the
write. Its price was the whole corpus blind for the 3.82 h of the pass (§ 14v):
`dupes`, `notpix`, `outliers`, `groups.sheetness`, `align`, `neighbours` and
`pad search` all read that table, and it violated this repo's oldest rule for
nothing.

**The replacement is an id watermark**, the same idiom `caption.run` already
uses for its `redo` epoch and for the same reason - during a re-run "already
done" cannot be "has a row", so a 3.8h pass needs some other way to resume.
Rows go in `id` order and `store` commits per batch, so the last id yielded is
an exact resume point, and `pad embed siglip2 --redo <id>` restarts there.

### The bug the unit test found before the pass did

`store()` wrote `INSERT OR REPLACE INTO emb_image`, and **sqlite-vec v0.1.9
does not implement REPLACE on a vec0 primary key** - it raises `UNIQUE
constraint failed on emb_image primary key`. So the clause had been a plain
INSERT for as long as it had been written that way, and nothing noticed,
because the only caller selected rows that had no vector. Pointing a re-embed
at it would have failed on the first batch of a 3.8h job.

`UPDATE emb_image SET embedding = ? WHERE image_id = ?` **does** work, and is
what `store(..., replace=True)` now does, falling back to INSERT for the rows
in an id range that genuinely have no vector yet. Checked directly against the
extension rather than assumed:

| statement | vec0 v0.1.9 |
|---|---|
| `INSERT OR REPLACE INTO t (image_id, embedding)` | **UNIQUE constraint failed** |
| `UPDATE t SET embedding = ? WHERE image_id = ?` | OK |

The test that caught it is the one that asserts the stored vectors **changed**.
An earlier version asserted only that the row count never dipped or grew, and
that passes against a table nothing is written to at all.

### Two more things the dry run found

**`ingest.unusable` must not fire during a redo.** A row being re-embedded
already has a vector, so it is in nobody's pending set and cannot starve the
stages below it - which is the entire justification for that call. Left in, one
transient decode failure would delete the clean file of a perfectly good row,
or retire it, with 845,414 chances to do so.

**The CLI path had no `clean_path IS NOT NULL`.** The pipeline's stage passes
`CLEANED`; `cmd_embed` defaulted to `where="1"`. On the normal path that is
harmless - an uncleaned row has no vector and is pending `clean` anyway - but a
redo would have re-encoded those rows *from the JPEG-damaged original*, which
is the exact dependency CLAUDE.md says every GPU stage carries.

### It works, measured on the store

`probes/reembedcheck.py`, run against the live corpus with the pipeline stopped:

* 4,000 identical-pixel pairs, **400 below cos 0.99 - 10.0%**, reproducing
  § 14l's headline figure exactly.
* Re-embedding 27 rows through `run_images(redo=...)`: `emb_image` **845,414 ->
  845,414**. Nothing deleted, nothing added.
* **20 of 20 repaired pairs now >= 0.999**, minimum 0.9998, from 0.7352-0.7610
  before. That is entry 22's stated yardstick, collected on a sample before
  the pass rather than after it.

The probe's first query also ran past ten minutes with no output: two
`IN (SELECT image_id FROM emb_image)` clauses beside a self-join each build a
transient index over 845,414 vec0 rows. The join alone is `SCAN a` + `SEARCH b
USING idx_pix_sha`; the vector lookup belongs in Python, one primary-key hit
per candidate. § 13c's lesson, on the virtual table this time.
