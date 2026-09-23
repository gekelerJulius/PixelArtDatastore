# § 14ca. The repair ran: 12,930 images back, 10,241,811 cosines re-scored on today's pixels (2026-09-10)


Both halves of entry 16's step 1 and 2, with the pipeline left running - neither
touches the card.

**The restore.** `pad restore --reason 'duplicate of %' --relation 'different
canvas'`, 12,930 rows, ~8 minutes at 26 rows/s (`ingest.add` re-extracts
features per file). **12,930 restored, 0 still rejected** - not one of them is
something today's ingest filter rejects on its own account. The corpus is
1,183,574 -> **1,196,504**, and the restored rows pend the whole derived chain
behind them. What the restore costs to reverse is worth knowing: `ingest.restore`
deletes the `rejects` row, so the `relation` the audit wrote and the keeper the
reason named are gone from those 12,930 rows - re-retiring them is possible,
recovering *which* keeper displaced them is not.

**The re-score.** The whole `cos` column, not a scoped subset: nothing records
which rows were re-cleaned before `clean.run` learned to null it, and the
current `emb_image` is entirely post-re-clean (embed-image pending was 0), so
re-scoring everything is the only reading that is uniformly correct.

| | |
|---|---|
| pairs | 10,241,811 |
| null out, chunked at 200k | 7s |
| load the 1.19M x 1152 fp16 matrix (CPU) | 56s |
| score | 207s |
| `cos IS NULL` after | 0 |
| `cos = -2` (no vector to compare) after | 0 |

Priced on a 200k slice first, as a kill-gate should be: 60s for the slice of
which 56s was the one-time vector load, so the marginal rate is ~50k pairs/s
and the whole table is minutes, not the hours the row count suggests.

**What the fixed pixels now propose: 25,569 pairs at or above VETO** (12,546
`dhash`, 12,774 `phash`, 249 `sha256` - the last are duplicates by definition).
Every one of them is a pair the *old* cosine put below the cut, because
`dedupe` deletes the rows of everything it takes. **No `--apply` was run**: by
§ 14by the `moved` class wants judging on the re-scored table first, and the
12,930 restored images carry no `dupes` rows at all until a hash pass proposes
them again.
