# § 14jh. Partitioning `images` on `state` buys little, and breaks a unique key (2026-10-17)

**Entry 150 is closed on its cheaper first read.** `images` holds 24.26M rows,
17.9M of them rejected: 14 GB of heap and 27 GB of index. The entry's premise
was that every index and scan pays ~3.8x for rows nothing reads. The index
list says otherwise:

| what | size | why it spans every state |
|---|---|---|
| 26 `idx_pend_*`, `idx_live_added` | ~7.9 GB | already partial on `state = 'live'` - pay nothing for rejects |
| `idx_retired` | 0.8 GB | partial on `state <> 'live'`, the `/rejects` page |
| `images_path_key` (unique) | 4.9 GB | ingest's dedupe: a re-scrape must find the rejected copy, or a retired file comes back |
| `idx_sha`, `idx_pix_sha`, `idx_shape_sha` | 5.8 GB | the same, by content; `retire_copies` and `dupes --apply` read rejects on purpose |
| `images_pkey` | 2.0 GB | every FK and id lookup, `pad restore` included |
| `idx_dims` | 0.5 GB | |
| **`idx_path_trgm`** | **7.5 GB, 4 scans ever** | **nothing: its one query is live-only** |

So the indexes that do pay for rejected rows pay for them *on purpose*: they
are how a rejection stays a rejection. And Postgres cannot enforce
`UNIQUE (path)` on a table LIST-partitioned by `state` - a unique constraint on
a partitioned table has to contain the partition key - so the partition would
trade away the dedupe guarantee for a smaller heap. Autovacuum on `images`
ran today and the table carries 285k dead tuples of 24.3M (1.2%); nothing
there needs fixing.

What the read did find is the trigram index. Browse's `?q=` path branch is
its only user and the outer search already seeds `state = 'live'`, so 0024
rebuilds it partial on live rows, with the predicate written into the branch
so the planner can match it: about a quarter of 7.5 GB and of its write cost
on every arrival, for identical results.
