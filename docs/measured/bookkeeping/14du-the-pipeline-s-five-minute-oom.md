# § 14du. The pipeline's five-minute OOM loop was one matrix read three times (2026-09-17)


`pad-pipeline` had been killed at `MemoryMax=64G` twenty-one times in twenty-four
hours, every one of them inside `suspects._iso`. The `ponytail:` comment on that
function quoted its own ceiling — "the corpus matrix is read once per process
(~104s, 3.2 GB)" — and the corpus had passed it: **3,150,189 vectors x 1152
float32 is 13.8 GB**, and nothing in the function was sized for that.

It was three separate copies of one matrix, and the fix was to stop having a
second implementation at all. `outliers.isolation` computes the same axis over
the same table, through `dupes.vectors` and `dupes.chunk_sim`, which carry every
guard `_iso` was missing: fp16, a card that falls back to the CPU, and `then=`
so the `topk` runs inside the guard rather than one line outside it. `_iso` had
its own numpy loader and its own `@ cv.T`. `pend` already requires an
`emb_image` row, so those ids *are* rows of that matrix and `chunk_sim` can take
them by index — one `hasattr(i, "__len__")` in the slice it was already doing.

Three things were wrong and only the first was the one being looked for:

* **`np.stack` over a list of 3.15M `frombuffer` views** held the views and the
  stacked copy at once: 27.6 GB before anything was computed.
* **`dupes.vectors` was worse, and it is the shared loader.** `fetchall()` held
  the blobs (14.5 GB), `b"".join` their concatenation (another 14.5), and
  `.copy()` a float32 matrix (13.8) — **41 GB for a return value that was always
  fp16.** Filling one preallocated fp16 array from the cursor is 7.3 GB.
* **`ORDER BY image_id` on the embedding column made SQLite materialise every
  blob in its sorter**, and `temp_store=MEMORY` (db.py) means in ours. That was
  14.5 GB that no profile of the Python side would ever show: measured, the
  rewritten loader still peaked at **21.1 GB** for a 7.3 GB array. Ordering the
  *ids* costs nothing, and the second scan then knows each row's slot before it
  reads it. A row retired between the two scans leaves its slot as zeros, which
  is cosine 0 to everything — a non-neighbour — where `np.empty` would have been
  a wrong `emb_iso` for whoever it landed beside.

The fourth was a constant. `chunk=1024` was written against 690k rows, where a
chunk x N fp16 matrix is 1.4 GB; at 3.15M it is 6.1 GB, and `chunk_sim`'s
fallback buys nothing because the CPU has no more room for it than the card.
`dupes.sim_rows(n)` sizes it from a byte budget instead — 359 rows at today's
corpus — and both callers use it. `sim.float()` before the `topk` went with it:
the matmul already ran in fp16, so up-casting the whole chunk bought no
precision and doubled it. `.values.float()` after is the same number.

Measured on the live store, `PAD_DEVICE=cpu`, peak RSS:

| | corpus load | one chunk | topk |
|---|---|---|---|
| before | 21.1 GB | 21.1 | 21.1 |
| after | **7.9 GB** | 9.5 | **10.5** |

...against ~40 GB on top of torch for the original, which is the number that met
the 64 GB cap. Only the 7.9 GB still scales with the corpus, and it is the matrix
itself; everything above it is now a budget.

`emb_iso` recomputed on 400 rows that already had one differs by a mean of
**-0.0008** and at most 0.026, which is drift and not arithmetic: those values
were written by the corpus-wide pass at a smaller corpus, and more neighbours is
exactly a slightly *less* isolated image. `_iso` now agrees with
`outliers.isolation` where it used to disagree with it — both are fp16 through
the same loader.

**Result: 279/279 tests pass, the pipeline has been up through two 16,384-row
`suspects` chunks with a 3,156,497-vector load in each, peak RSS 19.4 GB of
64 GB, no kill.** The lesson is the one the entry's own stale comment already
told: a `ponytail:` ceiling quoted in a comment is a claim with a date on it, and
this one had been false for a million images.
