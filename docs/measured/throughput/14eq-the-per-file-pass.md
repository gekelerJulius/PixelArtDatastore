# § 14eq. The per-file pass: one decode where there were four, and no full scan per chunk (2026-09-23)

The question was what each stage pays per file and per chunk, over a 6.3M-row
corpus with a 2M+ backlog behind `clean`. Each fix below was measured on the
live store before it went in. The figures are also in the comment beside each
change.

**A pending query read every pending row.** `ORDER BY dupes.last() LIMIT n`
made Postgres hash all ~2M suspect edges and sort the whole pending set in
order to return 2,048 rows. That cost 1.2-3.1 s a select on an idle store and
8.5 s under the pipeline, once per chunk per stage. `dupes.first` splits it
into two LIMITed halves, originals and then suspects. The suspects half runs
only when the originals come up short, and the probe is a scalar subquery, so
the planner cannot hoist it back into the hash. The order is unchanged.

| stage | before (ms) | after (ms) |
|---|---|---|
| sign | 2,855 | 92 |
| clean | 1,978 | 34 |
| split | 3,122 | 97 |
| arrival | 1,172 | 11 |
| suspects | 1,182 | 6 |

**`clean` now does the work of three more stages.** `measure`, `sign` and
`split` each decoded the file `clean` had just written. `sign` ran at 16 rows/s
on the pipeline parent's threads and was 2.1M rows behind. `split` ran at 23
rows/s and was 2.65M behind. The clean worker now computes all three off the
pixels it already holds (`clean._derive`). Each part that fails leaves its
column NULL, so its own stage picks the row up as before.
`tests/test_clean.py` checks that the fused columns equal what the three
stages compute from the written file. The fused path found a real bug:
`keyframes()` left a GIF seeked to its last frame, so a short animation was
cleaned from the last frame while every other stage read the first.

**Inside `clean`, 250 pending rows took 345 s** (`probes/clean_phases.py`).
The four biggest costs were these:

| where | before | fix |
|---|---|---|
| `detect_scale` on lossy files | 77.6 s (2.6 s an image) | sample 512 content blocks first; the full median runs only for a k the sample cannot rule out (3 SE, p < 0.0014 per k), and it is reused as the downscale |
| `_as_uint32` | 24.7 s | a big-endian view of the four bytes instead of an integer dot product |
| `_assign`'s KD query | 19.6 s | query once per distinct colour and fan the answers out |
| `pixel_scale` | 18.2 s | neighbour-equality masks built once; every k is then a lookup |

For lossless files, the downscale is now a stride. `pixel_scale` has already
proved every block constant, so the median `downscale` sorted for was the
block's top-left pixel. Palette work is 0.5% of the backlog's clean time, so
it was left alone.

**Derived WebP is written at method 1, quality 0.** For lossless WebP,
"quality" is the encoder's effort and not fidelity. On 158 derived files it
took 65 ms against 192 ms at method 2 / q100, for 1.24x the bytes. Method 1
q25 was 93 ms at 1.10x, and method 0 was 44 ms at 1.73x. The owner chose
method 1 q0 and took the bytes. `exact=True` stays.

**`pixels` stats are capped at 2048².** 70% of the stage's time went to the
7% of images still over that size after `clean`: phone photos and paintings,
never native pixel art. Every one of the twelve axes is a mean, a quantile or
a rate, which a NEAREST subsample estimates. Rows measured before the cap are
at full resolution, so for images above it the old and new values are close
but not equal. The owner chose the cap.

**`embed-image` was starved by its own process.** It measured 60 img/s
standalone and about 12 in the pipeline, with the card at 9%. Three fixes:

- SigLIP's image processor (PIL and numpy, 50 ms an image) moved off threads
  that shared the parent's GIL with three other lanes, onto 6 processes. It is
  the same processor and the same float32 output.
- The processes hand batches over through tmpfs instead of the result pipe.
  A 56 MB batch arrived in 64 KB reads, each of which retook the GIL: 1.44 s
  a batch against 0.07 s.
- `store` moved off the GPU thread onto 16 connections. Each insert updates a
  20 GB HNSW graph that is mostly not in `shared_buffers`: 9 ms warm and
  131 ms cold. One connection managed 26-91 inserts/s, and 16 sustained 405/s.

The last five minutes in the pipeline: **20.5 img/s**, with `nvidia-smi dmon`
alternating between 55% and 100% SM at 140-174 W. Before these fixes it was
12-13 img/s at 4-9%. The lane shares the card with the captioners, so this is
a pipeline rate and not the stage's ceiling.

**`sign` and `split` run on the shared process pool.** `sign` used to run on six threads
behind the parent's GIL. Most rows are now signed inside `clean` anyway.

**Loading the vectors uses binary COPY.** psycopg decodes each `halfvec`
separately, which is 3,003 rows/s. `suspects._iso` loads the whole corpus on
every pipeline start, so a restart cost 24-30 minutes with the captioners'
gate waiting on it. A binary COPY row is fixed-width, so a buffer of rows is
one `np.frombuffer`. That reads 131,618 rows/s on the same 150k-row sample,
with identical ids and values (`dupes._copy`).
