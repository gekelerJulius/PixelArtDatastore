# § 14hq. `caption-wd-tagger`'s missing third of the card was a sort, a write and a short read-ahead: 38.7 -> 57.4 img/s, 66% -> 93% (2026-10-09)

todo/138 asked why the tagger ran 41 img/s with the card at 70% against a
compiled forward of 58, and proposed the copy to the card (a pageable fp32
tensor, a cast, a `.cpu()`). `probes/wd_split.py` times each half alone on the
same 1,600 pending rows, `probes/wd_run.py` times the stage's own runner with
the main thread's non-card time split out, and
`probes/throughput_matrix.py caption-wd-tagger --secs 75` is the yardstick.
Pipeline stopped, scrapers up, 4.59M rows pending. Lines in
`logs/throughput-matrix.log`.

## It is not the forward line

| alone, 1,600 images | img/s | card |
|---|---|---|
| `caption.prepare`, 4 threads | 560 | - |
| the tagger's `prep`, 3 threads | 727 | - |
| forward, tensor already on the card | 57.9 | 94%, 186 W |
| copy fp32 pageable + forward (what the stage does) | 60.6 | 99%, 199 W |
| copy fp16 pageable + forward | 60.9 | 99%, 198 W |
| copy fp16 pinned, non-blocking + forward | 61.3 | 98%, 195 W |
| `caption.tagger` over images in memory | 59.8 | 98%, 199 W |

The three copies are within 0.7 img/s of each other, 1.2% of the rate, and
that is the most the entry's cast-and-pin could have been worth: not adopted.
`tagger()` fed from memory saturates the card. The loss is in what feeds it
and what follows it, in `caption.run`.

## Where it was

`caption.run`, two calls of 2,048 rows:

| | img/s | card | select | write | wall |
|---|---|---|---|---|---|
| as it was | 38.7 | 66%, 139 W | 21.2s | 8.5s | 105.8s |
| pending index keyed in the runner's order | 47.6 | 75%, 161 W | 1.2s | 9.0s | 86.1s |
| ...write on its own thread, 64 decoded ahead | **57.3** | 94%, 190 W | 2.2s | (8.9s, off the thread) | 71.5s |

**The select was a sort of the whole backlog.** The runner asks for
`ORDER BY -pix_conf, id LIMIT 2048` and the stage's partial index was on
`(id)`, so every call read all 4,585,863 pending rows through it (35M buffer
hits), ran `dupes.last()`'s probe on each and top-N sorted them: 13.1s under
`EXPLAIN ANALYZE`, 10.6s a call in the run, a fifth of the wall with the card
idle. § 14hp's "1.6s of a 75s run" was read off a profile of one call and was
wrong. Revision 0016 keys the two captioners' indexes on `((-pix_conf), id)`
(`pg.PIXEL_FIRST`), built before the `(id)` ones are dropped; the same select
is an ordered index scan that stops at 2,048 rows, 56ms. The cost grows with
the backlog; § 14hh's ~5s a chunk "to be picked", answered there with bigger
chunks, is probably the same sort on a smaller one (not re-measured).

**The write was server time on the card's thread.** An upsert into `captions`
and a non-HOT update of `images` per row, 2.2ms each, 9.0s of 86.1s.
`caption.run` now sends each `COMMIT_EVERY` batch to one writer thread with
its own connection and waits for the previous batch before sending the next.

**The decode read-ahead was 8 images under a batch of 32.** The tagger pulls a
batch on the thread about to run the forward, found 8 ready and waited for 24:
55.1 img/s at 89% against 59.6 at 98% with 64 ahead (`wd_split`'s last two
rows).

## The yardstick

| `throughput_matrix caption-wd-tagger` | img/s | card |
|---|---|---|
| before (§ 14hp) | 41.2 | 71%, 155 W |
| after, 6,144 rows in 107s | **57.4** | 93%, 191 W |
| `caption-florence2` before, 1,024 rows | 9.6 | 86%, 169 W |
| `caption-florence2` after, 1,024 rows | 10.2 | 95%, 178 W |

The bar was 50 img/s at 85%. 4.59M pending is 22.2h at 57.4 and was 31.0h at
41.2; the forward alone is 57.9, so what is left is the model. `tagger()` is
untouched, so the tags are the same function of the same pixels. florence2
shares the runner and its index moved with it: one cell each side, so +6% is
a direction and the card's 86% -> 95% is the firmer half.

## Found on the way

The index build waited ten minutes on a scraper that was "idle in
transaction" for sixteen: `scrape.harvest`'s `fresh()` opened one with its
`seen` lookup and nothing closed it while the listing generator was slow. It
commits after the lookup now. The same scraper (`pad-scrape`) had been in a
restart loop on `reddit_authors` subtracting an int from a `timestamptz`
(`at - 86400`); fixed in the same edit, not measured further.

`attrs` orders by `-pix_conf` as well, through a wider filter
(`variants.not_inherited()`); its index is still on `(id)` and its select was
not timed here.
