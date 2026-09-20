# § 11. The audit's three leftovers, closed - and one repro that no longer repros (2026-09-03)


§ 10 left four things that were minutes rather than research. All four are
done; two of them produced a number worth keeping.

**The orphan `align` rows are gone.** 22 rows over 7 images pointed at ids that
`retire` had removed before it cleared `align`. Pure derived data, so
`DELETE FROM align WHERE image_id NOT IN (SELECT id FROM images)`. One of the
seven was in `neighbours`' flagged set (pending 9,324 -> 9,323), which is
exactly the row that would have had a caption written against a dead id on the
next pass.

**align's chunk: the pending query is a fixed cost, and the scheduler was
paying it 8x over.** Timed on the live corpus with the lane stopped:

| chunk | pending query | per row |
|---|---|---|
| 256 | 0.38s | 1.47ms |
| 2048 | 0.35s | 0.17ms |

The query does not get cheaper with fewer rows - it is one scan either way - so
the whole of it is amortised over the chunk. Over the 694,682 rows queued for
the current redo that is **15 minutes per corpus pass**, and align runs the
corpus more than once (every tower change forces a `--redo`, and each of
`artist-focus`'s 532k rows puts its image back in the per-source pending set).
`pipeline._align` now passes `limit=n*8, batch=512`, as `_neighbours` already
did. `batch` has to move with `limit`: `align.run`'s 2048 default is the 2.6GiB
activation `cli.add_align` warns about, and `limit=256` was the only reason it
never materialised.

**dhash earns its extra pairs. It was not close.** The question was
whether `dhash`'s candidate set is redundant beside `phash`'s, and it could not
be read off the `dupes` table, because `--apply` retired every survivor above
the veto and `retire` deleted its rows - both methods' `max(cos)` is exactly
0.99, the cut. So both sets were regenerated in memory with the same faiss kNN
`dupes.near` uses (k=32, Hamming <= 8), on today's 694,682 images, and joined
back to the cosines already stored:

| set | pairs | scored | >= 0.95 | >= 0.90 |
|---|---|---|---|---|
| both methods | 1,020,023 | 871,850 | 316,284 | 686,388 |
| dhash only | 8,077,796 | 4,877,908 | 374,391 | 1,586,018 |
| phash only | 6,920,079 | 4,293,943 | 445,921 | 1,726,235 |

The two methods agree on **11% of dhash's pairs and 13% of phash's**, and the
pairs each proposes alone are not junk: dhash-only contributes 374,391 pairs the
embedding scores at 0.95 or better, within 16% of what phash-only contributes.
The decision rule was "if it is near zero, drop the method"; it is
not near zero, so **dhash stays** and the veto keeps its second half.

Two censoring effects, both stated because § 5 exists: the `>= 0.95` counts are
lower bounds over the pairs an *older* `near()` run had already recorded and
scored (56% of today's pairs), and the survivors above 0.99 were retired out of
the table entirely. And the low overlap is partly a k-truncation artifact - on a
corpus this repetitive both neighbour lists saturate at k=32, so they diverge
partly by being truncated, not only by disagreeing. Neither touches the
decision: the operational question is what the extra pass buys, and it buys
374k high-cosine pairs the other method's list did not contain.

**And the § 7 repro does not reproduce.** Entry 9 is an upstream report, so the
first step was to re-take the repro on the same build (`llama-server` 0.1.2-dev
build 1, commit `dc72703`) and the same `qwen-daily` cmd. **65 requests, 0
aborts**, in three arms, every one of them real corpus text rebuilt into the
shape `raw_text` used to build before it de-duplicated:

| arm | prompts | aborts |
|---|---|---|
| a synthetic 66-char line, duplicated | 2 | 0 |
| freepixel/searx rows whose `alt` or `description` repeats the `title` verbatim | 25 | 0 |
| the same over `reddit:*` rows, 46-164 chars | 20 | 0 |
| near-identical pairs differing by one digit (`... 028 v2` / `... 029 v2`) | 20 | 0 |

The first arm is the § 5 mistake again and is only listed because it was run
first; the other 65 are corpus text. So the report cannot be filed as it stands:
a bug report whose repro does not fire is worse than none, and this is now the
second time this crash's conditions have turned out not to be the ones written
down. What changed between 2026-09-02 and today is not known - nothing in the
config or the build moved, and the crashing texts themselves were never
recorded, which is the actual lesson.

**The stderr capture is done, and `logLevel` was not it.** Entry 9 said the
capture was a `logLevel` change in the llama-swap config. It is not: set to
`debug`, restarted, and driven with 65 requests and a model load and unload,
llama-swap (v250, `60226b6`) logged **not one line of the upstream's own
output** - not to the journal, not to its own `/logs`. What `debug` does buy is
the distinction between `process exited cleanly` and a crash, which is worth
keeping.

The capture is a four-line wrapper instead, `scripts/llama-server-logged.sh` in
the locag repo, with the `llama` macro pointing at it rather than at the binary
- `cmd:` is split into argv rather than run through a shell, so the redirect
cannot live in the config. Verified: `logs/llama-server.log` now carries
llama-server's own stderr, timings and all, for all three models. That is entry
9's yardstick met (the next upstream death arrives with an error message);
the report itself waits on a repro that fires.
