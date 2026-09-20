# § 14i. The re-tag landed, and the chain behind it found two ceilings (2026-09-04)


845,423 rows in 4h30m, `done`, nothing left on the cutoff. The card sat at
100% sm and 185-198W of a 200W cap for the whole pass; the average rate was
**51.0 img/s**, below the 55.0 the bench predicted and below the 56.8 the first
ten minutes ran, because the later id ranges carry physically bigger images to
decode. A rate measured on the low-id prefix is a rate measured on the small
images.

**The fix is visible in the aggregate, which is the cheap yardstick.** The pass
runs in id order, so mid-pass the table holds both populations at once - old
buggy rows for images not yet reached, new rows for those done. Sampled at
278,465 new against 426,994 old, as a percentage of rows carrying the tag:

| tag | old (buggy) | new |
|---|---|---|
| `blue hair` | 4.68 | 2.49 |
| `orange hair` | 0.29 | 2.23 |
| `red hair` | 0.90 | 3.69 |
| `blue eyes` | 5.47 | 12.59 |
| `red eyes` | 1.05 | 3.49 |
| `blue sky` | 0.86 | 3.42 |
| `orange sky` | 1.33 | 0.80 |

Blue hair outnumbered red 5:1 before and is outnumbered 1.5:1 after; `blue
eyes`, the most common Danbooru tag there is, more than doubled. Not a paired
comparison - the two halves are different images - but no id ordering explains
a 5:1 hue inversion. Ten rows checked by eye against their derived PNGs agreed
(9 clean; the tenth called a pink sky `blue sky` over cyan water, a tail
misfire, not a channel error).

**`align --redo` OOM'd on the first attempt, and the cause was the re-tag.**
`--batch` counts *images*, but `embed.query_text` did one forward over every
phrase handed to it. Before the re-tag, tagger output repeated enough that
dedup collapsed a 2048-image chunk to roughly 2048 phrases, which is what
`add_align`'s comment assumes; every image now has a distinct tag list, so a
chunk is ~4.7k phrases and the text tower died at "tried to allocate 2.73 GiB"
with the card otherwise empty. `finetune.py` already carried its own loop
around `query_text` for the same reason - the tell that the ceiling belonged
inside the function. `embed.TEXT_BATCH = 1024` now bounds it there, and
`--batch` is a memory-free choice again. The pass then ran 807,649 images in
~55 minutes (230 img/s), leaving 12,849 below `GATE`.

**`emb_text`: 692,812 rows dropped in 83s**, batched 20k with a commit each.
Only the 312 belonging to images with a `merged` caption were kept, because
`attrs --redo` deletes those itself (`attrs.py:597`).

**`attrs --redo` is not 2,164 rows unless you say so.** `redo=True` drops both
the `style IS NULL` test *and* the variant-inheritance clause, so a bare
`pad attrs --redo` selects every image with a non-merged caption: **845,414
rows**, weeks of card, where the intent was the 2,163 whose facets were
computed from buggy tags. The command is `--redo --where "style IS NOT NULL"`.

**18 of those 2,163 returned HTTP 500, and it is the KV cache, not the data.**
`logs/llama-server.log` says `failed to find a memory slot for batch of size
1025` / `failed to find free space in the KV cache`: with `-c 12288
--kv-unified -np 6`, six concurrent prompts share one 12,288-token pool, and
the releases around each failure show `n_tokens = 3939` and `3986` - two large
images alone are two thirds of it. Re-running the same rows at
`PAD_LLM_PARALLEL=1` produced facets for all of them first try. So `-np 6` is a
ceiling on *concurrent prompt size* as well as on the vision path, and a 500
here means "retry narrower", not "bad row". At 2,145 of 2,163 first-pass it is
cheap to leave as a retry rather than lower the parallelism for everyone.

Rate for the pass: 2,163 rows in ~35 minutes at 93% sm and 196W - about 1
row/s, against the 8.4s/image an older comment still quotes for the pre-§14g
merge endpoint.
