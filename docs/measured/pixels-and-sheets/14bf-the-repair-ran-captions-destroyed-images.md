# § 14bf. The repair ran, and the captions of the destroyed images were retired with it (2026-09-08)


The pass § 14bd prescribed, run on the E-cores with the pipeline stopped for a
`finetune --image` run holding the card. `pad clean --redo` over
`was_lossy=0 AND width/native_w > pixel_scale`: **204,322 rows, all rewritten,
0 failed, ~50 minutes** (8 workers, `taskset -c 8-19`). The lossy half
(`was_lossy=1 AND native_w < width`): **41,323 rows, 0 failed, ~1h50m** - those
are 2000-6000px JPEGs, ~6 rows/s against the lossless half's ~68.

**The two yardsticks the entry named, both met.** Lossless rows whose stored
grid is coarser than the exact detector: **206,508 -> 0**. Images that are a
single colour after cleaning: **10,177 -> 8**.

**What actually changed, exactly.** The 04:38 nightly backup is a pre-repair
copy of the same corpus, so the changed set is a join and not an estimate:
`i.native_w <> o.native_w OR i.native_h <> o.native_h` names **222,804
images**: the 204,322 lossless, the 2,186-row timing sample, and **14,590 of
the 41,323 lossy rows** - the other 26,733 lossy rows came back with the grid
they already had. That set - not "every row the pass touched" - is what the
rest of the repair is keyed on, and on the lossy half it is a third of it.

**518,374 captions were written from pixels that no longer exist, and they are
now out of the table** (`pad retire-captions --ids <file> --apply`, run twice -
once after each half): wd-tagger 222,804, florence2 222,804, merged 36,229,
qwen3-vl 36,299, neighbours 194, joycaption 44. They are moved, not deleted -
`<store>/retired-captions-20260908-1356.db`, a plain sqlite file that
`ATTACH ... ; INSERT OR IGNORE INTO captions SELECT * FROM bak.captions;` puts
back. Two models are exempt and stayed: **`gt-%`** (43 rows), hand-typed in
/label - the same exemption `ingest.retire` makes and for the same reason - and
**`dataset`** (1 row), the text the source shipped with the image, which
describes the artwork rather than our derived PNG and which no stage will ever
write again. Their pending sets are queries over `captions`, so the captioners
simply see 222,804 images with work to do.

**What is still stale on those rows, in numbers** (measured on the 208,214
known after the first half). `attrs` had reached only **48** of them, so the facet columns are almost untouched.
**167,888** are in a
variant family and their `pix_sha`/`shape_sha` are now NULL (clean.run drops
them), so `pad variants` + `pad variants --group` re-signs and re-groups.
**All 208,214** carry a `sheet` score computed from the damaged pixels, of
which 1,670 say "sheet" - that one is deliberately *not* reset here, because
`groups.run` cuts cells into new rows and re-running it on an already-cut sheet
is not idempotent. It is a separate question with a real risk attached.
