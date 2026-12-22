# § 14dt. 71% of `derived/` was a re-encode of a file we already had (2026-09-17)


The store is 1.34 TB and the database is 3% of it: `data/` 880 GB (3.45M
originals), `derived/` 460 GB (3.57M cleaned files), `library.db` 42 GB. So the
question "what does an image cost" is a question about the two file trees, and
§ 14ds had already swept the rejections out of them. What was left was the
*live* corpus, and most of it was spent twice.

**The re-encodes.** `clean` writes `restore()`'s output for every row, and for
most rows `restore()` has nothing to do: the file is lossless, `pixel_scale` is
1, and it is under `features.MAX_PIXELS`, so what comes back out is what went
in. Measured on 400 random rows of that class, the derived PNG was **1.01x the
original it was copied from** - 52.8 MB against 52.4. Exactly, over the whole
store: **2,661,329 files, 326.5 GB**, 71% of `derived/` and 24% of everything.

`clean_path = path` is the fix and it is not a new state - `clean.run`'s error
path has always landed there, and `browse_dash` counts `clean_path <> path` as
"repaired" rather than counting cleaned rows. Checked before applying it: on 60
random already-cleaned rows, `Image.open(original).convert("RGBA")` was
pixel-identical to the stored derived PNG for every row the test called a
no-op, and `restore()` still reproduced all 60 exactly.

**One thing the row cannot answer.** `images.width` is already post-`fit`, so a
row whose original was *capped* looks equal to its own derived file - and
`variants.signature` and `groups.cells` open `clean_path` **without** going
through `fit`, so pointing those at a 40 Mpx original is the memory failure
`caption.py` documents. `Image.open(path).size` settles it in a header read, no
decode, and it is in `purge.copies` for that reason and no other.

**The other half: PNG was the wrong container.** The 907,452 derived files that
*are* a real repair keep their pixels somewhere, so they were re-encoded rather
than dropped. Lossless WebP against the PNG it replaces, 300 random derived
files:

| | bytes | decode | encode |
|---|---|---|---|
| PNG (Pillow default) | 40.1 MB | 4.3 ms | 28 ms |
| WebP lossless `method=2` | **13.7 MB** (0.34x) | **3.8 ms** | 63 ms |
| WebP lossless `method=6` | 12.6 MB | — | 1377 ms |

It is smaller *and* faster to read, because every stage below decodes a third
of the file; the 35 ms of extra encode is paid only by the 25% of images
`clean` rewrites, against `restore()`'s own 72.9 ms (§ 14dr). This retires
entry 64, which was asking whether to trade 29% of the derived tree for 5.5 ms
of `compress_level`: the container was worth more than the level.

**`exact=True` is not optional, and nothing would have failed without it.**
libwebp's lossless mode zeroes the RGB under fully transparent pixels - the
image looks identical and every alpha is preserved, but the RGBA array is not
the one that went in. **8 of 200** sampled derived files changed that way, and
each of those is a `variants.signature` hash (`pix_sha`, `shape_sha`) that
would have silently moved, i.e. a copy family that quietly stops being one.
With `exact=True` it is 0 of 200, at **no cost in bytes or time** (13.7 MB
either way, 68.1 ms against 68.3). libwebp's own ceiling is 16383 px a side;
639 derived images are over it and stay PNG.

**And 105,495 originals were the same bytes twice.** 143,871 `sha256` groups
have more than one live row, and every group was on its own inode (200/200
sampled). That is not `pad dupes --apply`'s question: no row moves and no
judgement is made, the paths simply share an inode, which is what they already
were. **107.9 GB.** The row count is a third of the 301,755 surplus rows the
query predicted and the byte total is within 5% of it, which is the same fact
twice: two thirds of the duplicated *rows* live inside a zip
(`...zip!member.png`), where there is no file to link and the members are small
- the bytes were always in the 105k standalone files. It is safe because nothing here writes an original in place, and
  it makes
`purge.files` more correct rather than less - a rejected path's bytes go when
the last live row lets go of them. `purge.links` compares the **files**, not
the stored `sha256`: a wrong hash would overwrite one image with another, and
that is the one operation in this store with no way back. Backups need
`rsync -H`.

**Result: `derived/` 460 GB -> 52 GB, `data/` 880 GB -> 780 GB, the disk
2.3 TB used -> 1.8 TB.** 518 GB, and not one of them was a judgement about an
image: 326.5 GB of files that were copies of files we had, 83.7 GB of the wrong
container, 107.9 GB of the same inode written twice. The per-image cost of the
corpus fell from ~370 KB to ~225 KB, which is what decides how many more of
them fit.

| pass | files | freed |
|---|---|---|
| `--copies` | 2,661,329 | **326.5 GB** |
| `--recompress` | 881,452 | **83.7 GB** |
| `--link` | 105,495 | **107.9 GB** |

Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad purge --copies --recompress --link --apply
```
