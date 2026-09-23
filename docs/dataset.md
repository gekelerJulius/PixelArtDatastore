# What the dataset is

One SQLite file (`~/Datasets/PixelArtDatastore/library.db`) plus the image files
beside it. This is the shape of a row and of every side table; what is pending
right now is `./status.py`, and how far along each part is lives in
[TODO.md](../TODO.md). Counts below are dated.

## Per image (`images`)

* **Two files** — the original as scraped (`path`) and a lossless PNG at the
  native grid with JPEG damage undone (`clean_path`). Everything reads
  `COALESCE(clean_path, path)`.
* **Provenance** — `source`, `license`, and `meta` (title / description / tags
  / page url as the source gave it). The artist's words outrank every model in
  `attrs`, distilled first into `artist_text` by `artist-focus`.
* **Deterministic features** — `width`/`height`, `native_w`/`native_h`,
  `pixel_scale`, `n_colors`/`true_colors`, `palette`/`true_palette`, alpha,
  format, bytes, `phash`/`dhash`, and the two exact signatures `pix_sha` (the
  pixels) and `shape_sha` (the pixels with the palette replaced by rank, so a
  recolour hashes the same).
* **The description** — the `merged` caption, `attrs`' reconciliation of every
  source (634,830 rows on 2026-09-11). The ten facet columns (`style`,
  `medium`, `perspective`, `time_of_day`, `setting`, `mood`, `objects`,
  `characters`, `items`, `scenery`) are paused and read through the
  `image_facets` view, never off `images`: `attrs` runs once per recolour
  family and members inherit the colour-independent ones (`variants.SHARED`).
  `human_medium` is what a person said the image is, and outranks the model.
* **Structure** — `sheet`: NULL unexamined, 0 not a sheet (or a cell of one),
  −1 a grid was found and not trusted, n the cells of the grid, whose geometry
  is `meta.grid = {rows, cols, cw, ch}`. Sheets are never cut (entry 74); the
  retired cells of the era that did carry `meta.sheet_of`. `variant_id` →
  `groups` of kind `copy` / `variant`, `group_id` → `animation`.

## Side tables

| Table | One row per | What it is |
|---|---|---|
| `captions` | (image, model) | every model's raw opinion, `merged`, and the hand-typed `gt-opus` / `gt-human` subjects |
| `align` | (image, source) | a source's subject phrase scored against the image (SigLIP2 cosine) |
| `stats` | image | colour and structure axes, `noise`, `notpix`, `dither`, `aa`, the outlier scores — rankings, each shipped as precision at a coverage (§ 14af) |
| `attributes` | (image, question) | the SEEN answer key a **person** wrote in `/label` (2,621 answers); a superseded question is renamed (`edges@v1`), never deleted |
| `image_probes` | (image, attr) | what an instrument claims, with the confidence that lets it abstain: `outline` on 622,421 images, `reject_like` on 5,000 |
| `verdicts` | (image, model) | a person's yes/no on a proposal: a caption, a tag (`tag:<name>`), `is_pixel_art`, `reject_like` |
| `pair_verdicts` | (path, path) | what a person says two images are: copy, recolour, frame, different — by path, so it survives retirement |
| `dupe_edges` | (path, keeper) | a suspected duplicate, by path: every 2026-08-31 retirement plus the live pairs at the veto; worked last by every stage, never retired on |
| `dupes` | hash pair | phash/dhash/sha256 pairs with their embedding cosine; now only the source of proposals |
| `groups` | family, sheet, animation | `kind`, `size`, and the `rep` expensive stages run on |
| `emb_image`, `emb_text` | image | SigLIP2 (1152-d) and Qwen3-Embedding over the description (1024-d); `emb_naflex` is frozen, kept, and read by nothing |
| `rejects` | path | everything filtered or retired, with `reason` and, for a duplicate, the `relation` it was proved to be; `pad restore` reverses any of it |

## Querying by content

`meta` is provenance, not content: `meta LIKE '%robot%'` matches the artist
called `pixelrobot` and every url with "robot" in the slug. The `image_tags`
view makes the right query the short one:

```sql
SELECT DISTINCT image_id FROM image_tags WHERE tag = 'robot';               -- any content axis
SELECT image_id FROM image_tags WHERE kind = 'object' AND tag = 'robot';    -- what a model named
```

`kind` is `object`, `source` (the uploader's tags), `style` or `perspective`.
Author, title and url are deliberately not in it (`json_extract(meta,
'$.author')`). Free text over captions is a third query, and `pad search "a
robot"` a fourth: it finds robots nobody labelled.

## The ground-truth slices

An image that arrived with a label a human wrote is marked one way: a
`captions` row with `model = 'dataset'`, which `bench`, `align` and blind-mode
`attrs` all know. On 2026-09-11: `hf:lpc-4view` 56,581 (the dataset's own
captions), `pixelgpt` 19,964, `sprites-5class` 1,717, `knownworld` 143. Only
knownworld is a per-image subject: pixelgpt's caption is the prompt its sprite
was *generated from*, and sprites-5class has five labels for all of it, so R@1
over it is class accuracy. The hand-written ruler every captioner is scored on
is different again: 866 `gt-opus` subjects (`--set opus`).

A folder tree whose directories are the label joins with one command; an image
already in the corpus gains the label rather than a second row, and the class
goes to `meta.gt_class`, not `meta.tags`, so it cannot leak into the merge:

```bash
python -m pad ingest ~/Projects/TheKnownWorld/assets --source knownworld --gt
python -m pad bench caption florence2 --set gt:knownworld   # stored captions, no GPU
```

**sprites-5class is re-exported, not as shipped.** The shipped `*.JPEG`s are
colour-inverted exports of `sprites.npy` with JPEG damage on 16x16 art (siglip2
class@1 0.892 against 0.954 re-exported, mean `n_colors` 222 against 61);
`export_png.py`, kept beside the data, writes the 1,722 distinct sprites of its
89,400 rows. The inverted rows are in `rejects` under that reason, and the byte
copies of the re-export were retired again as proved copies (§ 14ci).

What the slices buy: a cutoff for `align` (own caption against a stolen one,
AUC 0.978 on pixelgpt, 0.925 on knownworld); a floor under any `notpix` rule
(certainly-pixel-art tops out at +0.049); captioner comparisons from stored
captions, `merged` included; and embedder selection on more than one set. Not
yet used: knownworld's `_b` / `_03` suffixes as labelled variant pairs.

## Scale, 2026-09-14

**689,529 live images**: `reddit:PixelArt` 251,248, `hf:lpc-4view` 250,811
(56,590 until `groups.SOURCE_GRIDS` cut 48,032 packed turnarounds into cells,
§ 14ag), `hf:opengameart` 71,969, `reddit:IndieDev` 42,172,
`reddit:gamedevscreens` 22,366, `freepixel` 15,076, `pixelgpt` 12,892, then a
tail of eleven under 7,000.

**1,363,600 in `rejects`**, which is now the larger half and is the point of
the table: nothing was deleted to get here. 652,403 recolours and 384,008
proved copies (§ 14cj) - retired as members of a family, never on a cosine
(§ 14by) - 527,102 by a certified suspects rule (516,294 of them v31's reject
tier, § 14dc; the recolour rows overlap this count, since a reject takes its
family with it), 166,361 cells of sheets re-cut or unsplit, 38,343 too small,
25,241 blank, 19,160 by source, 16,884 by hand, 2,034 placeholders, 1,709
inverted exports. `hf:opengameart` shrank from 601,766 that way and is the
slice to read § 14cj and § 14dc against.

`library.db` is 39 GB, dominated by three vec0 tables (`emb_text` and
`emb_image` ~7 GB each, `emb_retired` 3.3 GB and growing with every retire by
design, § 14cp) and by `rejects` at 6.8 GB. `emb_naflex` was a fourth at 5.5 GB
and was dropped on 2026-09-14, its stage having been retired on 2026-09-09 with
no consumer.

Licences are per source and several are unknown — [sources.md](sources.md)
before redistributing anything.
