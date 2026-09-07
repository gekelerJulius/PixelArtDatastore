# What the finished dataset is

One SQLite file (`~/Datasets/PixelArtDatastore/library.db`) plus the image files
beside it. **This describes the finished thing** - every stage in
[pipeline.md](pipeline.md) run to completion - which is not today: `attrs` has
answered 2,163 rows and `caption-joycaption` is never meant to finish. The
"Scale and caveats" section below is the live count; everything above it is the
shape, and [TODO.md](../TODO.md) is how far along it is.

## Per image (`images`)

* **Two files** — the original as scraped (`path`) and a lossless PNG at the
  native pixel grid with JPEG damage undone (`clean_path`). Everything reads
  `COALESCE(clean_path, path)`.
* **Provenance** — `source`, `license`, and `meta` (title / description / tags /
  page url as the source gave it). Titles matter: the artist's title outranks
  every model in `attrs`.
* **Deterministic features** — `width`/`height`, `native_w`/`native_h`,
  `pixel_scale`, `n_colors`/`true_colors`, `palette`/`true_palette`, alpha,
  format, bytes, `phash`/`dhash`.
* **Facets** — `caption`, `style`, `medium`, `perspective`, `objects`,
  `characters`, `setting`, `scenery`, `time_of_day`, reconciled by `attrs` from
  every captioner plus the features as ground truth. Read them through the
  `image_facets` view, never off `images`: `attrs` runs once per recolour
  family and the colour-independent ones (`variants.SHARED`) are inherited.
  `human_medium` is the one a person wrote, and it outranks the model's.
* **Structure** — `sheet` (0 not a sheet, n cells cut) and `group_id` into
  `groups` (`animation` | `sheet` | `variant`). Sheets stay in the corpus
  alongside the cells cut from them; cells carry `meta.sheet_of`.

## Side tables

* `captions` — every model's raw opinion kept, one row per (image, model).
* `stats` — colour/structure measurements, `emb_iso`/`cap_iso` outlier scores,
  `notpix` (a ranking of how unlike pixel art an image looks, not a verdict),
  and the two attribute detectors `dither` and `aa`, which are rankings too:
  each ships as precision at a coverage, never as a verdict on every row
  (docs/measured.md § 14at, § 14al).
* `attributes` — one row per (image, question) that a **person** answered in
  `/label`: `facets.ASKED` is `viewpoint`, `outline`, `dither`, `edges`. This is
  the answer key every instrument above is scored against, and a superseded
  version of a question is renamed (`edges@v1`), never deleted.
* `image_probes` — a learned column over stored vectors, per (image, attr), with
  the confidence that lets it abstain. `outline` is written for 622,421 images.
* `dupes` — exact / phash / embedding / text duplicate pairs, scored, not merged.
* `emb_image` (SigLIP2), `emb_naflex` (search), `emb_text` (Qwen3 over captions).
* `rejects` — everything filtered out, reversible with `pad restore`. Nothing is
  ever deleted; the files stay on disk.

## Querying it by content

`meta` is provenance, not content. `... WHERE meta LIKE '%robot%'` is the
obvious query and the wrong one: it matches the artist called `pixelrobot`, the
OpenGameArt url with "robot" in the slug, and the collection a submission sits
in. The `image_tags` view exists so the right query is shorter than the wrong
one:

```sql
-- everything robotic, by any content axis
SELECT DISTINCT image_id FROM image_tags WHERE tag = 'robot';
-- only what the models named, not what the uploader tagged
SELECT image_id FROM image_tags WHERE kind = 'object' AND tag = 'robot';
```

`kind` is `object` (from `attrs`), `source` (the uploader's own tags), `style`
or `perspective`. Author, title and url are deliberately not in the view — ask
for `json_extract(meta,'$.author')` when you want the artist. Free text over
titles and captions is a third thing again, and semantic search
(`pad search "a robot"`) a fourth: it finds robots nobody labelled.

## The ground-truth slice

Some images arrive with a label a human wrote, and those are the only ones any
model can be scored against without a judge. They are marked in one place: a
row in `captions` with `model = 'dataset'`.

```sql
-- the ground-truth set, whatever supplied it
SELECT image_id FROM captions WHERE model = 'dataset';
```

There is no column and no tag table for this, because `dataset` already meant
exactly that for the 20k pixelgpt sprites, and `bench`, `align` and `attrs`
(blind mode, which hides it so the ensemble is not scored on copying the
answer) all already knew the name.

A directory tree whose folders are the label joins it with one command:

```bash
python -m pad ingest ~/Projects/TheKnownWorld/assets --source knownworld --gt
python -m pad bench caption florence2 --set gt:knownworld   # no GPU: stored
```

`--gt` reads `unit/goblin_archer.png` as class `unit`, subject `goblin archer`
(the trailing `_b` / `_03` is a variant of one subject), writes the subject as
the `dataset` caption and the class as `meta.gt_class`. An image whose bytes are
already in the corpus keeps its existing row and only gains the label — these
sets overlap the scraped sources, and a second row would be a duplicate with
the better label on the copy. The class goes in `meta.gt_class` rather than
`meta.tags` on purpose: `attrs` feeds `tags` to the merge model as the artist's
own words, and the label must not leak into the captions it exists to score.

Currently 21,835 images: 19,969 pixelgpt + 1,722 sprites-5class + 144
knownworld. The first two are weaker ground truth than they look. pixelgpt's
caption is the prompt its sprite was *generated from*, not a description of the
result; sprites-5class has five labels for 1,722 images (`character`,
`character_side`, `creature`, `food`, `item`), so `bench caption` R@1 over it is
class accuracy wearing a caption's clothes - it matches on the truth *text*, and
680 items are all truthfully "item". knownworld is the only per-image subject.

### sprites-5class: re-exported, not as shipped

`~/Datasets/Pixel Art/images/*.JPEG` are **colour-inverted** exports of the
`sprites.npy` beside them (image_i matches npy[i] at corr -0.93; rendered side
by side they are negatives), with JPEG artifacts on 16x16 art on top. 1,709 of
them were in the corpus until they were retired on 2026-08-31:

```bash
python -m pad reject "source='sprites-5class'" \
    --reason 'colour-inverted JPEG export; re-ingested from sprites.npy' --apply
python "~/Datasets/Pixel Art/export_png.py"     # npy -> png/<class>/<class>_<i>.png
python -m pad ingest "~/Datasets/Pixel Art/png" --source sprites-5class --gt
```

`export_png.py` (kept beside the data) writes only the 1,722 *distinct* sprites
of the 89,400 rows - each appears ~52 times and none ever carries two different
labels. The old rows are in `rejects` under that reason, reversible as always.

What the shipped copy cost, over the same 1,722 sprites: siglip2 class@1 0.892
against 0.954 re-exported (mAP@10 0.862 against 0.961), and a mean `n_colors`
of 222 against 61 - three quarters of the colours in a 16x16 sprite were ringing
artifacts.

## Scale and caveats

**1,037,339 images from ~10 sources on 2026-09-07**, and 663,134 rows in
`rejects` beside them (most of that one pass: `pad dupes --apply` retired
508,922, of which 88,665 recolours have since been restored - TODO entry 16).
The four largest sources are `hf:opengameart` 412,820, `reddit:PixelArt`
253,234, `hf:lpc-4view` **248,798** and `reddit:IndieDev` 42,099. That third
number is not a scrape: it was 56,590 until `groups.SOURCE_GRIDS` cut 48,032
packed turnarounds into ~192,000 cells the sheet detector had been blind to
(docs/measured.md § 14ag). Licences are per
source and several are unknown (user uploads, image search) — see
[sources.md](sources.md) before redistributing.

`caption-joycaption` will not finish and is not meant to: it is a sampled second
opinion, untitled images first. Florence-2 is the caption most images have.

### What the slice is for

Ranked by what it buys, measured or measurable today:

1. **A cutoff for `align`.** The GT slice supplies both classes at no cost: an
   image's own GT caption is a right caption, another image's is a wrong one.
   Measured that way `align.cos` separates them at AUC 0.978 (pixelgpt) and
   0.925 (knownworld), with an absolute cutoff around 0.07 — so the align score
   can gate, not only rank. Numbers and caveats live in `align.py`.
2. **A floor under the `notpix` cutoff.** 19,969 rows that are certainly pixel
   art score between -0.092 and **+0.049**, against a corpus mean of -0.043.
   Any cutoff at or below 0.049 retires known-good sprites; pick above it.
3. **Free captioner re-scoring.** `pad bench caption <model> --set gt` reads
   stored captions, so comparing captioners costs no GPU — including `merged`,
   which is the only way to ask whether the attrs ensemble beats its best
   member. The GT caption is hidden from the merge model by blind mode, so the
   comparison is honest.
4. **Embedder selection on more than pixelgpt.** `--set gt:knownworld` and
   `gt:sprites-5class` are two more label sets in the same command; a model that
   wins on all three is a model, one that wins on 24x24 generated sprites is a
   pixelgpt overfit.
5. **Labelled pairs for the similarity thresholds.** Same GT caption = same
   subject, and knownworld's `_b` / `_03` suffixes mark variants of one sprite.
   That is the positive class `dupes.semantic(threshold=0.95)` and
   `groups.cluster_variants(lo=0.80, hi=0.97)` were hand-tuned without.
   Not yet measured.

What it cannot do: compare caption *sources* by their align cosine (verbosity
artifact, see `align.py`), or score anything on `sprites-5class` that needs more
than five distinct words.
