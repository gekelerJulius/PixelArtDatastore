# What the dataset is

One Postgres database (`pad`, PostgreSQL 17 + pgvector; `PAD_PG` overrides the
url) plus the image files under `~/Datasets/PixelArtDatastore` (`PAD_STORE`).
`pad/pg.py` is the schema, with a comment per non-obvious column;
[redesign.md](redesign.md) is why it is shaped this way. What is pending right
now is `./status.py`. Counts below are dated.

Read it through `db.connect()`, which takes `?` placeholders and returns rows
that answer to `r["path"]` and `r[0]`.

## `images` — one row per file, forever

A row is never deleted and its id never changes. `state` is `live`,
`rejected` or `unusable`, with `reason` and `retired_at`; **every query says
which it means** (`pg.LIVE`).

* **Two files** — the original as scraped (`path`) and `clean_path`: a
  lossless WebP at the native grid with JPEG damage undone, or `path` itself
  when `clean` changed nothing. Everything reads `COALESCE(clean_path, path)`.
* **Provenance** — `source`, `license`, `added_at`; `sha256`.
* **Deterministic features** — `width`/`height` (post-`fit`),
  `native_w`/`native_h`, `pixel_scale`, `n_colors`/`true_colors`, `has_alpha`,
  `alpha_ratio`, `format`, `bytes`, `n_frames`, `phash`/`dhash`, and the two
  exact signatures `pix_sha` (the pixels) and `shape_sha` (the pixels with the
  palette replaced by rank, so a recolour hashes the same).
* **Structure** — `sheet`: NULL unexamined, 0 not a sheet, −1 a grid found and
  not trusted, n the cells of the grid, whose geometry is
  `image_side.meta.grid = {rows, cols, cw, ch}`. Sheets are never cut.
* **The gate's scalars** — `human_medium` (what a person said it is; outranks
  every model), `pix_conf` (medium's P(pixel art)), `reject_p` (the reject gate),
  `has_meta`. `tier` is not one: it is the retired suspects stage's last
  round, unwritten since 2026-10-09 and NULL on everything newer.
* **One stamp per stage** — `measured_at`, `embedded_at`, `arrival_at`,
  `medium_at`, `reject_at`, `scene_p`, `nountag_at`, `cap_qwen_at`,
  `aligned_at`, `focus_at`. NULL is pending (`pg.PENDING`). `cap_florence2_at`,
  `cap_wd_at`, `text_at`, `neigh_at` and `attrs_at` belong to retired stages
  and are written only by an on-demand sample.

## Side tables

All keyed by `image_id`.

| Table | One row per | What it is |
|---|---|---|
| `image_side` | image | `palette`, `true_palette`, `meta` (JSONB: title / description / tags / page url as the source gave it, `grid`, `gt_class`), `artist_text` (`artist-focus`'s distillation; `""` is an answer) |
| `image_stats` | image | float axes: the outlier measurements, `noise`, `dither`, `aa`, `snow`, `notpix`, `emb_iso`, `cap_iso` — rankings, each shipped as precision at a coverage (§ 14af) |
| `image_facts` | (image, attr, source) | every categorical claim: `source = 'human'` is the `/label` answer key, `probe:<model>` an instrument's claim with its `conf`, `attrs` the facets it wrote before it was paused and then retired (2026-10-16). Written through `pg.FACT`. A superseded question is renamed (`edges@v1`), never deleted |
| `image_tags` | (image, tag, source) | tags as rows, by `source`: `nouns:v1` is the `noun-tags` stage's (the noun head off the stored vector, § 14jd, from 2026-10-17); `wd-tagger` is the retired tagger's 75.5M over 3.93M images, copied from its comma list in `captions` by `ingest.sync_tags` (`pad sync-tags` rebuilds that half, § 14ih) |
| `captions` | (image, model) | every model's raw text, `merged` (the retired `attrs`' reconciliation), `dataset`, and the hand-typed `gt-opus` / `gt-human` subjects. `captions_retired` holds those written from pixels that are gone |
| `align` | (image, source) | a source's subject phrase scored against the image (SigLIP2 cosine) |
| `verdicts` | (image, model) | a person's yes/no on a proposal: a caption, a tag (`tag:<name>`), `is_pixel_art`, `reject_like` |
| `answers` | answer | the log: every human answer in the order given, with its deck and whether it was a re-ask (`pad/answers.py`). The tables above hold the current state; this holds the history and the undo |
| `groups` + `membership` | family; (image, group) | `kind` in `copy` / `variant` (recolour) / `sheet` / `animation`, and the `rep` expensive stages run on |
| `dupe_edges` | (a, b, origin) | a suspected duplicate or a proposing hash pair, with `relation`, `score`, `cos`; worked last by every stage, never retired on |
| `pair_verdicts` | (a, b) | what a person says two images are: copy, recolour, frame, different |
| `emb_image`, `emb_text` | image | SigLIP2 `halfvec(1152)` with an HNSW index, and Qwen3-Embedding over the description, `halfvec(1024)`. Rejected rows keep theirs (17.5M image vectors, 2026-10-02) |
| `seen` | url | every url a scraper fetched, with the error and retry count of a failed one |

Views: `image_facets` (the ten facets pivoted out of `image_facts`, with a
family member inheriting its `rep`'s colour-independent ones — read facets
here, never off the table), `content_tags` (below), and the `dash_*`
materialized views behind `/`, refreshed hourly by `pad dashviews`.

## Querying by content

`meta` is provenance, not content: a `LIKE '%robot%'` over it matches the
artist called `pixelrobot` and every url with "robot" in the slug. The
`content_tags` view makes the right query the short one:

```sql
SELECT DISTINCT image_id FROM content_tags WHERE tag = 'robot';               -- any content axis
SELECT image_id FROM content_tags WHERE kind = 'object' AND tag = 'robot';    -- what attrs named before it was retired
```

`kind` is `tag` (every `image_tags` source: the noun head, and the retired wd-tagger), `source` (the uploader's tags), a scalar facet
(`style`, `medium`, `perspective`, `setting`, `time_of_day`) or a list facet
(`object`, `character`, ...). Author, title and url are deliberately not in it
- `image_author` has one resolved key per image (`pixilart/x`, `reddit/x`,
`game/<platform>/<game>`), with `kind` telling a person from a spriters game;
`image_side.meta->>'author'` is the uploader's string it was resolved from,
and a proved repost has the second without the first. Free text over captions is a third query, and
`pad search "a robot"` a fourth: it finds robots nobody labelled. That
search is `embed.search`, live images only, and it is also the default of the
`/images` box (its "caption & title text" switch is the substring query).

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
89,400 rows. The inverted rows are rejected under that reason, and the byte
copies of the re-export were retired again as proved copies (§ 14ci).

What the slices buy: a cutoff for `align` (own caption against a stolen one,
AUC 0.978 on pixelgpt, 0.925 on knownworld); a floor under any `notpix` rule
(certainly-pixel-art tops out at +0.049); captioner comparisons from stored
captions, `merged` included; and embedder selection on more than one set. Not
yet used: knownworld's `_b` / `_03` suffixes as labelled variant pairs.

## Scale, 2026-10-02

**7,924,033 live, 10,774,630 rejected, 2,119 unusable**, in a 185 GB database.
Live by source: `pixilart` 5,779,453, `spriters` 1,549,083, `reddit:PixelArt`
248,738, `pixeljoint` 145,717, `reddit-authors` 51,018, then a tail under
32,000 each. The rejected majority is the point of `state`: nothing was
deleted to get here, and `reason` says which rule took each one (`/rejects`,
or `SELECT * FROM dash_states`).

Licences are per source and several are unknown — [sources.md](sources.md)
before redistributing anything.
