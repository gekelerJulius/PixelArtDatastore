# Data selection


Generation is far less forgiving of corpus junk than retrieval is. Four training
sets are needed. All of them share these rules:

* **Dedupe hard, and know what a duplicate is.** Near-duplicates are
  memorisation fuel: take one image per `copy` family (`variants`), and drop
  or down-weight suspected duplicates (`dupe_edges`, the predicate
  `dupes.last()` builds). A recolour is not one - it is a second answer to the
  colour half of the condition, and the best positive pair the embedder had.
* **Rebalance by source and author.** Pixilart is 70% of live rows
  (4.11M of 5.88M, 2026-10-19), so the model learns its house style as
  "pixel art". Cap per-source and per-author contribution — a
  per-`image_author.author` sampling weight of `1/sqrt(n)` or a hard cap. A
  spriters row's key is its game (`kind = 'game'`): a weight and a split key,
  never an author-style label, because a game has several artists.
* **`sheet > 0` rows are excluded from the single-subject sets.** Train on
  sheets and the model returns a grid of sprites when asked for one sprite. Keep
  them as their own conditioned class.
* **Split by connected component, never by image or by one group.** The key is
  the component over `membership` (sheet, variant and copy families) and the
  suspected `dupe_edges`, as `probes/split_leak.py` builds it. A split keyed
  on the sheet group alone put a relative of **10.09% [9.99%, 10.20%]** of
  eval rows in train, and 1.28% even after the dedupe rule above, because a
  recolour is kept (docs/measured/duplicates.md § 14fy). The largest
  component is 0.30% of the set, so a 5% eval stays balanced.
* **Hold out authors as well.** A few hundred `image_author` keys of
  `kind = 'person'`, all their rows, form a second eval beside the in-distribution one. It is the
  only test of a style the model has not seen.
* **Licence filter, if weights will ever be distributed.** CC0 / CC-BY / OGA-BY
  only. `searx`, `searx-things`, `pixilart` and `reddit` are unknown-licence and
  cannot go into a released model. Keep this as a flag on the set, not a
  hardcoded assumption — a personal-use model has no such constraint.

The four sets:

| Set | Contents |
|---|---|
| `sprite-pretrain` | every live row past the gate (`state = 'live' AND pg.gate_sql()`), no tighter medium cut, plus grid-aligned native crops of scenes. The sprite model's first phase; it has no non-pixel phase before it (done/154) |
| `sprite-anneal` | `pix_conf` above a cut tighter than the gate's (the `notpix` stage this row used to name is retired, docs/measured/bookkeeping.md § 14de), `reject_p` under a certified cut (TODO entry 50), single-subject, `sheet = 0`, alpha preserved, and a `pref_pred` quantile cut — the head that writes it put 423 of its top 432 at a true 4-or-5 against a 12.9% base (docs/measured/bookkeeping.md § 14em). Size is the knob, not the threshold, and TODO entry 86 carries the diversity yardstick |
| `scene` | pixel art only, larger `native_w`, quality-ramped |
| `refpairs` | (reference, target) tuples from groups, author-matched pairs, crops, and pack pairs — each row tagged with its provenance so the mix can be reweighted |

The shape these queries take. `probes/anneal_sketch.py` is this, run as
written on 2026-10-13: 158,627 rows at `reject_p <= 0.05` in 21.0s over 104
windows (worst 0.32s), every plan a range walk of `images_pkey`.

```python
from pad import db, dupes, pg

# sprite-anneal candidates: single subjects, clean, gated, group-aware
ROWS = f"""
SELECT i.id, i.clean_path AS file, c.text AS caption,
       i.native_w, i.native_h, i.pixel_scale, i.n_colors,
       a.author, a.kind AS author_kind,
       ARRAY(SELECT m.group_id FROM membership m WHERE m.image_id = i.id) AS groups
FROM images i
LEFT JOIN captions c ON c.image_id = i.id AND c.model = 'merged'  -- the sketch as timed; the set reads its text from nouns.captions
LEFT JOIN image_author a ON a.image_id = i.id
WHERE i.id > ? AND i.id <= ? AND {pg.LIVE} AND {pg.gate_sql()}
  AND i.clean_path IS NOT NULL AND i.sheet = 0
  AND i.native_w <= 128 AND i.native_h <= 128
  AND i.reject_p <= ?
  AND NOT {dupes.last()}
ORDER BY i.id"""

FACETS = ("SELECT image_id, family, family_kind, style, perspective"
          " FROM image_facets WHERE image_id = ANY(?)")
```

Four things in it are easy to get wrong:

* **A rejected image is still a row**, so the query says `state = 'live'`, and
  the medium half of the gate is `pg.gate_sql()`, never a literal copied from
  it.
* **Read it in id windows, not with `LIMIT`.** The planner estimates 5
  matching rows, so `ORDER BY i.id LIMIT 2048` is a parallel sequential scan
  of `images` and a top-N sort: 5.4s and 3.6M buffers for the first page.
* **Facets come from `image_facets`, once per set.** The view pivots every
  `attrs` fact whatever the id list is, ~2.7s a call; asked per window it was
  193s of a 220s read. `family` is the variant or copy family the dedupe rule
  takes one image from, and `groups` is every `membership` group, the edges
  the split's components are built on.
* **The columns are mostly empty today.** Of the 158,627 rows, 29.4% have a
  `merged` caption (nothing writes more since `attrs` was retired, 2026-10-16), 79.9% a resolved author and 0.7% a
  `style` or
  `perspective` (TODO entry 134 is that gap; the caption one is closed for
  the subject by `nouns.captions`, which has a text for every embedded row,
  `docs/measured/captioners.md § 14iu`).

Materialise each set as a table (`gen_set_<name>`) rather than re-running the
query, so a training run is reproducible and a set can be diffed between runs.
Same principle as the rest of the pipeline: the query defines the state, the
table records which state a given run saw.
