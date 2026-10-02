# Data selection


Generation is far less forgiving of corpus junk than retrieval is. Four training
sets are needed. All of them share these rules:

* **Dedupe hard, and know what a duplicate is.** Near-duplicates are
  memorisation fuel: take one image per `copy` family (`variants`), and drop
  or down-weight suspected duplicates (`dupe_edges`, the predicate
  `dupes.last()` builds). A recolour is not one - it is a second answer to the
  colour half of the condition, and the best positive pair the embedder had.
* **Rebalance by source and author.** 53% OGA means the model learns OGA's house
  style as "pixel art". Cap per-source and per-author contribution — a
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
| `sprite-pretrain` | everything cleaned and not rejected, no `notpix` cutoff, all styles, style tag present |
| `sprite-anneal` | `notpix` below threshold, single-subject, `sheet = 0`, alpha preserved, and a `pref_pred` quantile cut — the head that writes it put 423 of its top 432 at a true 4-or-5 against a 12.9% base (docs/measured/bookkeeping.md § 14em). Size is the knob, not the threshold, and TODO entry 86 carries the diversity yardstick |
| `scene` | pixel art only, larger `native_w`, quality-ramped |
| `refpairs` | (reference, target) tuples from groups, author-matched pairs, crops, and pack pairs — each row tagged with its provenance so the mix can be reweighted |

Sketch of the shape these queries take (adjust to the real schema):

```sql
-- sprite-anneal: single subjects, clean, deduped, group-aware
SELECT i.id, COALESCE(i.clean_path, i.path) AS file, i.caption, i.style,
       i.perspective, i.native_w, i.native_h, i.pixel_scale, i.n_colors,
       i.group_id
FROM images i
JOIN stats s ON s.image_id = i.id
WHERE i.clean_path IS NOT NULL
  AND i.sheet = 0
  AND s.notpix < :cutoff
  AND i.native_w <= 128 AND i.native_h <= 128
  -- a rejected image is not in `images` at all; a suspected duplicate is
  AND NOT EXISTS (SELECT 1 FROM dupe_edges e WHERE e.path = i.path);
```

Materialise each set as a table (`gen_set_<name>`) rather than re-running the
query, so a training run is reproducible and a set can be diffed between runs.
Same principle as the rest of the pipeline: the query defines the state, the
table records which state a given run saw.
