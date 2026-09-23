# 4. Relations: two shapes, not six


Today "these two are related" is said six ways: `pix_sha`/`shape_sha`,
`variant_id`, `group_id`, `images.sheet`, `meta.$.sheet_of`, and `dupe_edges`.

* `membership (image_id, group_id)` with `groups(id, kind, rep)` — takes
  `group_id`, `variant_id`, sheet parentage and animation sequences. An image
  can be in several groups of different kinds, which is the thing two columns
  could not express and which forced `variant_id` to exist beside `group_id`.
  `meta.$.sheet_of` and its index are deleted.
* `dupe_edges (a_id, b_id, relation, cos, origin, at)` — **keyed by id now**,
  because ids survive retirement. A suspicion is a pair, not a membership;
  CLAUDE.md is right that these are different and they stay different.
* `pair_verdicts` — same, re-keyed to ids.

`pix_sha`/`shape_sha` stay columns on the core: they are *facts about the
pixels*, and the families come out of a `GROUP BY` on them, which is the
cheapest correct thing and should not be touched.

`dupes` (42M rows, the hash/cosine candidate pairs) merges into `dupe_edges`
with `origin` naming the method. Two tables saying "these two might be the
same" is one table.
