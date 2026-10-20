## 153. Build step 1: the four `gen_set_*` tables

* **Status quo** - no training set exists. `gen_set_*` is named in
  [data selection](../docs/generation/data-selection.md) and nowhere in
  `pad/`. The parts are written and timed separately: the loader query
  (`probes/anneal_sketch.py`, 158,627 rows in 21.0s, no seq scan of `images`),
  the component split (`probes/split_leak.py`, 0 eval rows with a relative in
  train by construction, § 14fy), `nouns.captions` for a subject text on every
  embedded row (§ 14iu). The gated pool is 5,856,918 live rows (2026-10-19):
  2,486,865 single-sprite-sized (`sheet = 0`, native <= 128), 3,288,891 larger,
  689,823 at `reject_p` <= 0.05. Pixilart is 4,109,601 of them, 70%, and
  639,482 distinct `image_author` keys sit on live rows.
* **Improvement** - `pad genset <name>` writes `gen_set_sprite_pretrain`,
  `gen_set_sprite_anneal`, `gen_set_scene` and `gen_set_refpairs` (the last is
  entry 155's) as frozen tables of `(image_id, split, weight, text, provenance)`,
  each with the rules data-selection.md lists: one image per `copy` family,
  suspected duplicates out, per-author weight `1/sqrt(n)` (spriters keyed on
  the game), split by connected component plus a held-out author eval.
  Yardsticks: (1) `split_leak`'s count on the written split is 0; (2) the
  weighted pixilart share is printed and under 40%; (3) a rerun on the same
  store writes the same ids (the table is the record of what a run saw);
  (4) the read has no seq scan of `images` (`EXPLAIN`) and prints progress.
  The anneal set's two cuts are entries 50 and 86, and the transform is 93's.
* **Code ready** - partial: the query, the split and the text source exist as
  probes and helpers. The command, the tables (an Alembic revision) and the
  weights are not written.
* **Time** - ~1-1.5 days of work, CPU only. The anneal table waits on 50's and
  86's cards (~500, ~15 min at the owner's pace); the other three do not.
