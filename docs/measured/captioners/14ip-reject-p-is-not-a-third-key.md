# § 14ip. `reject_p` behind `-scene_p` orders nothing, and scene rows by `reject_p` is not worth its index yet (2026-10-13)

Entry 132's last step was `reject_p` ascending as the key after the scene
score, so the LLM stages reach what a training set would take first.
`probes/attrs_order.py`, counts over the gated pending sets, no card, 17 s.

* **As written it is a no-op.** `pipeline.BY_SCENE` is `-scene_p, id` and
  `scene_p` is a float: `attrs`' 1,939,533 gated pending rows carry
  **1,695,727 distinct values, 1.14 rows a value** (`caption-qwen3-vl`:
  632,705 rows, 587,226 values). A key behind it only orders rows that tie.
* **The form that would mean something** is scene rows (>= 0.5) as a bucket,
  then `reject_p`. Rows needed to reach 90% of the pending train-tier rows
  (`reject_p` <= 0.05, entry 50's uncertified candidate):

  | stage | pending scene rows | of them train tier | today's order | by `reject_p` | at the stage's rate |
  |---|---|---|---|---|---|
  | `attrs` | 587,602 | 93,920 | 472,292 | 84,528 | 5.2 days -> 0.9 (0.96 s a call) |
  | `caption-qwen3-vl` | 632,705 | 56,005 | 552,925 | 50,405 | 41.5 h -> 3.8 h (222 img/min) |

  Today's order is blind to the tier: 90% coverage arrives at 80-87% of the
  backlog, and `scene_p` against `reject_p` is r = -0.18 and -0.08.
* **Not adopted.** For `caption-qwen3-vl` the whole backlog is 48 h, so the
  key buys at most 38 h on 56,005 rows that no build is waiting for, against
  a `CREATE INDEX CONCURRENTLY` on `images` with the pipeline down. For
  `attrs` it is 4.3 days sooner, but only if `attrs` still runs on a scene
  row after qwen3-vl has, which is the owner's caption deck (entry 139,
  open question 1). If the deck keeps it, the bucketed key goes in with that
  change, and this table is its worth.
* **The entry's premise has moved.** It was written at `merged` on ~6% of the
  train tier. Of 570,189 gated live rows at `reject_p` <= 0.05 today,
  **165,619 carry `merged` (29.0%) and 247,090 a qwen3-vl caption (43.3%)**;
  228,611 are scene rows, and **172,606 of those (75.5%) already have
  qwen3-vl**, the text that names the subject more often than the merge
  (§ 14hu), with the rest inside the stage's 48 h in any order. The 341,578
  that are not scenes feed the sprite model, which reads no paragraph.

No bound is quoted because nothing here is a sample: every figure is a count
over the whole pending set.
