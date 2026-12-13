# § 14ii. `suspects` was 62% of the vec lane's busy time, and its pending index only grew (2026-10-13)

Entry 136, the removal the owner called on 2026-10-09. § 14hp took the stage
out of `pipeline.STAGES`; this takes the rest and reads what it had cost.

## The lane

`probes/vec_lane_suspects.py` reads `logs/pad-pipeline.log`: a chunk's wall is
the gap to the previous `[vec]` line, counted only when that line was a chunk
too (after `idle` the lane slept an unlogged while) and no lane went quiet for
ten minutes in between. The last rule is not optional: without it one
overnight stop read as a 28,792 s `medium` chunk, 92% of that stage's total,
and the first run of this probe said `suspects` was 40% and `medium` had
grown twelvefold. 20,000 vec lines up to the stage's last chunk, and all
12,188 since. A census of the log, not a sample, so no interval; the control
is that the three stages nothing touched read the same on both sides.

| stage | with `suspects` | s/1k rows | since | s/1k rows |
|---|---|---|---|---|
| `suspects` | **54,953 s, 61.6%** | **22.6** | - | - |
| `arrival` | 24,561 s, 27.5% | 25.6 | 34,415 s, 74.1% | 24.4 |
| `reject` | 6,727 s, 7.5% | 2.3 | 5,416 s, 11.7% | 2.1 |
| `medium` | 2,596 s, 2.9% | 1.2 | 2,527 s, 5.4% | 1.1 |
| `scene` | - | - | 3,805 s, 8.2% | 1.3 |
| back to back | 24.8 h | | 12.9 h | |

**`suspects` held the lane for 61.6% of its busy time at 22.6 s per 1,000
rows, ten times `reject`, the stage that replaced it.** The entry's yardstick
is a 100k-row burst through the gate's stages: `arrival` + `suspects` +
`medium` + `reject` was 51.7 s/1k, **86 minutes**, and without it is 27.6
s/1k, **46 minutes** (48 with `scene`, which arrived since). `arrival`,
`reject` and `medium` are each within 0.2-1.2 s/1k of themselves across the
split, so the difference is the stage and not the week. And that is the mean:
six of its chunks ran 25-29 minutes, the longest `arrival` chunk on that side
was 21, and the lane was stopped 20 minutes into a cold COPY of its 18 GB
matrix on the day it went (§ 14hp).

## The index

`idx_pend_suspects` was `tier_at IS NULL` under the stage's inputs. With
nothing stamping `tier_at`, every arrival entered it and none left: **184 MB
over 860,457 live rows** on 2026-10-13, 870 scans in its life. Revision 0020
drops it (0.4 s, `DROP INDEX CONCURRENTLY`, pipeline stopped).

## What is gone and what is not

* Gone: the `suspects` predicate in `pg.PENDING`; `suspects.tiers`,
  `write_tiers`, `tier_of`, `_iso`, `next_round` and `_tier_cohort`;
  `pad suspects --tiers` and `--round`; the suspects deck's self-dealing
  round; `tier_at` in `clean`'s re-clean reset.
* Kept, as history: `images.tier` and `tier_at`, the `suspects:tier` facts,
  the frozen rounds in `STORE/suspect_models`, every dealt card. The
  suspects / holdout / again decks serve what is stored.
* Kept, because others use it: `suspects.vectors` / `fetch` (`reject`,
  `medium`, `pref`, `bg`, `answers`, `finetune`, `dupes`), `LGBM`,
  `open_round`, `_pick`, `_insert`, and the tier arithmetic the cited probes
  replay.
* No reader of `images.tier` is left in `pad/`. Probes that read it
  (`style_triplets`, `reject_head77*`, `aspect_buckets`, `flip_words`) are
  records of passes already run.

**`emb_iso` has one consumer left and it is already refusing.** Only
`suspects._features` requires it (the outlier views merely list it), behind a
guard at 90% of live stats rows, and the column is at **83.0%** with nothing
filling arrivals any more. So `pad suspects` with `--certify`, `--uniform`,
`--keep`, `--again`, `--holdout` or `--retire` raises today until a 2.2 h
`pad outliers --iso` is run. Nothing schedules that pass and nothing should:
those deals belong to the retired stage. `probes/retier_unscored.py` (§ 14hf)
calls the deleted `tiers` and runs only at fb8e395 or earlier.
