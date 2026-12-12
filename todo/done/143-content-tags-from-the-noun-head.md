# 143. `content_tags` from the noun head instead of `caption-wd-tagger`

* **Status quo** — `caption-wd-tagger` holds 2,999,112 gated rows, 14.5 h at
  57.4 img/s (§ 14hq, § 14iy). Its readers:
  * `ingest.sync_tags` → `image_tags` → `content_tags` (browse `tag=`/`obj=`
    filters, `verify`);
  * the frozen scene head's weak labels (§ 14fg);
  * the pending clause of `artist-focus` (`attrs` was retired 2026-10-16)
    (`cap_wd_at IS NOT NULL`), so every row waits for the tagger before
    it runs. Dropping that clause changes `pg.PENDING` and its partial
    index, so it is an Alembic revision.

  On the owner's chip deck the noun head on the stored vector scores 0.825
  pair AUC against wd's 0.726 (§ 14gv). It is a matmul at 1,573 rows/s on the
  CPU (§ 14iu).
* **Improvement** — `sync_tags` writes the noun head's nouns over a cut as
  `image_tags` rows with their own `source`, for every live row, on the
  `vec` lane. Then `caption-wd-tagger` leaves `STAGES`, and `cap_wd_at` leaves
  `artist-focus`'s predicate.
  * **Yardstick 1:** on the chip deck, the head's tags at the chosen cut must
    reach wd's precision at 0.35 or better and its recall or better. The cut
    is picked there, not guessed.
  * **Yardstick 2:** `content_tags` covers all live rows, against 3.93M today.
* **Checks first**:
  * a scene-head refit (`bg.scene_head`) needs wd labels: keep the stored
    ones, or refit on the owner's bg cards;
  * `browse_label`'s tag-count queries read wd's comma list directly
    (`browse_label.py` ~492, ~1326, ~1619);
  * `verify`'s population is "wd-tagger's own output".
* **Code ready** — partial: the head is `nouns` (`STORE/nouns/v1.npz`) and
  `sync_tags` is the one writer. The cut and the `vec` stage are not written.
* **Time** — ~2 h of work, no card, plus a CPU pass of about an hour. It
  saves 14.5 h of card and takes the tagger out from in front of
  `artist-focus`.

**Done 2026-10-17** (§ 14jd).
* **Yardstick 1 passes.** The head's sigmoid at 0.35 against wd at 0.35 on 5,729 owner chips: precision 0.877 against
  0.753, +0.124 [+0.106, +0.143]; recall 0.626 against 0.534, +0.092 [+0.068, +0.114]. Every cut from 0.15 to 0.40
  clears both. 0.35 was picked because it writes wd's tag count.
* **What changed:**
  * `noun-tags` is a `vec` stage (`nouns.tag_run`, `nountag_at`, revision 0021), writing `image_tags` under source
    `nouns:v1`.
  * `caption-wd-tagger` left `STAGES`, and `artist-focus` no longer pends on `cap_wd_at`.
* **The checks:** the scene head's weak labels, `verify`'s population and `browse_label`'s comma-list counts all read
  the stored wd lists. Those stay.
* **Yardstick 2 is in progress.** The backfill started 00:45 on 10-17 with 6.15M pending, at ~9,300 rows/min in the vec
  lane, which is ~11 h. Its cost is the `image_tags` INSERT, not the matmul.
* **Yardstick 2 passes (2026-10-17 06:15 UTC).** 359 rows pending of 6,351,115 live. Of the 130,394 live rows with no
  `image_tags` row, 129,852 are not embedded yet (they pend upstream), and 542 were stamped with no noun over the cut,
  which counts as an answer.
* **Not done:** `content_tags` is source-agnostic, so the 3.93M rows that already had wd tags now carry both sets.
  Dropping wd's from the view is a separate call.
