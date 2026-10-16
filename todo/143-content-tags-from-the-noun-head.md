## 143. `content_tags` from the noun head instead of `caption-wd-tagger`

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
