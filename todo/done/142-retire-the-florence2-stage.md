## 142. Retire `caption-florence2`: its one real reader is `attrs`

* **Status quo** — `caption-florence2` holds 2,402,885 gated rows (490,725
  scene), 65 h at 10.3 rows/s (§ 14ij, § 14iy). It sits first in the GPU
  lane after `caption-qwen3-vl`, so after this week every other GPU stage
  waits behind it. Its readers:
  * the `attrs` prompt, where it is worth 0.10 of the merge (§ 14hu);
  * `align`'s source scores;
  * `verify`'s `agree:florence2` feature;
  * the label cards' proposals, where `browse_label` already skips rows whose
    only proposals are florence2 and wd-tagger.

  Its subject is 0.21-0.23 under qwen3-vl's, and the noun head beats it on
  the chip deck, 0.825 against 0.69 (§ 14gv).
* **Improvement** — out of `pipeline.STAGES` once 141 is in, with
  `pad caption florence2 --limit n` kept for samples and every stored row
  kept. Yardstick: 65 h of card leave the lane's queue, and these still run
  and pass:
  * `verify`'s harness (`tests/test_verify*`);
  * the label decks (`tests/test_browse*`).
* **Checks first**:
  * `verify.INSTRUMENTS` and `FEATURES` read only rows that already have a
    florence2 caption; no stage starts pending on one;
  * the `embed-text` predicate (`pg.PENDING`) names `cap_florence2_at`, and
    that stage is retired;
  * `docs/pipeline/7-...md` says what replaced it.
* **Code ready** — yes, one tuple out of `STAGES` plus the docs.
* **Time** — ~30 minutes, no card. It saves 65 h. It is behind 141, because
  while `attrs` runs, florence2 is what `attrs` reads on a sprite row.

**Done 2026-10-16** — `caption-florence2` left `pipeline.STAGES` with `attrs`, its one real reader; 2.40M pending rows and ~65 h of card not spent; stored florence2 captions stay (§ 14iy).
