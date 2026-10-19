## 152. Rebuild the text run's pair cache before the next text fine-tune

* **Status quo** — `trainpairs.npz` is the 2026-09-06 build: 537,150 of its
  1,081,267 pairs are on retired images, and `finetune.dataset()` refuses it,
  so `pad finetune` (the text run, `--freeze-image` included) cannot start
  (§ 14jl). `--image` and `--content` draw their own pairs and are unaffected.
* **Improvement** — `./gpu-job.sh finetune-build .venv/bin/python -m pad
  finetune --build`, gated to live rows: ~4.22M distinct texts at ~890/s.
  Yardstick: the build finishes, `dataset()` reads it, and the surviving pair
  count (194,937 in September) is printed - a count far off that is a reason
  to read the rank histogram before training on it. Two cheap things first:
  * `TEXTCACHE` is written only at the end, so a build killed at 70 minutes
    keeps nothing - save it in chunks, as CLAUDE.md asks of a long pass.
  * ~5.8M of the rows are titles. Ask on a few thousand whether a title pair
    survives rank >= 0.9 as often as a caption pair, and drop or cap titles in
    SQL if not, before paying the tower for them.
* **Code ready** — yes: `score()` streams the live matrix through
  `dupes.vectors` (the old read was ~100 GB), `SOURCES` is gated, and
  `dataset()` names the command when the cache is stale.
* **Time** — ~80 min of card for the text tower plus the negatives pass
  (unmeasured), ~1 h of work for the two items above. Only worth it when a
  text fine-tune is booked: nothing reads the cache otherwise.
