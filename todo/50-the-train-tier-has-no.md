## 50. The train tier has no reader

* **Status quo** — v36 froze a train tier of 578,456 of the 663,428 images it
  scored: 14/990 pooled cards rejected, 1.60% weighted, ub 2.63% (§ 14dc). It
  exists only as `t_train` in `v36.json`. Nothing downstream reads it, so the
  training set is still "every live image". 25,832 live images sit outside the
  scored population: 4,888 answered (4,864 keeps), the holdout, and rows with
  no vector.
* **Improvement** — `pad suspects --train v36` lists the tier the way
  `--retire` lists fires: live images whose frozen score is <= `t_train`, plus
  the person's keeps, minus the holdout. It is written once beside the model,
  like `v9.retire.txt`, so a later round cannot move the set under a training
  run. Images ingested after v36 are listed apart: the bound was read on the
  population v36 scored, not on them. Yardstick: the listed fresh count equals
  v36's `train`, 578,456, less what was retired or answered since.
* **Code ready** — partial: `score_all` scores a frozen round, and
  `retire_fires` has the list-then-apply shape. The listing is not written.
* **Time** — an hour. No card.
