## 122. Read the captioners' rate on restart: several chunks a call

* **Status quo** — `caption-wd-tagger` logged 28 rows/s in 256-row chunks
  against a 58 img/s forward pass, and florence2 paid the same ~5s of
  picking per chunk (§ 14hh). Both now take several chunks a call
  (`_caption(chunks=)`: florence2 4, tagger 8), unmeasured because the card
  was held by another job.
* **Improvement** — yardstick: the tagger ≥ 45 rows/s and florence2 ≥ 11
  rows/s on `./status.py 60`, with `nvidia-smi` beside it (a rate is not a
  measurement without the card's utilisation). If the tagger stays under
  40, the overhead is not the select and the multiplier goes back.
* **Code ready** — yes, applied.
* **Time** — ten minutes after `./run-all.sh`.
