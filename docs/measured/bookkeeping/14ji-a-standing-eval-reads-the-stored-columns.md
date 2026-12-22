# § 14ji. A standing eval reads the stored columns, in 3.3 s

Entry 151. `pad evals` (`pad/evals.py`) scores what the pipeline *consumes* -
`pix_conf`, `reject_p`, `scene_p`, the `pref_curve` predictions and the noun
head's `image_tags` - against owner answers already in the store, and appends
`(head, metric, at, value, lo, hi, n)` to `evals` (0025). A run is flagged
`DRIFT` where a value leaves the previous run's 95% interval; the bootstrap is
seeded, so the same rows give the same interval and only a moved column flags.

First run, 2026-10-17, against the live store (`pad evals --dry`):

| head | metric | value | 95% | n |
|---|---|---|---|---|
| medium | AUC | 0.9133 | [0.8969, 0.9300] | 5,408 |
| reject | AUC | 0.9184 | [0.9069, 0.9292] | 4,592 |
| scene | AUC | 0.9368 | [0.8924, 0.9728] | 102 |
| taste | MAE | 0.5744 | [0.5589, 0.5899] | 4,465 |
| nouns | precision | 0.8891 | | 2,659 |
| nouns | recall | 0.6200 | | 3,813 |

Taste and nouns agree with the probes that fit them (§ 14fu's 0.576, § 14jd).
The whole pass is **3.3 s** against a 5-minute bar, so it needs no idle slot.

**These are not accuracies.** Medium, reject and scene read rows their heads
may have trained on; only taste is held out by construction. Quote the probe
for "how good", this for "did it change". Scene's n=102 gives an interval
0.08 wide, so it sees only a large move.

**A trap the first run caught:** taste read MAE 1.30 off `conf`. The gate
decks write their own `pref_pred` rows with `conf` as `prefhi`'s deal order,
and 600 `pref_curve` rows dated 2026-09-23 carry `conf` up to 10. The
prediction is in `value`; the eval reads `value` where `source = pref.SOURCE`.

Yardstick: `tests/test_evals.py` plants a drift (the same `pix_conf` values
shuffled across rows, a head scored on the wrong vectors) and it is flagged;
a second run on unchanged rows is not.
