## 138. `caption-wd-tagger` leaves 30% of the card idle and nothing explains it

* **Status quo** — 41.2 img/s standalone with the card at 69-71% and 155 W,
  against a compiled forward of 58 img/s (§ 14h). 4.4M rows pending is 29.8h
  at this rate and 21.2h at the forward's. It is not the prep threads (3
  against 6: 41.2 / 41.6 against 39.8 / 43.7) and not the pending select
  (1.6s of a 75s run). py-spy puts the main thread on the forward line for
  54.6s of 75s (docs/measured/throughput.md § 14hp), and that line is three
  things: a pageable 77 MB fp32 copy to the card, the forward, and the
  `.cpu()` that waits for it.
* **Improvement** — split that line and time the halves (`torch.cuda.synchronize`
  around each), then try the cast to half and `pin_memory()` inside `prep`.
  Yardstick: img/s and card utilisation over 3,200 rows from
  `probes/throughput_matrix.py caption-wd-tagger`, tags identical on the same
  rows (the cast and the pin change no arithmetic). 50 img/s at >= 85% is the
  bar; under 45 it is closed with the timing.
* **Code ready** — partial: the probe and the profile exist, the split does not.
* **Time** — ~1h, 10 minutes of card.

**Done 2026-10-09** — 57.4 img/s at 93% and 191 W. It was not the forward line: the pending select sorted the whole backlog per call, the write sat on the card's thread, and the decode read-ahead was shorter than a batch (docs/measured/throughput.md § 14hq). The cast and the pin are worth <= 1.2% and were not adopted.
