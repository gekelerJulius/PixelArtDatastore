## 39. Can a VLM tell an animation frame from a different sprite?

* **Status quo** — the gate passed, weakly (§ 14cg). qwen3-vl shown both images
  of each of 54 labelled pairs (22 frame, 32 different): balanced accuracy
  **0.642 [0.537, 0.744]**, AUC of P(same) **0.670 [0.521, 0.810]**, against
  chance for both towers (§ 14bk). It answers "same" to about two thirds of
  the different pairs.
* **Improvement** — labels, not model: at n=54 the AUC interval is ±0.145.
  Yardstick: AUC lower bound at or above 0.70 on at least 150 frame/different
  pairs, with the P(same) threshold fitted on half and read on the other,
  before any corpus pass is priced.
* **Code ready** — yes: `probes/frame_gate.py`, and `/pairs` for the labels.
* **Time** — a person working `/pairs` until ~100 more frame/different verdicts
  exist, then a minute of card.
