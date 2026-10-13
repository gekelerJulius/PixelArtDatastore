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

**2026-10-04 - the 54 labels are back.** `pair_verdicts` had 5 frame + 23
different: the path-to-id conversion dropped every pair keyed by a
`derived/<id>.png` path, 116 of the SQLite table's 427 (17 frame, 9 different,
40 copy, 50 recolour; one recolour does not resolve). They were restored from
`library.db` through `answers.record` with their original timestamps, so the
table holds 22 frame + 32 different again. 102 of those 108 images are
rejected and purged, so the 54 cannot be re-asked: a re-read reuses their
stored answers in `probes/frame_gate.json` (same model, same prompt) and asks
only new pairs, ~96 of them to reach 150. `frame_gate.py` reads ids now.

**2026-10-13 - GIF frames do not stand in for the verdicts (§ 14io).** Entry
125 cut 300 proved frame pairs out of gated animated rows: the same request
calls 0.587 [0.529, 0.643] of them "same" against 0.909 on the 22 hand frames
(-0.322 [-0.437, -0.179], bound +-0.05), so they are a different population
and the ~96 verdicts are still a person's. They also read at chance against
the 32 hand `different` pairs (AUC 0.475 [0.385, 0.564]): the 0.670 above
holds for the near-duplicate frames `/pairs` deals and not for frames in
general, which is what a corpus pass would meet.
