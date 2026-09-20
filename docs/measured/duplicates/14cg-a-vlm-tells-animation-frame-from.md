# § 14cg. A VLM tells an animation frame from a different sprite, weakly: balanced accuracy 0.642 [0.537, 0.744] (2026-09-11)


TODO entry 39's gate. Neither tower separates the two classes (§ 14bk), so
`probes/frame_gate.py` shows qwen3-vl both images of a pair in one request
and asks "same subject in another frame or pose, or different images".

**The bar was rewritten before the run, and why.** The entry priced its gate
on 23 pairs (16 frame / 7 different) as "17 of 23 clears chance". `/pairs`
held **22 `frame` and 32 `different`** by the time it ran, and against a 32/54
majority, accuracy does not measure the model: always answering `different`
scores 0.593. So the registered gate - in the script's docstring before the
first request - is **balanced accuracy, the mean of the two recalls, with the
bootstrap lower bound above 0.5**.

| run | said same | recall frame | recall different | balanced accuracy | accuracy |
|---|---|---|---|---|---|
| 1 (the gate) | 41 / 54 | 0.909 | 0.344 | **0.626 [0.523, 0.729]** | 31/54 = 0.574 [0.432, 0.708] |
| 2 (with logprobs) | 40 / 54 | 0.909 | 0.375 | 0.642 [0.537, 0.744] | 32/54 = 0.593 [0.450, 0.724] |

**Exploratory, added after run 1:** the AUC of P(same) from the first token's
logprobs is **0.670 [0.521, 0.810]**. The two runs differ by one answer at
temperature 0. 11 seconds of card each, with the card at 99%.

**It passes the bar it was given, and it is a weak instrument.** Its whole
margin is the `frame` class: it calls about two thirds of the different
pairs "same", so it is a prior towards "same" with some signal under it - an
accuracy that does not beat the majority rate on either run, and an AUC
whose lower bound clears chance by 0.021. Against the towers on the same
question (base 0.536, fine-tuned 0.429, § 14bk, on 23 pairs) it is the only
route that points the right way. By the entry's own terms the labelled set is
now the bottleneck: at n=54 the AUC interval is ±0.145 wide.
