# 14kq — Qwen3-VL-4B without tags writes the v3 captions: level on retrieval, half the invented nouns

**Claim.** In todo 222's bake-off, Qwen3-VL-4B prompted without the noun head's tags (arm q4) finds its own image as
well as the best arm and invents less than half as many nouns. 700 held v3 rows: 500 windows and 200 whole images
without a description.

| arm | R@1 window (500) | R@1 whole (200) | minus best [95%] | invented a caption | captions with one | words | img/min |
|---|---|---|---|---|---|---|---|
| q4n (4B, tags) | 0.592 | 0.850 | — | 0.820 [0.727, 0.913] | 0.447 | 23.4 | 132 |
| **q4 (4B)** | **0.578** | **0.825** | **−0.017 [−0.053, +0.019]** | **0.359 [0.307, 0.411]** | **0.257** | **21.2** | **168** |
| q4 at 256 px | 0.558 | 0.845 | −0.026 [−0.060, +0.010] | 0.360 | 0.279 | 20.9 | 209 |
| q354 (Qwen3.5-4B) | 0.538 | 0.770 | −0.061 [−0.100, −0.024] | 0.334 | 0.239 | 23.5 | 119 |
| q35 (Qwen3.5-2B) | 0.500 | 0.700 | −0.109 [−0.149, −0.070] | 0.433 | 0.284 | 28.2 | 293 |
| q35n (2B, tags) | 0.504 | 0.730 | −0.097 [−0.133, −0.061] | 0.659 | 0.387 | 26.7 | 283 |

The tags buy q4n +0.017 R@1, which is inside the interval. They cost 0.46 more invented nouns a caption and 0.19
more captions with at least one: a primed captioner names 52% of the tags it is given, and the judge calls 18% of
those absent. Both Qwen3.5 sizes trail the 4B outside their intervals. The 2B is 1.7x faster, but it is −0.109 on
retrieval. q4 at full size is what the Kaggle job runs (todo 222 A, from 2026-12-18 01:10). Its rate there,
vLLM with the SDPA vision encoder on two T4s, is 304 img/min a card, against the 168 read here at the bake-off's
settings.

**Why asked.** Todo 222 gives every v3 row a 25–35-word caption of its own pixels. The owner asked for a cheap
captioner, primed with the nouns if that helped (2026-12-16). The lineup was cut by public benchmarks to the
Qwen3.5 and Qwen3-VL 2B and 4B sizes.

**Method.** `probes/palette/captioner_bakeoff.py` prep, caption, claims, judge and score:
- R@1 is CLIP B/32 retrieval of the own image within its kind (§ 14kp's ruler). It is not SigLIP, because the tags
  are a head on SigLIP2's image vector.
- An invented noun is a spaCy noun of the caption that Qwen3-VL-8B, which is no arm's author, answers absent for
  that image (§ 14fr's question). There were 7,056 judged pairs, run on a Kaggle T4.
- Intervals are bootstrap over rows, paired against the best arm.
- Rates are one Kaggle T4 at 93–98% utilisation. The arms ran at the bake-off's static batch, so the production
  engine is faster (see above).

**Limits.** There is one judge, and its own error is not subtracted. R@1 within kind rewards a distinctive caption,
not a correct one, and that is why invented nouns are read beside it. The whole-image arm is 200 rows (±0.05).
