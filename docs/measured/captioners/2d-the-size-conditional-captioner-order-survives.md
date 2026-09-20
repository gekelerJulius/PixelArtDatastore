# § 2d. The size-conditional captioner order survives, at one end (2026-09-02)


§ 2b flagged `attrs.rank()` as resting on margins of 0.007 and 0.026 that the
old eval set could not resolve. Re-asked on the hand-labelled set, split by
drawn size (native pixels, `max(width,height) / pixel_scale`):

| | <32px, n=86 | ≥32px, n=427 |
|---|---|---|
| qwen3-vl | 0.279 | **0.487** |
| florence2 | 0.279 | 0.330 |
| joycaption | 0.233 | 0.398 |
| wd-tagger | 0.070 | 0.185 |

joycaption − florence2 is **−0.118, CI [−0.165, −0.071]** below 32px and
**+0.068, CI [+0.023, +0.115]** above it. **The flip is real at both ends, and
this is the first measurement that says so** — it was set on margins of 0.007
and 0.026 against a set that could only resolve 0.057, and it turns out to have
been right for reasons nobody had.

Getting the small end required aiming at it. The uniform draw left only 86
labels below 32px and a CI spanning zero, so a second draw took 313 more
*small sprites only*, stratified by source and skipping `hf:opengameart`
(§ 2c). That is the lesson worth keeping: the eval set to grow is the band the
open question lives in, not the set as a whole. 826 labels, 809 with a subject,
2σ = 0.034.

qwen3-vl leads both bands and goes to the top of both lists — 0.280 to
florence2's 0.264 below 32px, where nothing works well, and 0.487 to 0.330
above it.

Overall on all 809 (the mix is now deliberately small-heavy, so these totals
are lower than § 2c's and not comparable to them): qwen3-vl 0.389, florence2
0.299, joycaption 0.279, wd-tagger 0.129. qwen3-vl − florence2 = +0.090,
CI [+0.057, +0.126].
