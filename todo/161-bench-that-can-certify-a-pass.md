## 161. The matched bench cannot certify a pass: n = 64, and prompt and dither are read by eye

* **Status quo** - 64 held-out captions, two critics. Real-vs-real reads
  0.429 [0.330, 0.531] pixel / 0.418 [0.322, 0.516] SigLIP (§ 14jx), so the
  bar is reachable but a ±0.1 interval cannot tell a tie from 0.6. Prompt
  following and dithering on request are checked on visual pairs only.
* **Improvement** - a bench whose pass is a result: n >= 256 matched
  captions (interval ~±0.05), a TOST against the real-vs-real floor with the
  margin stated; prompt score = SigLIP2 text-image cosine of each fake to its
  caption against its real's to the same caption (paired, CI); dither score
  = `arm_stats` dither share on prompts tagged dithered against their reals'
  (0.090), and on untagged prompts (must stay near the reals' 0.014); a
  "soft"/"blurry" prompt must move softness toward its reals (§ 14jx: 0.365
  against reals' 0.572).
* **Code ready** - partly: `scratchpad/matched/make.py`, `probes/c2st.py`,
  `probes/c2st_floor.py`, `scratchpad/arm_stats.py`. Missing: 256-caption
  draw, the paired text-cosine, the TOST line.
* **Time** - ~1 h of code; sampling 256 is ~80 min of card per arm, so it
  runs only on a candidate that already ties at n = 64.

**Built 2026-10-22: `probes/bench256.py`.** No unseen image exists under the LoRA's filter: all 26,218 gated
rows are in `data.pkl`, and only the first 64 were held out. So the other 192 are training images, drawn with
seed 0, each with the prompt as training saw it. The risk is memorisation, so it is measured, not assumed:
`prompt_follow.py` with `BENCH=scratchpad/matched256` prints each fake's cos to its own real on trained-on
rows against held-out rows, with an unpaired CI. `bar.sh`, `c2st.py` (`C2ST_DATA`), `detail.py` and `size.py`
take the same dir. It runs on the first candidate that ties at n = 64, which DDO's round 1 already does.
