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
Real-vs-real at n = 256 (`BENCH=scratchpad/matched256 probes/c2st_floor.py`, 256 other training reals each
nearest in canvas size): pixel 0.430 [0.381, 0.479], SigLIP 0.475 [0.427, 0.528]. The intervals are
+-0.05, as planned. The pass bar is a fake arm whose CI overlaps these.

**2026-10-22: three rows added to the bar** (docs/generation/past-ddo.md).
- *Named-stats critic* (`probes/critic_why.py`). It separates at 0.77-0.87 where the CNN reads
  0.47-0.67, so it is reported beside the two named critics and never rounded into them.
- *PRDC recall* on SigLIP vectors against a real-vs-real control, to catch self-play collapse.
- *TOST* against the n = 256 floor with a ±0.05 margin.

The memorisation gap decides whether the 192 drawn prompts count at all.

**PRDC row (2026-10-22, `probes/prdc_check.py`).** This scores against 2,048 training reals that the
bench does not hold, with a floor band over 20 draws of 64 other reals. DDO r1 at x0.8: precision
0.797 (floor 0.809 [0.764, 0.877]), **recall 0.770 (floor 0.842 [0.793, 0.889])**, coverage
0.137 (0.137 [0.112, 0.164]). Recall sits under the band's 5th percentile: the fakes spread a
little less than 64 reals do, though each fake looks like one of ours. At n = 64 that is one
reading. Bench256 is where it becomes a number, and a later DDO round has to hold it.

**2026-10-22: bench256 failed the claimed pass** (docs/generation/past-ddo.md § bench256). SigLIP 0.850
and pixel 0.614 at n = 256, against 0.448 / 0.453 on the held 64 every arm was chosen on. The 64 bench is
retired as a decision tool. Screen arms on 128 drawn prompts, and score the held 64 once per candidate.
