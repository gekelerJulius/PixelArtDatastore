## 168. CFG 3 oversaturates, and saturation is most of what the pixel critic reads

* **Status quo** - fakes carry 1.37x (EMA30) to 1.49x (DDO r1) their matched
  real's Oklab chroma, more saturated in 81-88% of pairs. Chroma is the
  statistic the CNN critic's score tracks most (rho +0.52), and its surest
  fakes are saturated magenta sunsets (`probes/critic_why.py`,
  docs/generation/past-ddo.md). Scaling DDO r1's chroma by 0.8 after the fact
  takes pixel C2ST 0.674 -> 0.467 [0.368, 0.569] and SigLIP 0.533 -> 0.500
  [0.396, 0.601], both inside their real-vs-real floors, with R@1 at 0.953.
* **Improvement** - the same result with the factor not fitted to the bench,
  and with the cause fixed if possible: (a) bench256 of the best DDO weights
  at `NCOL=prompt`, scored raw and at chroma x0.8 (the factor fixed from the
  64; the 192 drawn prompts are the out-of-selection check); (b)
  `RESCALE=0.7` (Lin et al. 2024's guided-v rescale) on the 64 bench.
  Yardstick: TODO 161's bar at n = 256; for (b), chroma within 10% of the
  reals' and both critics no worse than x0.8.
* **Code ready** - yes: `CHROMA` and `RESCALE` in `probes/iris_palsample.py`
  (both default off), `scratchpad/chain_v.sh` (W, NAME from the environment).
* **Time** - ~2 h 5 m of card (bench256 ~1 h 40 m, rescale arm ~25 min), then
  CPU scoring. Runs as chain-v when DDO round 2's benches are read.
