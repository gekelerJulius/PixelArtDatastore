## 163. Hybrid: Iris composes, the MaskGIT refiner draws the detail

* **Status quo** - `probes/pix_render.py` holds the best pixel C2ST so far,
  0.634 [0.532, 0.731] (§ 14jx, v2 on real Iris x0 pairs). It refines a soft
  image into palette indices and adds dither (0.019-0.027) but was trained to
  reproduce its target, so it adds no detail the target lacks. Choosing
  among discrete colours cannot average, so it is sharp by construction;
  sampling hotter adds detail and noise together.
* **Improvement** - the first fallback if TODO 160 fails: train the refiner
  on detail-matched pairs (condition = Iris x0 at t ~ 0.1-0.3 of a real,
  target = that real), with the edge-map and isolated-pixel share of the
  output as its eval, and pick temperature/rounds on the matched bench.
  Yardstick: edge p50 -> 0.156 and isolated <= 0.051 with pixel C2ST
  under 0.6; SigLIP must not rise.
* **Code ready** - mostly: pairs builder and trainer exist (v2); missing the
  detail eval and a temperature sweep wired into `bar.sh`.
* **Time** - ~2 h of card (pairs + 1 h train + bench), ~1 h of code.
