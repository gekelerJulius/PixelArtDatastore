## 165. A stronger whole-image critic as the final exam

* **Status quo** - the pixel critic sees 32² crops (no composition) and the
  SigLIP critic is linear (§ 14jx). A pass on both could still be
  separable by a critic that sees the whole drawing non-linearly.
* **Improvement** - once 161 certifies a tie: an MLP on SigLIP2 + DINOv2
  vectors and a CNN on the whole native canvas (padded to 192), both C2ST
  with the same folds, plus a blind owner A/B of 100 fake/real pairs.
  Yardstick: every critic within its real-vs-real floor; owner accuracy
  CI covers 0.5. Not a training signal, ever - it is the held-out exam.
* **Code ready** - no; `probes/c2st.py`'s fold and bootstrap code carries
  over, the A/B deck is `ab.js`.
* **Time** - ~2 h of code + CPU; owner cards ~5 min.
