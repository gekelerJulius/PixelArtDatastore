## 79. Feed the caption model the content half of the embedding, as a feature

* **Status quo** - the captioner sees pixels and nothing else, and its opening
  is generic: "a pixel art ..." fits every image in the corpus, so the words
  that should carry the subject are spent on the medium. Measured against the
  hand-written subjects: stored captions score **subj@12 0.711** with an
  image-text cosine that ranks a right caption above a wrong one at **AUC
  0.378** - below chance, which is entry 78's fine-grained gap seen from the
  caption side (`probes/caption_cos_gate.py`).
* **Improvement** - condition the decoder on `V - proj(V)`, the stored
  SigLIP2 vector with the *named* axes projected out, as a prefix beside the
  image. § 14ec is the measurement that makes this buildable: the medium head
  folds into a rank-6 subspace holding **0.0161** of a unit vector's energy,
  removing it costs content retrieval cat@1 **-0.0005 [-0.0011,+0.0000]** and
  mAP -0.13% relative, and drives the medium head itself from 0.774 to 0.079
  - below the 0.143 chance line. So a content-only prior exists, is linear, and
  is free: every vector is already stored. Colour is the same trick on the
  recolour families (`probes/colour_axes.py`). Yardstick: **subj@12 on the same
  777 hand-written subjects, and the share of captions opening with a medium
  word**, both against the current captioner on the identical images - paired
  over items, as § 14ec is, because the two decoders see the same sprites.
* **Why it is a feature and not a filter** - the projection cannot be enforced
  by prompting ("do not say pixel art" moves the phrase, not the budget). Given
  the axis as an input the decoder has no medium signal to spend words on.
  It generalises to any axis with a linear head and labels, which is the real
  payoff: separable axes are downstream variables - conditioning, retrieval
  that ignores palette, a sampler that balances medium.
* **The control that makes it a result** - feed each image *another* image's
  content vector. If subj@12 does not fall, the decoder is ignoring the prefix
  and the gain was the prompt format - the same role the random-orthonormal
  arm plays in § 14ed, and without it a win here is not one.
* **Entry 84 ran the cheap half** (§ 14ex, 2026-09-25) and it cuts against
  this entry's premise. Told not to name the medium, qwen3-vl's medium-word
  openings fell 0.548 -> 0.314 and subj@12 did not move: -0.014 [-0.044,
  +0.017]. So "moves the phrase, not the budget" is measured - but the budget
  was not what held the subject back either: the upper bound is a fifth of
  what subject-first wording bought. A prefix that stops the medium words has
  to earn its hours on something other than the opening. Moved below 78.
* **Code ready** - **partial**. The geometry, the projection and both tests are
  `probes/medium_axes.py` and `probes/colour_axes.py`; the vectors are stored.
  Nothing wires a prefix into a decoder, and llama.cpp will not take one - this
  needs a captioner we train the projection layer for, so it lands behind or
  beside entry 78's tower rather than on the serving path.
* **Time** - hours of card for a prefix-tuning run; the axis half is minutes of
  CPU and already done.

**2026-10-04 - ruled out; both halves of the premise are measured.** The
prefix was `V - proj(V)`, which is § 14fd's *subtractive* span. As a content
reading it does not beat the stored vector. On KnownWorld cat@1 it is -0.019 to
+0.000 at r 16-256. On § 14ee's neighbour material it is -0.077 to +0.016, with
the stored vector at 0.466. No content arm there beats a random span at the
same rank by more than its own interval. A nonlinear head is no better either
(§ 14fe). So removing the medium axes hands the decoder no subject signal that
the image does not already give it. The other half, freeing the opening, was
§ 14ex's: subj@12 -0.014 [-0.044, +0.017]. The 78 it waited on is closed
without a captioner tower. If content conditioning ever comes back, it comes
from text (101's noun head, 110's text tower), not from a span of `emb_image`.
