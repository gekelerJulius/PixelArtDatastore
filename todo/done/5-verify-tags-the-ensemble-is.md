## 5. `verify-tags`: the ensemble is 0.8038 and nothing reads it

* **Status quo** — nothing scores a tag. On the negative control the
  whole-image cosine is 0.9348 on hand-written subjects and 0.6170 on
  wd-tagger's own tags (§ 14p); the six-feature out-of-fold ensemble with the
  neighbour vote is **0.8038 [0.785, 0.822]** (§ 14z).
* **Improvement** — the loose and strict operating points, read off FPR, and a
  consumer. Yardstick: AUC on the negative control against the best single
  feature, cross-validated.
* **Code ready** — yes (`pad verify --ensemble`); the feature list is closed:
  23 dead (§ 14u), 26 in (§ 14z), 28 priced out.
* **Time** — hours. The weights are the point (an unweighted rank-sum is
  0.6236), silence enters as its own term, and 450 verdicts over 38 images fit
  three or four features, not per-tag calibration.

SAM3 and LocateAnything-3B both failed this slot's gate - localisation carries
nothing on sprites (§ 14n, § 14p, § 14cd). SAM3.1 is unmeasured: it needs a
hand-written key map, and the run that seemed to score it scored random
weights.

**Closed: dominated** (2026-10-04, § 14gv). On entry 101's chip deck, the one
human truth per noun, the ensemble is 0.788 [0.763, 0.812] and the noun head
over the same SigLIP2 vector 0.825. The head leads by +0.037 [+0.013, +0.060],
and by +0.030 [+0.006, +0.052] with the ensemble refit on the chips. Its lead
over wd comes from the cosine and the neighbour vote, both reads of the
vector the head reads better, and `freq`/`agree:dataset` never speak on a
closed vocabulary. No consumer was asking for it, and the one that would now
reads the heads or entry 110's text tower.
