## 177. A vocabulary of artists' patches: solve the seams

* **Status quo** - T1 (multiref-and-tokens.md) rebuilt the bench's reals from other scenes' real 8x8
  patches under each real's own palette and they read SigLIP 0.979 / pixel 0.772 (floor 0.475 / 0.43).
  Its join was a per-pixel medoid vote over overlapping windows, with no term for agreeing with a
  neighbour. The owner (2026-10-29) holds that the idea is promising and the seams are the problem.
* **Improvement** - a join that makes real patches seamless. Yardstick: reals rebuilt under their own
  palette below SigLIP 0.8 (from 0.979) puts T back as R1's output stage. A move of a few points
  means the 80% of busy blocks with no close match is the tell, and the next arm is structure matching.
* **Code ready** - quilting (T2) is `probes/patch_real.py QUILT=1 SNAP=1`, running via
  `scratchpad/quilt.sh`. Next in order: structure-match + bind colour, a learned seam healer
  (palette-index output, trained on reals only), WFC-style exact overlaps (§ Seams).
* **Time** - T2 is a CPU hour. Each later arm is half a day of code and a CPU hour.
