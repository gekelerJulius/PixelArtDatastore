## 177. A vocabulary of artists' patches: solve the seams

* **Status quo** - T1 (multiref-and-tokens.md) rebuilt the bench's reals from other scenes' real 8x8
  patches under each real's own palette and they read SigLIP 0.979 / pixel 0.772 (floor 0.475 / 0.43).
  Its join was a per-pixel medoid vote over overlapping windows, with no term for agreeing with a
  neighbour. The owner (2026-10-29) holds that the idea is promising and the seams are the problem.
* **Improvement** - a join that makes real patches seamless. Yardstick: reals rebuilt under their own
  palette below SigLIP 0.8 (from 0.979) puts T back as R1's output stage. A move of a few points
  means the 80% of busy blocks with no close match is the tell, and the next arm is structure matching.
* **Code ready** - `probes/patch_real.py QUILT=1 SNAP=1` (T2: seams gone, 0.976), `STRUCT=1` (T3: 0.854),
  `BANK_N=6000` (0.819 / pixel 0.703: bank size is slow), `FINE=f` (T4: deploy rebuilt at f=0.3 reads
  0.531 / 0.906, worse SigLIP than the draws' 0.869; reals at f=0.3 are near-copies, 11.6% px changed, so
  retrieval is closed as an output stage). T7 `probes/token_render.py`: reals redrawn 0.972, deploy 0.987, both
  fail; SDEdit-paired renderers were already pix_render v2 / paradigm gate 2 (no SigLIP gain), so output stages
  are closed and the tokens stay only as an output format for a native model.
* **Time** - T2 is a CPU hour. Each later arm is half a day of code and a CPU hour.
