# The colour term off, an orphan term on (2026-10-30)

previous: [Contradictory captions in PLAN (2026-10-30)](15-contradictory-captions-in-plan-2026-10-30.md) · part of [Past
DDO: what the critics read, what the literature adds, and the next steps per outcome](../past-ddo.md) · next: [Hour 3's
failure modes, and which ones get their own term (2026-10-30)](17-hour-3-s-failure-modes-and-which-ones-get-their-ow.md)

W_PAL ran DUO's hour 4 at 0.1 of MSE's gradient: the raw rollout already sat ~5/255 from its own k-means palette
(res_pal median 0.0012) and the fakes' orphan share was 0.127 against hour 3's 0.136 - noise on 12 logged G steps,
so no bound, but an orphan on an exact palette colour costs that term nothing, so it was never aimed at the tell that
is left. Off from the hour-4 restart (W_PAL default 0), which also saved its backward through the rollout.

Is the pixel critic going to learn the orphans by itself? `probes/pix_orphan_sense.py` on hour 4's critic says not as
it stands. Real 64 px crops with orphans added (0.046 -> 0.087 of pixels) lose 0.040 [0.021, 0.058] logit, AUC 0.540;
removing the orphans from hour 3's bench fakes (0.076 -> 0.027) gains 0.054 [0.040, 0.067], AUC 0.607, so it reads
them a little. Its gradient does not say how to fix them: the descent step on a fake's orphan points toward its
neighbours' colour on 0.500 [0.496, 0.503] of 79,291, and |grad| there is 1.19x the rest. The controller adds a
reason it may never learn them: it skips the critic's steps above 0.8 accuracy, which the other tells already give.

So W_ORPH (0.3, weighted like the critics) asks for the excess directly: of the raw rollout, the q most unlike their
nearest 4-neighbour, q = the fake's orphan share over its own real's, so the real's dither stays free and the
gradient is the fix by construction. The orphan rate is no longer a gaming check; DINO and the bench's speckle stats
are.
