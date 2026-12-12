# The deploy palette finish is now worth 0.15 of pixel_ens, and SigLIP is the whole gap (2026-10-25)

previous: [WSD-S cycle 1 at 2e-4: no gain on scenes, a gain on the owner's taste
(2026-10-25)](14-wsd-s-cycle-1-at-2e-4-no-gain-on-scenes-a-gain-on.md) · part of [The student's training recipe,
reviewed before the 48-hour corpus run (2026-10-24)](../student-recipe-review.md) · next: [WSD-S cycle 2 at 1e-4: a tie
again, so the trunk has stalled on the bench (2026-10-26)](16-wsd-s-cycle-2-at-1e-4-a-tie-again-so-the-trunk-has.md)

A correction first. `bench.py`'s table row prints the single-seed `pixel` AUC, not `pixel_ens`, and I had copied it
under the `pixel_ens` heading. The two tables above now carry the ensemble (g15_r 0.682 where I wrote 0.654). Every
paired delta was already read on the ensemble (`--diff` pairs `scores.npz`'s `pixel`, which is the ensemble's
scores), so no verdict moves.

When the student was an hour old, `probes/student_pal.py` (k-means in Oklab at the prompt's colour budget, nearest,
Potts 0.006/0.0015, chroma x0.8) bought nothing: 0.806 -> 0.811 (student-architecture.md). On g15_r, with the same
128 samples and on CPU:

| arm | pixel_ens | SigLIP | named | dither |
|---|---|---|---|---|
| g15_r raw | 0.682 [0.613, 0.748] | 0.997 | 1.000 | -0.322 |
| + palette, Potts, chroma x0.8 (g15_pal) | 0.529 [0.462, 0.604] | 0.996 | 0.797 | +0.445 |
| + palette, Potts, chroma x1 (g15_pal1) | 0.644 [0.574, 0.712] | 0.997 | 0.856 | +0.448 |

The finish is -0.153 [-0.256, -0.053] paired against raw, and chroma x0.8 is -0.115 [-0.220, -0.015] of it (paired
against x1). So the student oversaturates the way Iris at CFG 3 does (TODO 168), and the palette alone is worth
about 0.04. Finished, the pixel critic is within reach of its real-vs-real floor (0.43 [0.33, 0.53] at n = 64,
§ 14jx). SigLIP does not move: 0.996 means it still separates almost every image. Each release from here is scored
raw and finished. What SigLIP reads is in the samples themselves. They have the layout, palette and colour of
scenes, but their objects do not hold together: a dog in a raincoat is a yellow column, and a warrior is a scatter
of armour-coloured shards. Composition and object coherence are what is left, and no finish touches them.
