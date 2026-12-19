# § 14kg. The 1-px contour worms are not what the scene critic reads (2026-10-24)

Run: `probes/unworm.py` on the `pal` arm of `scratchpad/iris_palsample/s128_k2_step` (STEP's 1 h model, § 14kf),
then `probes/bench.py` on `scratchpad/scene128`, on the CPU.

**Why it was asked.** The surest fakes in STEP's critic strip show 1-px contour lines: a third colour along the
seam between two flat regions. That is what a 3-colour transition counts (a pixel differing from both of its row
neighbours, or both column neighbours, which differ from each other). The fakes have twice the reals' share.
Potts removes isolated pixels but keeps these, and merging to 6 colours removes them along with the palette.

| arm | isolated | 3-colour transitions | colours (p50) | pixel | SigLIP | recall | R@1 | dither |
|---|---|---|---|---|---|---|---|---|
| reals | 0.031 | 0.073 | 34.5 | | | | | |
| STEP `pal` | 0.057 | 0.137 | 48.5 | 0.637 | 0.900 | 0.632 | 0.906 | 0.148 |
| `uw115`: only a pixel lying between its neighbours in Oklab | 0.041 | 0.119 | 48.5 | 0.635 | 0.901 | 0.616 | 0.898 | 0.145 |
| `uw9900`: every such pixel takes its nearer neighbour | 0.021 | 0.032 | 48 | 0.717 | 0.963 | 0.582 | 0.891 | 0.356 |

**Reading.** Most of the excess is not an anti-aliasing step between the two flats. Removing the in-between
pixels takes only a quarter of it, and the critic does not move. Removing all of them goes past the reals and
makes every column worse: SigLIP 0.963 and pixel 0.717. So the transition share is not a lever on the critic
anywhere in the range it can be pushed after the fact. A transition term in `STEP` is not worth a run on this
evidence. The worms are visible to a person, and this measures only what the two discriminators read.
