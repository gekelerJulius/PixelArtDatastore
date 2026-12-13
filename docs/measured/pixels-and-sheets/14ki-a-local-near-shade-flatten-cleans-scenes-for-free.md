# § 14ki. A local near-shade flatten cleans the scene backgrounds at no cost to either critic (2026-10-24)

Run: `probes/flatten.py` on the `pal` arm of `scratchpad/iris_palsample/s128_k2_ddo` (DDO r1, § 14kh), then
`probes/bench.py` on `scratchpad/scene128`, on the CPU. Medians are from `scene_post.steps` and `unworm.shares`.

**Why it was asked.** By eye, DDO r1 follows its prompts. Its flat regions, though (the red field behind the
whale, the moon, the backdrop behind the dragon), are drawn as meandering 1-px contours between two near-equal
shades. These are the quantised level sets of a low-amplitude field that the reals draw flat, and they are the
0.06-0.1 Oklab steps the fakes have 5x of. § 14ke's global merge of close shades took ramps down with them and
cost SigLIP. § 14kg showed the 3-colour transitions are a different excess. `flatten` is local: in a 5x5 window,
a pixel takes the most common colour among those within tau of its own, in two passes.

| DDO r1, scene128 | 0.06-0.1 steps | isolated | colours | median step | pixel | SigLIP | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reals | 0.023 | 0.031 | 34.5 | 0.150 | | | | | | | |
| `pal` | 0.114 | 0.050 | 46.5 | 0.094 | 0.609 | 0.882 | 0.849 | 0.674 | 0.844 | 0.922 | 0.257 |
| tau 0.06 | 0.096 | 0.040 | 44.5 | 0.099 | 0.638 | **0.878** | **0.760** | 0.669 | 0.852 | 0.914 | 0.226 |
| **tau 0.10** | **0.013** | 0.011 | 43.5 | **0.153** | 0.636 | 0.888 | 0.790 | 0.629 | 0.852 | 0.891 | 0.264 |
| tau 0.14 | 0.013 | 0.005 | 43.5 | 0.182 | 0.688 | 0.903 | 0.845 | 0.617 | 0.836 | 0.891 | 0.252 |

**Reading.** At tau 0.10 the step table lands on the reals' (small steps 0.013 against 0.023, median step 0.153
against 0.150), with the palette kept (43.5 colours). The named statistics' critic improves, 0.849 -> 0.790.
SigLIP and the pixel CNN move inside their intervals (pixel's is [0.537, 0.675]). By eye the backgrounds go from
contour noise to flat drawn shading, and the subjects are untouched. Neither discriminator reads the contours,
which is the third time a scene post-process has left them where they were (§ 14ke, § 14kg), but the goal also
asks for clean output, and this is free on both critics. So `flatten(tau=0.1)` is deploy's last finish on
scenes. It is applied after the fact for now: `PRESET=deploy` is unchanged while queued runs read it.
