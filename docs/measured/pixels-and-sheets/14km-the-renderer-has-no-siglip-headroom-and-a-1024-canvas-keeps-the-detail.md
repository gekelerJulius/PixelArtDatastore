# § 14km. The renderer has no SigLIP headroom to train toward, and a 1024 canvas keeps the detail SANA's VAE lost (2026-10-28)

Probes: `probes/pix_adv.py` (`train`, `bestof`), `probes/siglip_why.py` (`vae`, `sana`, `score`). Output:
`logs/pad-job-pix-adv2.log`, `logs/pad-job-pix-bestof.log`, `scratchpad/siglip_why_vae_score.txt`.

**D on C, second run (paradigm.md gate 4).** This run's pixel critic trained from a replay of fake crops beside a
bank of real crops, 4 steps of 128 per generator step. The first run's critic had sat at 2 ln 2. The fresh held-out
judge (n = 128, lower is better on both):

| eval | siglip | pixel | kid |
|---|---|---|---|
| init | 0.944 | 0.399 | |
| 30 min | 0.924 | 0.501 | 0.063 |
| 1 h | 0.927 | 0.522 | 0.067 |

Its pixel critic did learn: acc_pix rose from 0.64 to 0.74. SigLIP's gradient was paid in speckle anyway: checker
dither on flat regions, stray pixels in water, small objects melting into blobs. That is the first run's failure,
only slower. The gate asked for SigLIP <= 0.894 with the pixel score held, and it is killed.

**Why it was gamed, and why a better trainer would not fix it.** A policy gradient against the same critics would
compute no input gradient through SigLIP, so it could not follow SigLIP's noise directions. It would also get credit
only for draws it actually made. But a policy gradient can at best learn to produce what best-of-K selection
already gets. `bestof` measures that ceiling. It takes K = 8 draws per held-out pair from the init renderer and
lets the run's own critics pick one:

| pick | siglip | pixel | kid |
|---|---|---|---|
| first draw | 0.944 | 0.434 | 0.074 |
| random draw (null) | 0.942 | 0.424 | 0.074 |
| best by the SigLIP head | 0.934 | 0.402 | 0.063 |
| best by the pixel critic | 0.941 | 0.415 | 0.073 |
| best by both (z-sum) | 0.937 | 0.383 | 0.064 |

The two null draws differ by 0.002 on SigLIP and 0.010 on the pixel score. The critics' best pick gains 0.008 on
SigLIP. The gap to the reals is 0.44. So within one condition the renderer's draws do not differ in what SigLIP
reads. The critic scores show the same thing directly: the spread within a pair is 0.19 against 1.40 between
pairs, and the SigLIP and pixel rankings are unrelated within a pair (Spearman -0.016). There is a pixel gain of
0.04, which a draw can take for free with best-of-K at sampling time. **No objective on this renderer reaches
SigLIP's tell.** It is a 40 px convolutional net with no text, and the tell is missing structure (§ 14kl). Pushed
toward it, the net can only add texture, and texture is exactly what the pixel critic catches.

**The VAE's loss is the canvas budget, not the VAE.** DC-AE alone, with no transformer, snapped to the real's exact
palette. The `_snap` columns read against re-embedded reals (vs_ident):

| canvas cap (TOP) | raw | snapped | xfer |
|---|---|---|---|
| 512 (sana_ft's) | 0.951 | 0.827 | 0.880 |
| 1024 | 0.803 | **0.655** | 0.664 |
| 2048 (bf16, `VAE_BF16=1`) | 0.731 | **0.530** | 0.509 |

At 1024 the snapped VAE sits inside the 0.51-0.69 band of the palette, chroma and speckle transforms, and its
probe no longer catches the generator (0.664 against 0.880). At TOP 512, 54 of scene128's 128 reals get k = 1, so
one f32 latent holds 32x32 native pixels. At 1024 that is 16x16 for most of them, and at 2048 8x8, where the snapped
round trip is at chance (0.530, xfer 0.509). SigLIP keeps reading detail all the way down, so 1024 is not a ceiling.
It is the canvas a draw can afford. Measured on the card for 20 steps with CFG at the full canvas (`sana_cost.py`):
about 1.4 s at 512, 2.5 s at 1024 (with a tiled fp32 decode) and 11 s at 2048. Training costs scale with the
latent count, which is 4x and 16x. A decoder fine-tuned at the cell edge (`probes/dcae_dec.py`) is the way to get
2048's round trip at 1024's cost: the latents stay the same, so the LoRA and the transformer's cost are unchanged.

**What this changes.** The detail can come from the condition instead of the adversary. Scenes go through SANA at a
1024 canvas, and the renderer restates them; restating is the job CE already trains it for.

**Drawn at 1024** (scene128 with 20 steps and CFG 4.5, `scratchpad/sanaft_gate.sh` under `SANA_TOP=1024`; `_pal` is
`student_pal`'s palette finish; lower is better on pixel, SigLIP and KID):

| arm | pixel | siglip | kid | R@1 |
|---|---|---|---|---|
| s8615 LoRA (512 base), canvas 512, raw | 0.872 | 0.999 | 0.248 | 0.883 |
| same, `_pal` | 0.821 | 0.983 | 0.115 | 0.898 |
| s8615 LoRA, canvas 1024, raw | 0.950 | 0.999 | 0.237 | 0.805 |
| same, `_pal` | 0.909 | 0.990 | 0.154 | 0.781 |
| untuned 1024 base, canvas 1024, raw | 0.881 | 1.000 | 0.223 | 0.906 |
| same, `_pal` | 0.883 | **0.949** | 0.074 | 0.914 |
| same, w3 finish from t 0.6, `_pal` | 0.836 | 0.960 | 0.062 | 0.906 |

A LoRA run off its training size loses composition. The base built for 1024 keeps it, and after the palette finish
it is the first arm SigLIP separates at under 0.95. The pixel critic still finds it, because the base has SANA's
own look, which is what the 512 LoRA was trained out of. So the LoRA is retrained on the 1024 base at TOP 1024.

**The LoRA retrained on the 1024 base** (`scratchpad/sana_ft/b1024`, TOP 1024, 4096 latent tokens per step, 0.35
it/s). Its held-out flow loss flattened by about 40 minutes (mean 0.583 untuned, 0.567 at step 633, 0.565 at 1259,
0.566 at 1883). Drawn from step 1259, and measured against the bar `ft86150.6_pal` in the same bench run:

| arm | pixel | siglip | kid | R@1 |
|---|---|---|---|---|
| bar `ft86150.6_pal` | 0.553 | 0.984 | 0.102 | 0.875 |
| b1024 s1259 raw | 0.911 | 0.995 | 0.143 | 0.914 |
| b1024 s1259 `_pal` | 0.833 | **0.953** | **0.061** | 0.914 |
| b1024 s1259, w3 finish from t 0.6, `_pal` | 0.613 | 0.976 | 0.077 | 0.875 |

These are paired differences from the bar with 95% intervals. For `_pal`: SigLIP -0.031 [-0.055, -0.010], KID -0.042
[-0.053, -0.028], R@1 +0.039 [-0.008, +0.086], and pixel +0.245 [+0.177, +0.315]. Against the untuned base's `_pal`,
the LoRA moved pixel from 0.883 to 0.833 and KID from 0.074 to 0.061, and SigLIP held. A 512-trained w3 finish buys
the pixel score back by giving SigLIP away. It ties the bar on SigLIP and pixel within the intervals and wins on KID
(-0.025 [-0.038, -0.013]).

**The LoRA has plateaued.** Step 3778 (3 h), paired against step 1259 in the same bench, has pixel +0.009 [-0.023,
+0.043], SigLIP +0.004 [-0.009, +0.019] and KID +0.009 [+0.000, +0.017] on `_pal`. At this bench's resolution, more
training changes nothing, and the held-out flow loss agrees (0.565 to 0.567 from step 1259 on). The pixel gap
(+0.245 against the bar) is therefore not something more LoRA steps close. The critic's surest fakes show where it
is: contour bands where a soft gradient was snapped to the palette, staircase edges coarser than the grid, and stray
specks. That is the soft decode meeting a hard snap. `probes/dcae_dec.py` is the next lever. It is a decoder
trained to emit the flat k x k cells, with the latent space unchanged. The 512 and 1024 repos ship a byte-identical
DC-AE, so one decoder serves both.

**The decoder is not the gap, and an L1 decoder fine-tune makes SigLIP worse.** `dcae_dec` ran 30 minutes at TOP
1024 (batch 2, since DC-AE has no gradient checkpointing and 8 crops of 256 px ran out of memory). It took held-out
L1 from 0.0321 to 0.0287, but the snapped round trip went from 0.655 to **0.687**, and raw from 0.803 to 0.854,
with more pixels changed (0.926 against 0.828). L1 pays for detail it cannot recover from the latent by spreading
small errors over flat cells. The decisive number is the pixel critic on the real images' own round trip. Run
through the bench (its SigLIP and KID columns are twin-leaky here, since these are the bench reals), snapped
`vae_top1024_snap` scores pixel **0.547** and `vae_top2048_snap` 0.385, against the bar's 0.553 and the b1024
draws' 0.833. At 1024 the VAE already decodes pixel art the critic accepts, so the 0.28 is the generator's latents,
not the decoder. Stopped. A decoder trained adversarially could invent detail, but that is the gaming path gate 4
closed.

**No draw or finish knob closes it** (s1259, scene128, paired against s1259 at CFG 4.5 / 20 steps `_pal`;
`scratchpad/cfgsweep.sh`, `student_pal.py`'s env):

| change | pixel | siglip | kid |
|---|---|---|---|
| CFG 2.5 | +0.000 [-0.031, +0.033] | +0.020 [+0.005, +0.037] | +0.027 [+0.017, +0.038] |
| CFG 7 | +0.037 [+0.006, +0.069] | -0.008 [-0.020, +0.002] | -0.002 [-0.008, +0.002] |
| 40 steps | +0.019 [-0.001, +0.041] | -0.005 [-0.014, +0.004] | -0.001 [-0.007, +0.003] |
| finish chroma 1.0 (from 0.8) | -0.029 [-0.078, +0.019] | +0.011 | |
| finish palette = the paired real's (`PAL_FROM=real`, oracle) | -0.015 [-0.053, +0.023] | +0.011 [-0.000, +0.025] | +0.016 [+0.008, +0.025] |

The oracle row matters most. Gate 2 found the palette to be the pixel critic's lever on the recon (0.526 from the
real's palette against 0.657 from the x0's), but on drawn layouts the true palette moves nothing. What the critic
catches on these draws is how the pixels are arranged, not which colours they use, so no palette predictor can
close this gap.

**A lower finish t is a point on the same trade-off curve** (`scratchpad/tsweep.sh`: w3 finishes s1259's draws
from t, then `_pal`):

| finish t | pixel | siglip | kid |
|---|---|---|---|
| none | 0.833 | 0.953 | 0.061 |
| 0.3 | 0.807 | 0.964 | 0.065 |
| 0.4 | 0.717 | 0.968 | 0.067 |
| 0.5 | 0.745 | 0.970 | 0.071 |
| 0.6 | 0.613 | 0.976 | 0.077 |

Every step toward the student's look buys pixel score and pays for it in SigLIP and KID. Paired against no finish,
t 0.5 gives pixel -0.139 [-0.181, -0.100] for SigLIP +0.017 [+0.002, +0.034]. No t wins on both. Iris + DDO
(pixel 0.515, SigLIP 0.869, KID 0.033) is still ahead of every SANA arm on every critic, so the next gate goes back
to Iris and asks whether a finer display scale (K 4) does for its SigLIP what the 1024 canvas did for SANA's
(`scratchpad/k4gate.sh`, scene128's 74 scenes of at most 256 px).

**Back to Iris: the SigLIP gap is the big scenes, and a finer display scale is no free win.** The current best
model, Iris DDO at K 2 (`s128_ddo_cfg4.5`), benched on scene128 split by native long side (`scratchpad/scene74`,
`scratchpad/scene54`, the bench's own rows; each subset's critics are fitted on that subset alone):

| subset | pixel | siglip | kid |
|---|---|---|---|
| 74 scenes <= 256 px | 0.532 | **0.748** | 0.035 |
| 54 scenes > 256 px | **0.505** | 0.897 | 0.048 |
| SANA b1024 s1259 `_pal`, the same 54 | 0.512 | 0.943 | 0.070 |

The pixel critic cannot tell the big scenes from reals. SigLIP reads them shrunk to its input, which leaves global
tone and composition, the flatness `current-recipe.md` saw grow with size. At K 4 (each art pixel a 4x4 block, so
4x the tokens; `scratchpad/k4gate.sh`, about 30 s an image) on the 74, paired against K 2:

| arm | pixel | siglip | kid |
|---|---|---|---|
| scene DDO LoRA (trained at K 2) drawn at K 4 | +0.163 [+0.038, +0.289] | +0.108 [+0.052, +0.172] | +0.016 [+0.007, +0.028] |
| sprite DDO LoRA W (trained at K 4, no scenes) at K 4 | -0.016 [-0.107, +0.072] | +0.059 [-0.001, +0.121] | +0.010 [+0.002, +0.021] |

Off its training scale the scene LoRA loses, like SANA's 512 LoRA at 1024. W at K 4 comes close to the scene
model with no scene training at all. Whether K 4 is worth a scene run depends on W at K 2 on the same 74
(`scratchpad/wk2.sh`).

**Prompt following on the deploy model** (`s128_k2_ddo`, bench.py's stored score plus the caption
tags): retrieval R@1 0.922 / R@5 0.992 among the 128 captions, and the draws match their own caption
better than the reals do (cos gap +0.011 [+0.006, +0.016]). The density tag is obeyed and overshot:
"dense intricate detail" prompts (n 13) draw edge share 0.360 against 0.176 for the rest, the reals
0.273 against 0.121. Colour count tracks the real's at rho 0.87, edge share 0.72, but dither only
0.26 and softness 0.26; the draws use more colours (median 46.5 against 34.5) and less dither
(0.0009 against 0.0039, AUC 0.31). Crisp is not the problem; too many colours and too little dither are.
Precision 0.844 sits at the reals' 0.852 and recall 0.674 below their 0.835: draws stay on the
manifold but cover less of it.

The SHIFT 8 arm of the shift gate was OOM-killed twice (13:03, 13:20) inside its first prompt, both
times by its own 48 GB scope (`CONSTRAINT_MEMCG`, 50 GB anon), not by the CPU probe running beside it.
The suspect is `pixcolor.potts` handed an image that is not on a palette, whose (h, w, colours) table
is ~50 GB at 512²; potts now refuses one and logs it, and the rerun says whether that was it. SHIFT 6 ties shift 4 on
SigLIP (0.894 against 0.897, diff -0.003 [-0.041,
+0.036]) and moves pixel to 0.442 (-0.062 [-0.145, +0.011]).

**K 4's control** (`scratchpad/wk2.sh`): W drawn at K 2 on scene74 is pixel 0.667, SigLIP 0.807, KID
0.051; the same W at K 4 is pixel -0.156 [-0.253, -0.058], SigLIP -0.000 [-0.058, +0.055], KID -0.005
[-0.013, +0.003]. K 4 buys the pixel critic and nothing on SigLIP, and its 1,792-token budget holds
28,672 art pixels (169² square), so it cannot draw the > 256 px scenes where the SigLIP gap is. The K 4
scene chain (`scratchpad/k4chain.sh`, ~2.5 h of card) is not booked: the scene K 2 model already
sits at pixel 0.532 on these 74, and the lever it would buy is the one already near chance.

**Crispness across the set** (`probes/crisp.py`, deploy arm `s128_ddo_cfg4.5`, scene128 reals' 95th
percentile as the cut, so reals score 5%): on the 123 prompts that do not ask for softness, 2 draws
are more speckled than that, 0.016 [0.002, 0.058] (median isolated 0.043 against 0.031), and 12 are
softer, 0.098 [0.051, 0.164] (median soft 0.162 against 0.164). The softest eight are flat
silhouettes and emblems on smooth ramps, crisp to the eye; `soft` is high there because the few
neighbour steps they have are gentle. The most speckled eight are the defect worth naming: noisy
grain over sky gradients and backgrounds (a bird on a speckled orange-to-blue sky, a van on grey
noise), where reals would dither or band. Speckle is a background texture problem, not edge blur.
