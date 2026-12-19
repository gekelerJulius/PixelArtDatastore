# The native palette-index model: what was tried, what is running, what is waiting (2026-11-10)

A small model that draws pixel art as it is stored: an **index map** (which colour each pixel is) and a **palette**
(what the colours are), chosen separately. Exact grid and palette by construction, nothing to snap, and small
enough to train in an hour. This page is the overview; each idea's detail is its own file in
[palette-index/](palette-index/). **When one of these is tested, its row changes here in the same edit.**

Why now: Iris's DINO C2ST has sat at 0.88-0.90 through 30 h of DUO/DMD, and what DINO reads is texture busyness
(edge density 0.197 vs 0.130, isolated pixels 0.053 vs 0.031, flat runs 4.2 vs 5.3 px), which no critic gradient
has moved ([the wall](the-wall.md)). A model that commits whole pixels from a palette cannot draw the soft speckle
Iris's finish turns into worms.

**Current status (2026-11-15): [status-2026-11-15.md](palette-index/status-2026-11-15.md)** - the ANY vs raster L2
decision in flight, what is queued, the yardstick and what to check.

## Tried

| what | result | verdict | where |
|---|---|---|---|
| Renderer on a generator's draw (paradigm C, gate 2): 2.7M MaskGIT, CE on reals | pixel 0.719 vs the bar's 0.553; CE taught it to restate its condition | killed as a fixer of draws | [paradigm.md](paradigm.md) gate 2 |
| The same renderer on Iris s25h's finished draws (`scratchpad/render_iris.py`, 2026-11-10) | pixel -0.071 [-0.117, -0.026], SigLIP +0.043 [+0.019, +0.068], DINO 0.888 (unchanged), isolated pixels 0.122 vs reals' 0.031 | not adopted: it re-speckles the texture DINO reads | `scratchpad/iris_palsample/render_iris.log` |
| The palette is the pixel lever | recon from the real's palette 0.526, from k-means of the x0 0.657 | **holds**: choose the palette well | [paradigm.md](paradigm.md) gate 2 |
| Adversarial training of that renderer (straight-through, gate 4) | speckle; best-of-8 ceiling SigLIP -0.008; spread within a condition 0.19 vs 1.40 between | killed: a 40 px conv net with no text has no structure to find | [§ 14km](../measured/pixels-and-sheets/14km-the-renderer-has-no-siglip-headroom-and-a-1024-canvas-keeps-the-detail.md) |
| Masked decoding with few rounds | speckles at 1-4 rounds, ties a flow at 64 | use many rounds | [§ 14jp](../measured/pixels-and-sheets/14jp-the-continuous-flow-orders-a-dither-d1-costs-it.md) |
| A draw rebuilt from real 8x8 patches (M1) | pixel 0.806, SigLIP 0.997: no shared palette, broken 1 px lines | coherence across the image is the job, not local realism | [moonshots.md](moonshots.md) M1 |
| Retrieve a real, then edit it (M3) | the bare retrieved real scores pixel 0.544 / SigLIP 0.538, but 95% are near-copies; Iris editing it: 0.777 | **novelty is part of the bar**: share at cos >= 0.9 near the reals' 0.383 | [moonshots.md](moonshots.md) M3 |
| Palette models: `pal_head` (caption -> 128 slots), `palette_ar` (order-agnostic AR, MoG in Oklab) | palette_ar plateaued at matched distance 0.187, the caption-neighbour's palette is 0.1036; chroma too wide | copying a neighbour beats both | [todo/192](../../todo/192-palette-completion.md) |
| Borrowed palette, colour-subspace neighbour (**oracle**: uses the real's own colour axes) | pixel 0.505, SigLIP 0.489, KID 0.011, DINO 0.597; random donor SigLIP 0.709 | a real index map + a good palette is near parity; the neighbour search is worth 0.22 SigLIP | [borrowed palettes](palette-index/borrowed-palettes.md) |
| KD by MSE onto a teacher's x0 (OPKD) | blurs the student: pixel 0.625 -> 0.978 | distribution losses or data only | [student-duo.md](student-duo.md), todo/190 |
| Student from scratch | R@1 0.48 (Iris ~0.72) | content needs a source | [student-architecture.md](student-architecture.md) |

## Running (2026-11-10)

| gate | question | pass | where |
|---|---|---|---|
| G1 | can the palette be chosen *after* a palette-blind drawing, without the oracle? | **passed 2026-11-10**: map-ranked caption donor DINO 0.578, SigLIP 0.456 (oracle 0.597 / 0.489); pixel 0.583 vs 0.505 | [borrowed palettes](palette-index/borrowed-palettes.md) |
| G2 | can a ~7M masked-index model, 1 h on the 50,920 Iris scenes, draw real texture? | **failed 2026-11-11** on texture: DINO 1.000 every arm, blobs or camouflage. Its "caption ignored" was a bug (captions misaligned in training), so the caption question is open | [index first](palette-index/index-first.md) |
| G4 | does the retrieved real's index map give that model objects without Iris? | **invalid 2026-11-11**: the reference was misaligned in training (the `crops` bug), so the model learned to ignore it. DINO 1.000 every arm; the retrieved real itself reads 0.519. Open again | [semantics without Iris](palette-index/semantics-without-iris.md) |
| G2p | palette **first**: does the model draw better knowing its colours (each token's Oklab as an input token), given the caption donor's palette? | beats G2 drawn first and coloured after (`_cap` / `_val`) on DINO and SigLIP (**held**: builds on G2, which failed) | [index first](palette-index/index-first.md) |
| G2s | G2 fine-tuned by policy gradient on prompt verdicts (frozen SigLIP cos + a live SigLIP critic, refitted each step), CE anchor kept | R@1 / SigLIP up on G2 with DINO and isolated pixels held (**held**: builds on G2, which failed) | [critic training](palette-index/critic-training.md) |
| G3 | layout first, then detail (owner, 2026-11-11, after G2): a 15M transformer draws the 32x32 layout (4x4 mode) from the caption, then G4's net draws detail on it | the caption gap opens on the layout (CE with vs null); detail on the real's own layout (`_lreal`) under Iris's DINO; R@1 above G2 | `scratchpad/g3_layout.py`, `g2_index.py LAYOUT=1` |
| G3 layout (g3a) | does the caption steer a 32x32 layout model trained on crops? | **failed 2026-11-11**: with aligned captions the gap is 0.004 (CE 1.7005 / 1.7044) and the draws are flat fields. Next: whole scenes pooled to a fixed grid, entropy order. Iris's layouts stand in | [layout then detail](palette-index/layout-then-detail.md) |
| G3 gate | is Iris's tell already in its 32x32 layout? (`scratchpad/lay_gate.py`, CPU, 2026-11-11) | **mostly not**: Iris's layout DINO 0.742 against 0.635-0.708 for three sets of other reals' layouts; at full resolution Iris is 0.895 against 0.590-0.637. So the detail stage is the open question and trains first, with an `_liris` arm (detail drawn on Iris's layout) | `scratchpad/g3b/lay_gate.log` |
| G3 detail, first start | the layout fed as appended tokens (G4's path), 30 min | **stopped 2026-11-11**: CE 0.896 with and without the caption, G2's level, so the layout went unused. Restarted with the layout added pixel-aligned at the input (loss 1.49 at step 200 against G2's 2.94) and a random-order, temperature-1 sampler arm (`_rand`) | `logs/pad-job-g3btrain.log` |
| G3 detail (g3b) | does a 7.8M model draw real detail on a given 32x32 layout? | **failed 2026-11-11**: DINO 0.997-1.000 on the real's own layout under every sampler (Iris 0.895). Limiting tokens to the palette's brings the named stats to the floor (0.559) and DINO stays 1.000: the layout is right, thin lines, faces and outlines are missing. The transformer sat at the layout's own resolution | [layout then detail](palette-index/layout-then-detail.md) |
| G3d | the same with the transformer at 1/2 resolution, the palette's tokens as an input, 64 crops, aligned captions | **no better 2026-11-11**: CE 0.6425 / 0.6033 at 30 / 60 min (g3b 0.645 / 0.594). Underfit: 77.5% right at 98% masked where copying the layout is 75.2% | [layout then detail](palette-index/layout-then-detail.md) |
| G3e | is size the lever? 18.5M (wider, deeper), decayed rate | **stopped 2026-11-11** at 30 min: CE 0.6536 against G3d's 0.6425. Tiled draws still speckle (isolated 0.075 vs 0.014) or go flat | [layout then detail](palette-index/layout-then-detail.md) |
| G5 | the detail stage autoregressive, one pixel at a time in raster order (13.4M masked convs, layout given whole), 1 h | **half passed 2026-11-11**: named-stat C2ST 0.484 (chance), so the texture is real; DINO 0.999, objects larger than its 15 px window are garbled | [layout then detail](palette-index/layout-then-detail.md) |
| G6 | coarse to fine (owner): the same net drawing 4 -> 2 -> 1 px, each hop one octave, 1 h | **failed 2026-11-11, G5's result again** (T 0.9: DINO 0.998, named 0.655; objects with parts garbled): CE a cell 0.505 (4 -> 2) and 0.316 (2 -> 1), 0.442 a pixel together against G5's 0.414; T 1.0 DINO 1.000, named 0.441 | [coarse to fine](palette-index/coarse-to-fine.md) |
| G8 | which hop garbles, and that hop as a transformer with a view of everything drawn (19.0M, 1 h) | **failed 2026-11-11.** G6 drawing only 2 -> 1 px from the real's 2 px map keeps the objects (T 0.9: DINO 0.957, named 0.520), so the garbling is in the 4 -> 2 px hop; the transformer hop ends at CE 0.5055 a cell against the conv net's 0.505 and garbles the same objects, so the view of the drawing is not what is missing | [coarse to fine](palette-index/coarse-to-fine.md) |
| G9 | two tokens a block (commonest, second or uniform) and a quadtree that only opens mixed blocks; convs on the parent map, attention over the mixed blocks; 8 -> 1 px in one net, 90 min | **half 2026-11-11.** From the real 2 px map DINO **0.652** (G6 0.957, floor 0.59-0.64); from 4 px 0.985 and garbled as G6, at every temperature down to 0.6, so the hop to 2 px cannot invent objects. Mixed shares match the reals' within 0.01. Finishing Iris's 2 px maps: 0.926 (Iris's speckle is in its 2 px map). No train/held-out gap; G9 big (80.6M): 3% fewer nats, DINO from 4 px 0.987, so not size. G10 (flow-drawn 2 px map) drew no objects in 90 min (FD32 55.7, cap_r1 0.03); 3 h more running with the metric suite | [coarse to fine](palette-index/coarse-to-fine.md) |
| C1 | caption pressure (owner): does a layout model use its condition on whole scenes? Own SigLIP2 image vector (the ceiling), then the caption, 30 min each | **done 2026-11-11**: the condition is worth 0.370 a cell (image vector) / 0.082 (caption) with nothing drawn and zero once 10% shows, so the averaged CE gap is the wrong yardstick; the masked draws are speckle at chance R@1; a real 32x32 layout keeps R@1 0.151 of the image's 0.493 | [caption pressure](palette-index/caption-pressure.md) |
| G7 | the layout stage autoregressive on whole scenes: pooled caption, then per-word prefix, 30 min each | **half passed 2026-11-11**: the draws are real layouts with no speckle, but of another scene: R@1 0.018-0.029 (real layout 0.151), per-word no better; the caption is 0.3% of the NLL. On the image's own vector (`g7_img`) the draws are still another scene (R@1 0.020, cos to the real 0.716 vs chance 0.699): no global condition is followed at this size and budget | [caption pressure](palette-index/caption-pressure.md) |

All of them use the tokens of [tokens](palette-index/tokens.md): absolute lightness band x hue slot. Every drawn-first
arm is also scored coloured by the caption donor (`_cap`) and by the donor re-ranked on the drawn map (`_val`), so
the three palette orders are compared on one model.

## Waiting, with the result that triggers each

| idea | test it when | file |
|---|---|---|
| Palette chosen mid-way, then the drawing refined under it | G2p shows knowing the palette helps, but the drawn map should still steer it | [index first](palette-index/index-first.md) |
| Palette vocabulary: real colours tokenised, picked slot by slot | G1 passed, so not the gap; take it up to close G1's remaining pixel gap (0.583 vs 0.505) once a drawn map is near parity | [palette vocabulary](palette-index/palette-vocabulary.md) |
| A palette model conditioned on the drawn map (palette_complete with the map's statistics) | as above, if the vocabulary's snap gate costs too much | [palette vocabulary](palette-index/palette-vocabulary.md) |
| Iris as an offline layout teacher (coarse index maps of its best-of-n draws, texture from reals) | G2 draws real texture but G4 lacks objects | [semantics without Iris](palette-index/semantics-without-iris.md) |
| REPA to SigLIP2 / DINO features | G2 passes; cheap add-on to any arm | [semantics without Iris](palette-index/semantics-without-iris.md) |
| Recolour families as free supervision (same map, other palettes) | any training run of the index model | [index first](palette-index/index-first.md) |
| A varied critic set (pixel, prompt, crop, SigLIP final + patch, DINO layers) scoring the index model by policy gradient, refitted, one held out | G2 or G4 passes on texture; first the three cheap gates in the file | [critic training](palette-index/critic-training.md) |
| Training and draw speed: sync every ~50 steps, batches in a thread, compile + channels_last + fused AdamW (~2x est.); **not** 2x2 pixel folding (owner: pixel detail) | a model leaves the gates for a longer run | [speed](palette-index/speed.md) |
| Motif tokens (palette-blind 4x4 tiles: top 4,096 cover 76%) | the index model is too slow at scene size | [paradigm.md](paradigm.md) F |
| Artist order (colour merges to a 2-4 colour draft, then splits) | the index model draws texture but not composition | [paradigm.md](paradigm.md) B |

## Rules this line of work has learned

* Check a gate for an oracle before trusting it. The first palette borrow used the real's own colour embedding.
* Report novelty (nearest-pool cos, share >= 0.9) beside every arm that touches retrieval. A lookup table passes the
  bench.
* No per-state MSE to a teacher. Learn from its samples, verdicts or distribution.
* The bench's floor is not 0.5. 128 other reals under the bench reals' palettes read DINO 0.59-0.64 at full
  resolution (`lay_gate.py`). Quote an arm against that band, not against chance.
* Masked decoding needs enough rounds to settle a dither (32+). Read 8 vs 32 every time.
* A masked model that commits many pixels a round draws flat fields (confidence order) or speckle (any honest order).
  Three models, five samplers, tiles and 2.8x the parameters did not move it.
* Sequence fixes texture, not objects. Drawn one pixel at a time the named stats read chance (G5); structure needs
  something that sees the object.
* Matching the named statistics is not matching DINO. g3b matched edge, isolated, run length and lightness range and
  read 1.000: look at a sheet for missing structure.
* A crop bench is valid for DINO and the pixel critic only; SigLIP, R@1 and KID need whole scenes.
* A condition that reads as ignored is a bug until the pairing is checked: print one batch's caption beside its crop.
  Three gates read "caption ignored" off one misaligned line.
* One job on the card beside a trainer. A sampler sweep OOM-killed the layout training (2026-11-11).
* A critic's input gradient is not a training signal here. Verdicts are: best-of-n, policy gradient.
