# Many references, and a vocabulary of artists' patches: the owner's two ideas, gated (2026-10-29)

The owner's response to [moonshots.md](moonshots.md):

* **R. Retrieve a set, not one image.** Take up to 8 nearest training images, or fewer when fewer are close enough
  to the prompt (a threshold decides), and give the model the whole set to draw a *new* image from. The worry: a
  combination can be a sensible mix of the references' concepts, or a blend that no artist would draw (an average
  of SigLIP vectors in no-man's-land). The same input serves a user who hands over a few reference images.
* **T. A vocabulary of image parts.** Learn the patches real artists draw and train a model to combine them. The
  open problem is M1's: patches from different images bring different palettes (greyscale, colour snap, palette
  matching?). Make it hierarchical, n-gram style, so two frequent small patches merge into one reusable bigger
  token and generation gets shorter.

This page reports what each idea had to clear first, what was measured, how each would be built, and a ranking.

## R. Many references

### What the literature says

These are read at abstract level. The PDFs are not in papers/pdf/ yet.

Retrieval as conditioning is an established, strong idea. **RDM** (Blattmann et al., NeurIPS 2022, 2204.11824)
conditions a small diffusion model on the CLIP-space k nearest neighbours of each training image. It reports
retrieval letting a much smaller model compete, and swapping the database moving the model to a new domain without
retraining. KNN-Diffusion and Re-Imagen are the same family. Feeding *pixels* of several references to a DiT in
context is now the standard multi-reference recipe. FLUX Kontext, **UNO** (2504.02160, multi-image in-context on
FLUX's MM-DiT, with a per-reference position offset it calls UnoPE) and OmniGen2 all append reference tokens to the
sequence. Iris already has the position machinery for this: `rope_2d`'s `frame_pairs` / `frame_index` axis rotates
frame 0 by exactly zero, so the target is unchanged and references sit at frames 1..8.

### Gate R0: is there a set, and does combining it make nonsense? (`probes/multiref.py`, CPU, 2 min)

For each of the 128 scene128 prompts, R0 runs plan_prompts' text search over the LoRA's 50,912-row pool. The
target, its dupe_edges neighbours and anything at image cos >= 0.9 to it are banned. The relevance threshold is
the p10 of the text score each prompt's *own* target gets, 0.143. That is what a correct image scores, against a
random pool image's p50 of 0.027 and p99 of 0.115.

| quantity (SigLIP2 image cos unless said) | p50 | [p10, p90] |
|---|---|---|
| references kept per prompt at the threshold | 7.77 of 8 (none kept: 0%, all 8: 94%) | |
| target vs text top-1 (PLAN's single pick) | 0.802 | [0.700, 0.876] |
| target vs best single member of the top 8 (an oracle: it needs the answer) | 0.842 | [0.758, 0.896] |
| target vs mean of top 2 / 4 / 8 | 0.840 / 0.863 / **0.875** | [0.796, 0.923] at 8 |
| pairwise cos inside the set | 0.780 | [0.714, 0.852] |
| mean of the 8: nearest pool image, members banned | 0.916 | [0.887, 0.950] |
| mean of 2 random pool images: nearest pool image | 0.880 | [0.846, 0.917] |
| a real's nearest pool image (novelty.py's natural level) | 0.885 | |

**Reading it.**

* **The set carries information no single pick does.** The 8-mean sits nearer the held-out target than PLAN's pick
  by +0.073 p50. It is also nearer than the best single member chosen *with the answer in hand*, and it beats that
  oracle in 95.3% of prompts. PLAN's text-of-one-pick was already the biggest SigLIP gain on file
  (0.869 -> 0.651). A set holds measurably more of the target than the one pick PLAN reads.
* **Averaging does not leave the manifold. It goes to its centre.** The 8-mean's nearest pool image is *closer*
  (0.916) than a real image's is (0.885). A centroid of a coherent set is the most typical image of that set,
  so the averaging risk is the bland, centred subject (§ "Is composition a prompt problem?" in
  plan-compose-paint.md), not no-man's-land.
* **And nearness to a real image cannot judge a blend.** The mean of two *random* pool images reads 0.880, level
  with a real's 0.885. In a 50k pool every centroid has a close neighbour, so this probe is blind to blend nonsense
  and must not be used as the sensibility check. The random blend and the real are 0.005 apart at p50. That is
  a point gap with no interval, a tenth of the 0.05 band a real effect needs on the bench.

**So the combination is not done in embedding space at all.** The model gets the set and decides per region what
to take, and it is trained only against real targets. A blend is never a training target, so the loss pays for
picking and composing parts, never for averaging them. That turns the owner's worry into the training objective:
on each step the target is one real image, and its references are other real images that each share part of it.

### How R1 is built (`probes/iris_refs.py`, `REFS=k` in the trainer and sampler; gate `scratchpad/r1.sh` queued)

* **Data, self-supervised.** For each training image X, its references are its pool neighbours by image cos,
  with copies excluded: dupe_edges and cos >= 0.9, plan_prompts' LEAK line. If the near-copies stayed, the model
  would learn to copy, and novelty would collapse to the picks' 0.953 share. k is drawn from 0..8 per step. k = 0
  keeps the plain text path alive, which serves prompts with no references above the threshold. The order is
  shuffled so the set has no order. **Combination data is free.** A real scene's neighbours each share part of it
  (one has the castle, another the night palette), and per-phrase retrieval adds this on purpose. Split X's
  caption into noun phrases and retrieve one reference per phrase, so the model sees "knight" and "neon city"
  references composed into one real target.
* **Channel: pixels in context, not SigLIP vectors.** M3 at t 0.5 shows that the tell is how Iris renders. An Iris
  pass from the real scene itself scores SigLIP 0.777 against the bare real's 0.538. A vector reference (IP-Adapter
  or RDM style) carries content, which PLAN's text already does. Pixel references carry what the critics read:
  the palette, cluster shapes, dithering and line weight, as clean tokens the model can attend to at *every*
  denoising step. In SDEdit the real start is noised away. References enter as clean patch tokens through the
  same patch embedder, concatenated to the image stream at RoPE frames 1..k, with the timestep shared. Only the
  first `n_patches` tokens reach the final layer and the pixel blocks. The LoRA trains as now.
* **Token budget.** A 512 px scene at IRIS_K 2 is already 4,096 tokens, and rank 128 OOMs on 2.5% of steps. So
  the set shares `REF_TOKENS` (1,024): each reference at the trainer's K if it fits its share, else at native
  scale, else a native-scale crop. It is never resampled, because taking every d-th pixel turns a checkerboard
  dither flat, and dither is what a pixel reference is for. Training sets come to 678 tokens p50 and 906 p90.
* **First gate leaves out per-phrase sets.** The kNN sets come first. If those do not beat PLAN, phrase-built
  sets will not either.
* **Inference.** Text retrieval over the pool, the same search R0 ran, keeping references above 0.143, at most 8.
  A user's own references use the same input. The bench needs one more ban on top of plan_prompts': the bench's
  own reals never enter the reference pool.
* **Yardstick.** One hour against PLAN 1 h (pixel 0.612 / SigLIP 0.651), drawn at 3 / 6. It passes at SigLIP
  0.05 under PLAN at held pixel *and* a novelty share >= 0.9 within 0.1 of the reals' 0.383. A copy machine
  fails the second test.
* **Main risk.** M3 says Iris's rendering is the tell even when it starts from the answer. References in context
  differ from SDEdit because they stay clean and visible throughout the draw, but if R1 lands near M3, the
  conclusion is that no conditioning fixes the renderer and the card goes to M2's capacity question.

**Odds:** roughly 30% for a clear gain over PLAN; reaching the floor from here, about 10%. This is the best
expected value on the list, because it reuses the deployed LoRA, the bench, the retrieval code and the stored
vectors, and it also delivers the reference-image feature the owner wants.

### Gate R1 result: references in context make it worse (`scratchpad/r1.sh`, 1 h from the deploy LoRA)

The same LoRA, trained 1 h with REFS=8, drawn on the retrieval prompts at 3 / 6, with and without its references
(text retrieval kept 7.77 of 8 per prompt):

| arm | pixel | SigLIP | KID | named | R@1 | dither | novelty >= 0.9 |
|---|---|---|---|---|---|---|---|
| PLAN 1 h (`s128_plan_retr_c3s6`) | | 0.651 | | | | | |
| R1 LoRA, 0 references | 0.585 | 0.663 | 0.010 | 0.843 | 0.828 | 0.311 | 0.414 |
| R1 LoRA, 8 references | 0.620 | **0.730** | 0.014 | 0.891 | 0.781 | 0.284 | 0.367 |
| floor (reals) | 0.43 | 0.475 | | | | | 0.383 |

Paired against PLAN, 8 references are +0.078 [+0.031, +0.125] SigLIP worse. Without them the same LoRA ties PLAN,
at +0.012 [-0.028, +0.052]. The references cost 0.067 SigLIP and 0.035 pixel, and R@1 falls 0.047, so they also
pull the drawing off its prompt. Novelty passes, so the model is not copying.

**Why, most likely: train and test sets differ.** In training a target's references are its nearest *images*
(cos up to the 0.9 ban), which are much closer to it than the text retrieval used at sampling. So the model learned
to lean on the set, and at sampling it leans on references that agree less with the prompt. The hour of training
did not hurt on its own, since 0 references tie PLAN. The repair is cheap: train on `retrieve()`'s text-retrieved
sets instead of `knn()`'s. It is queued behind the rank gate. If it only reaches a tie, R stays as a feature
(user references) and is dropped as a route to the floor, which is M3's verdict again: conditioning does not fix
the renderer.

### Gate R2 result: text-retrieved training sets do not repair it (`scratchpad/r2.sh`)

R1's explanation was the train/test mismatch, so R2 retrained the same hour on `iris_refs.text_sets`. These are
the sampler's own text retrieval, run for every training row, which kept 7.77 of 8 references per row, the same
count as at sampling. It ran with 0 OOM steps.

| arm | pixel | SigLIP | KID | named | R@1 | dither | novelty >= 0.9 |
|---|---|---|---|---|---|---|---|
| R1 LoRA, 8 references | 0.620 | 0.730 | 0.014 | 0.891 | 0.781 | 0.284 | 0.367 |
| R2 LoRA, 8 references | **0.563** | 0.747 | 0.014 | 0.865 | **0.859** | 0.354 | 0.430 |

Paired against PLAN, R2 is pixel -0.058 [-0.108, -0.005], better, and SigLIP +0.095 [+0.049, +0.142], worse.
Against R1 its SigLIP is +0.017 [-0.021, +0.055], a tie. Matching the sets fixed what R1 lost on its prompts:
R@1 is 0.859 against R1's 0.781 and R1-without-references' 0.828. It also bought the best pixel C2ST on file.
SigLIP did not move, so the mismatch explained the prompt-following loss and not the realism loss. Reference
pixels in context push the draw away from SigLIP's real distribution whichever way the set is chosen. Novelty
0.430 is within 0.1 of the reals' 0.383.

**Verdict:** R is dropped as a route to the floor. It stays as a feature (the owner's "draw from these
references"), with R2's recipe, because R2 follows prompts better and reads cleaner per pixel than PLAN.

## T. A vocabulary of artists' patches

### The palette problem has a lossless answer

A token carries no colour. It carries the patch's *structure*: every pixel replaced by the Oklab-lightness rank
of its colour among the patch's own colours. A highlight pattern and the same shape in shadow are one token only
if their light/dark order agrees. Colour comes back through a **binding**: one pointer per distinct colour into
the image's single palette. The palette is global by construction, so M1's palette chaos (669-1,992 colours from
a 7-10-colour source) cannot happen, and decoding is exact. Greyscale throws away hue. A colour snap after the
fact is lossy, and it is gate T1 below. **The hierarchy is a quadtree**, the 2-D form of BPE's merges. An 8x8
block is one token if its pattern is in the 8x8 vocabulary, else each 4x4 quadrant is, else four 2x2 tokens (at
most 75 patterns, so always covered). Visual BPE exists for understanding (2410.02155, ICLR 2025, and 2506.23639)
and works on VQ codes, not on an exact palette. The n-gram idea the owner remembers is most likely DeepSeek's
Engram (2601.07372, January 2026): hashed n-gram embedding tables as a lookup memory beside the transformer. I
found no Qwen version of it.

### Gate T0: does a patch vocabulary cover real scenes? (`probes/vocab_tokens.py`, CPU, 5 min)

Vocabularies are fitted on 1,500 random scenes from the LoRA's cache and scored on 500 others (32.5M px). 28.9%
of 8x8 blocks are one flat colour. Distinct patterns in the fit set: **844,963 of 8x8, 1,224,252 of 4x4**, and
all 75 of 2x2.

| vocab per level | tokens / px | bindings / px | symbols / px | px at 8x8 / 4x4 | busy 8x8 blocks covered |
|---|---|---|---|---|---|
| 4,096 | 0.097 | 0.210 | 0.308 | 0.400 / 0.314 | 0.156 |
| 16,384 | 0.089 | 0.198 | 0.287 | 0.423 / 0.331 | 0.188 |
| 65,536 | 0.083 | 0.189 | **0.272** | 0.433 / 0.350 | **0.203** |

Per-pixel palette indices are 1 symbol per pixel.

**Reading it.**

* **Real artists do not reuse patches. The tail is the art.** Even at 65k entries, 80% of non-flat 8x8 blocks
  are not in the vocabulary, and a 16x larger vocabulary bought 4.7 points. Most of the 8x8 coverage is flat
  areas. A vocabulary of "how artists drew" exists only at 2x2-4x4, which is texture grammar, not concepts.
* **So an exact vocabulary is a compression scheme, about 3.7x** (0.27 symbols per pixel), and bindings are
  two thirds of it. A from-scratch model on it gets about 3.7x shorter sequences. The student's gap is
  100-1000x in compute (moonshots.md, "the student is compute-bound"), so the tokenizer moves the student about
  as far as one more 4 h cycle did.
* **Concept-level reuse needs approximate tokens.** Approximate tokens bring back the global-codebook problem:
  shades 2-4 levels apart merge (learning-pixel-art.md § tokens). The structure-plus-binding split keeps the
  palette exact, but the structure itself would then be quantised, which is where pixel art's one-pixel decisions
  live (M1 lost one-pixel lines to its medoid vote).

### Gate T5: can a token's colours be named by role? (`probes/bind_tokens.py`, CPU, 3 min)

The owner's format: a token is a fixed, colour-free pattern (a 2x2 checkerboard is "A B / B A"; 15 patterns cover
every 2x2 block) and the model chooses a colour for each slot. T0 showed the colour choices are two thirds of the
symbols. Here a colour is coded by role rather than palette index: same as the pixel to its left, a copy of one of
the three pixels above, or its k-th nearest palette colour in Oklab. Measured over T0's 500 eval scenes (32.5M px),
as pooled zero-order entropies:

| code | bits / px |
|---|---|
| absolute palette index (sorted by L) | 7.32 |
| per pixel, relative to the left (rank only) | 2.34 |
| per pixel, relative plus "copied from above" | **1.58** |
| 2x2 pattern + relative bindings | 1.70 |

The colour choices break down as: same as left 0.563, copied from above 0.225, one of the 5 nearest shades 0.068,
and a far jump 0.144. Flat blocks are 0.627 of all blocks and checkerboards 0.026.

**Reading it.**

* **Role-relative colours carry across palettes.** They cost a fifth of the absolute index, and 79% of the choices
  are copies of a pixel already drawn. The model has to *choose* a colour in about 0.05 of pixels
  (0.378 choices/px x 0.144), and those are the content decisions: a new object, an outline against its fill. The
  model makes them by pointing into the palette, which sits in its context as Oklab tokens.
* **Fixed 2x2 patterns do not compress by themselves.** They come in 0.11 bits/px above the per-pixel relative
  code, because a pattern restates what the copy symbols already say. Their value is as the unit a hierarchy
  merges. A big checkerboard is a 2x2 one repeated with every colour "copied", so a merged token's colours cost
  almost nothing. The next measurement is whether merges (BPE over tokens with relative colours) bring the bits
  well under 1.58. If they do not, the generator's alphabet is the per-pixel relative code and a hierarchy is
  only a speed-up.

### Gate T6: does a hierarchy of merged tokens pay? (`probes/bpe_tokens.py`, CPU, 6 min)

T5's 2x2 tokens become one character each: the pattern, plus each new slot's role (same as left, copied from above,
one of the 5 nearest shades, or FAR). A FAR's palette pointer is costed separately at its own entropy, so a token
means the same thing in every palette. BPE (HF `tokenizers`) learns merges along each row of blocks on T0's 1,500 fit
scenes, and is scored on its 500 eval scenes. Scenes over 4,096 colours are skipped because their distance table
does not fit: 66 fit and 18 eval scenes, mostly gradients. That makes these numbers not exactly comparable with
T5's 1.58, which included those 18.

| vocabulary | tokens / px | bits / token | bits / px (incl. FAR pointers) |
|---|---|---|---|
| the 5,959 distinct 2x2 tokens, no merges | 0.250 | 3.72 | 1.222 |
| 16,384 | 0.064 | 11.77 | 1.042 |
| 65,536 | **0.055** | 13.26 | **1.026** |

FAR pointers are 0.040 per px at 7.36 bits each, 0.293 bits/px, and no merge removes them.

**Reading it.**

* **Merges pay in sequence length, not much in bits.** 64k merged tokens are one per 18 px, 4.5x fewer than 2x2
  tokens. With the pointers that is 0.095 symbols/px, against T0's exact vocabulary at 0.27 and pixels at 1. A
  128x128 scene is about 900 tokens plus 650 pointers. Bits fall only 16%, because the merges mostly restate
  "copy" runs that were already cheap.
* **The format works as a generator's alphabet.** It is palette-free, every patch is reusable, and it is exact:
  decoding with the image's palette rebuilds every pixel. The open decision is now the pointer, 0.04/px. That is
  where the content lives and where a model has to understand a palette.
* The merges are along rows only, so a 2-D merge (vertical pairs too) can only lower these numbers.

**And the pointer, given a layout (same run).** A token renderer driven by an Iris draft has to name the 0.04/px
FAR colours. Ranked by distance to a 1/4-scale layout (each 4x4 cell's Oklab mean), the right colour is the nearest
0.059 of the time, in the top 5 0.192, and in the top 10 0.344, at an entropy of 5.23 bits against 7.36 without the
layout. The layout pays for two bits and leaves five. FAR pixels are the one-pixel decisions, such as an outline
against its fill or a highlight, and a 4x4 mean averages them out. So the pointer has to come from the model's
understanding of the palette's roles, not from the draft. That is a learned head, and only a trained renderer can
measure it. This mean is the crudest reader, so it is a ceiling on the difficulty, not an estimate of it.

### Gate T7: a token renderer (`probes/token_render.py`, queued behind the rank gate, `scratchpad/t7.sh`)

The owner's format as a model. Each 2x2 block is one of the 15 fixed patterns plus one pointer per slot. A slot's
colour logits are its query dotted with the palette tokens (Oklab plus use share), so the model never sees an
index, and a colour's role must come from the colour itself. A diffusers UNet over the block grid (64.5M,
cross-attending to the palette) decodes by MaskGIT in 12 steps, conditioned on the 1/4-scale layout. It trains
1 h on 128 px crops of the LoRA's cached scenes with at most 256 colours (18% have more), with the bench and its
dupe_edges left out, using rotations and a flip. The output is exact palette, exact grid and real 2x2 patterns, by
construction.

Two arms, each scored on the bench:

* **reals:** each bench real redrawn from its own layout and palette. This asks whether the renderer can draw like
  an artist. The pass line is T's 0.8 SigLIP, and anywhere near the floor (0.475) means rendering is solved given
  a layout.
* **deploy:** each deploy draft (`s128_ddo_cfg4.5`, 0.558 / 0.869) reduced to its layout and palette and redrawn.
  This is the real test, Iris composing and the tokens rendering. It passes if it reads under 0.869 SigLIP at held
  R@1, which would make this the output stage that M3 says Iris lacks.

**Result: T7 fails both arms** (`scratchpad/token_render/`, step 5,082, val loss 2.877 -> 2.807 between 30 and
60 min):

| arm | pixel | SigLIP | KID | named | R@1 | dither |
|---|---|---|---|---|---|---|
| reals redrawn from their own layout | 0.675 | 0.972 | 0.130 | 0.849 | 0.773 | 0.398 |
| deploy drafts redrawn | 0.661 | 0.987 | 0.083 | 0.956 | 0.867 | 0.036 |
| deploy, as drawn | 0.558 | 0.869 | | | 0.930 | |
| floor (the reals as they are) | 0.43 | 0.475 | | | | 0.383 |

By eye the cause is the 1/4 layout. A 4x4 cell does not say where its edge falls, so outlines fray block by block
and flat regions fill with speckle instead of a fill or an ordered dither. Deploy's soft layouts get almost none
(0.036). The bottleneck was there only because the renderer trained on reals, where full-resolution input is the
answer. The owner's question (2026-10-29) was why it never sees the draft's pixels, and why it trains on reals'
layouts rather than on Iris's. The fix proposed was SDEdit pairs: Iris denoises a noised real on that real's
caption and palette, which gives a draft aligned to the real. **That design was already run twice, and neither
run moved SigLIP.** pix_render v2 (§ 14jx) used Iris x0 paired with the real it was noised from: pixel 0.689 ->
0.634, SigLIP 0.844 -> 0.838. Paradigm gate 2 used SANA pairs: even its in-distribution ceiling (reals -> x0 at
t 0.3 -> renderer with the real palette) read **0.929**, worse than deploy's 0.869 as drawn. A CE renderer
conditioned on a draft restates it, and pix_adv's critic-picked best of 8 draws moved SigLIP 0.008 (§ 14km).

The prediction, then, is that a renderer of any body (patches T1-T4, tokens T7, indices pix_render) cannot add
the detail the draft lacks. But both earlier pair runs drew per-pixel indices. Neither had the token body, and
that was what made T8 new, as the owner pointed out. So T8 runs after the rank gate (`scratchpad/t8.sh`). The pairs
are 1,500 training scenes (bench, near-dupes and the LoRA's eval set out; sides 128-384; <= 256 colours;
`token_render.py PREP=1`). Deploy Iris redraws each from the real noised to t 0.7, under its style-lined caption
and fixed to the real's palette (`iris_palsample.py ARMS=given GIVEN=real`). The renderer reads the draft's 2x2
blocks in place of the 4x4 mean, trains 1 h, and draws the deploy arm. T8 passes if it beats deploy as drawn
(0.869), and it says something new about tokens if it beats pix_render v2's 0.838.

**T8 fails** (2026-10-30). It trained 1 h (5,089 steps, val loss 3.07 -> 2.80 nats a block) on 1,500 pairs and drew
deploy's 128 (`scratchpad/t8/run*/deploy`, 0.46 s each):

| arm | pixel | SigLIP | KID | named | recall | precision | R@1 | dither |
|---|---|---|---|---|---|---|---|---|
| deploy as drawn (`s128_ddo_cfg4.5`) | 0.558 | 0.869 | | | | | 0.930 | |
| T8, TEMP 1.0 | 0.600 | 0.991 | 0.085 | 0.923 | 0.465 | 0.711 | 0.883 | 0.117 |
| T8, TEMP 0.3 | 0.737 | 0.975 | 0.059 | 0.877 | 0.542 | 0.789 | 0.914 | 0.140 |

By eye, layout and palette survive, but every surface turns to speckle: faces dissolve, and a galaxy's banded clouds
become noise. That is what the loss asks for. At t 0.7 the draft fixes where things are, not which texture the
real chose, so 2.8 nats a block is the real's detail, unpredictable from its draft. A per-block categorical fits
that as a spread over fills, and sampling it draws them independently. A colder temperature picks each block's
mode, which is worse on pixel and no better on SigLIP. So the token body does not change the pair result: a
renderer trained to the real on a draft that does not determine it draws the spread, not a real. **This closes
T: every output-stage renderer (patches, tokens on a layout, tokens on a draft, indices) is measured worse than
the draft as drawn.**

### Gate T1: is a shared palette the whole of M1's tell? (`probes/patch_real.py SNAP=1`, CPU, `scratchpad/patch_snap/`)

M1's rebuild with every pixel snapped to the source image's own colours after each round
(`scratchpad/patchsnap.sh`), against M1's unsnapped rebuild:

| arm | pixel | SigLIP | KID | named | R@1 | dither |
|---|---|---|---|---|---|---|
| reals rebuilt, M1 (no snap) | 0.803 | 0.991 | 0.161 | 0.968 | 0.766 | 0.453 |
| reals rebuilt, snapped to own palette | 0.772 | 0.979 | 0.124 | 0.762 | 0.758 | 0.447 |
| deploy rebuilt, snapped | 0.721 | 0.993 | 0.090 | 0.869 | 0.898 | 0.287 |
| floor (the reals as they are) | 0.43 | 0.475 | | | | |

**T1 kills the patch renderer as M1 joined it.** Giving every rebuilt real its own exact palette moved SigLIP by 0.012, from
0.991 to 0.979, and pixel by 0.031. Both critics still separate it almost perfectly, half a scale above the
floor. The palette was a small part of M1's tell. Seams between patches drawn by different artists and broken
one-pixel strokes are the rest, and no vocabulary of real patches avoids them, because T0 shows that 80% of busy
blocks have no match to copy. T and M1 close together, as the gate said they would. Real patches are not a
usable output stage for R1 either: a renderer that turns a perfect real image into 0.98 cannot finish a draw.

**Odds (before T2):** under 10% as a generator paradigm on this card. The structure-plus-binding representation is still the
right output format for any native model, because it gives exact palette, grid and lossless decoding. A hashed
n-gram memory (Engram-style) over 2x2-4x4 structure patterns is a cheap add-on to the student's input, not a
paradigm.

### Seams are the open problem, and T1 tested only the crudest join (owner, 2026-10-29: do not rule T out yet)

T1's join had no term for agreeing with a neighbour: every pixel took the medoid of the four windows covering it,
so a stroke could switch artist mid-pixel-run. Texture synthesis has spent twenty years on exactly this seam, and
four answers are cheap to try in order, each on the same ceiling test (reals rebuilt must read near the floor, or
no generator built on the renderer can):

1. **Image quilting, gate T2 (`probes/patch_real.py QUILT=1 SNAP=1`, `scratchpad/quilt.sh`, CPU).** Efros &
   Freeman 2001. Blocks of 8 at stride 6, each picked from its 32 nearest real patches for matching the target
   *plus* matching what is already placed in the 2-px overlap. The join is the minimum-error path through the
   overlap, so every pixel comes whole from one patch and strokes cross a seam where two artists agree. The only
   change from T1 is the join. `tests/test_probe_patch_real.py` checks an image whose windows are all in the bank
   rebuilds exactly.
2. **Match structure, bind colour.** T1's bank matches in Oklab, so a patch must be drawn in the target's colours
   to be near it, and T0 says 80% of busy blocks have no such match. Matching T0's palette-free structure and
   recolouring each pick through the target's own binding makes the bank colour-blind, which makes it far larger
   for the same 1,500 scenes, and the overlap term then compares palette indices exactly.
3. **A learned seam healer.** Training pairs are free: every real rebuilt from other scenes' patches, against the
   real. A small conv net predicts each pixel near a seam as an index into the image's own palette (exact palette
   by construction) and leaves the rest alone. This is VQ's lesson (the decoder, not the codebook, makes seams
   disappear) with the decoder confined to the seam band, so it cannot become a texture generator of its own.
   M3 is the warning: Iris as the healer brought Iris's rendering back, so the healer is trained on reals only.
4. **Exact-overlap constraints (WFC's overlapping model).** Only patches whose overlap agrees pixel-for-pixel with
   the placed neighbours. Seamless by construction, but it needs backtracking and a bank dense enough to always
   have an agreeing patch, which (2) is the way to.

**T2 result: quilting fixes the seams and not the tell.** Reals rebuilt read pixel **0.754** / SigLIP **0.976**
(KID 0.114, R@1 0.789, dither 0.528) against T1's 0.772 / 0.979, from a 5.85M-patch bank. By eye the joins are
gone and strokes cross block borders cleanly. What is left is content the bank cannot supply: dithered feathers
and patterned surfaces turn to blotches, and outlines gain stray pixels. The median rebuilt real differs from
its source in 35% of pixels (p10 14%, p90 84%). That is the second reading below, so structure matching (T3,
`STRUCT=1`: Oklab patterns with each patch's mean removed, moved to the target's mean and snapped to its palette)
is the next arm.

**T3 result: structure matching is the first arm that moves.** Same bank, same quilting, patches matched on
mean-free Oklab: reals rebuilt read pixel **0.667** / SigLIP **0.854** (KID 0.041, R@1 0.844, dither 0.758),
down 12 points of SigLIP from T2. The median rebuilt real now differs from its source in 23% of pixels
(p10 9%, p90 71%), and by eye the dither on a pigeon's feathers survives where T2 blotched it. Still above
0.8, so coverage is the lever: the next arm is a 4x bank (6,000 scenes, ~23M patches, `BANK_N=6000`).

**Bank size result: coverage buys SigLIP slowly and costs pixel.** `BANK_N=6000` (23.2M patches, otherwise T3):
reals rebuilt read pixel **0.703** / SigLIP **0.819** (KID 0.034, R@1 0.875, dither 0.784). Four times the bank
bought 3.5 points of SigLIP, and the pixel critic went the wrong way by 3.6, so closing to 0.8 by bank size alone
would take tens of thousands of scenes per halving and is not the road. It confirms T0's reading: the 8x8 tail
is mostly unique, so a bigger 8x8 bank finds near-misses, not matches. Smaller tokens where 8x8 fails is gate T4.

**Gate T4: hierarchical tokens (owner, 2026-10-29) - `FINE=f`, `scratchpad/t4.sh`.** The 8x8 quilt as T3, then
the worst-matching share f of 4x4 cells re-quilted from a 4x4 bank of the same scenes (stride 3, 1-px overlap),
with the kept 8x8 pixels as the overlap the new pieces must agree with. f is the split cost: at f=1 a rebuilt
real is close to a copy and stops saying the output is made of real strokes, so each arm is also run on
*deploy's* draws, which is the test that matters for T as an output stage (deploy reads 0.869 / 0.558 as drawn,
and T1's snapped rebuild of it 0.993). Arms: f=0.3 reals and deploy, f=0 deploy (T3's baseline), f=1 reals.
The step after it is ramp-relative tokens: a patch as offsets along a palette ramp rather than mean-free Oklab,
so a token transfers between palettes with the hue shift an artist would use.

**T4 result: the 4x4 level helps the quilt and does not rescue T as an output stage** (`scratchpad/patch_fine30`,
`scratchpad/patch_struct`, same 1,500-scene banks, bench reals excluded by id):

| arm | pixel | SigLIP | KID | named | R@1 | dither |
|---|---|---|---|---|---|---|
| deploy, as drawn | 0.558 | 0.869 | | | 0.930 | |
| deploy rebuilt, 8x8 only (f=0, T3's recipe) | 0.690 | 0.970 | 0.057 | 0.866 | 0.573 | 0.191 |
| deploy rebuilt, f=0.3 | **0.531** | 0.906 | 0.039 | 0.846 | 0.668 | 0.197 |
| bench reals rebuilt, f=0.3 | 0.459 | 0.271 | 0.005 | 0.554 | 0.795 | 0.901 |

The 4x4 pass takes 6.4 points of SigLIP and 16 of pixel off the 8x8 quilt of deploy's draws, but the result still
reads 3.7 points more fake to SigLIP than the draws themselves, at a lower R@1 (0.668 against 0.930): retrieval
trades prompt adherence for a pixel critic gain of 2.7 points. The reals arm is not a result. SigLIP 0.271 is below
the 0.475 floor, which no rebuild can earn honestly; the median rebuilt real differs from its source in **11.6%** of
pixels (p10 2.8%, p90 60%, against T3's 23%), so at f=0.3 the 4x4 bank, matched to the target's own pixels, already
returns a near-copy, and near-twins split across the critic's folds score below chance. f=1 was stopped unrun for
the same reason. **Reading:** a retrieval renderer can only be judged on draws it did not see the answer to, and on
those it loses SigLIP at every level tried (T1 0.993, T3 0.970, T4 0.906). The token line continues as a learned
renderer (T7), which has to invent blocks rather than look them up.

The yardstick for each is T1's own: reals rebuilt under their own palette, SigLIP and pixel critics, against
T1's 0.979 / 0.772 and the floor 0.475 / 0.43. A step from 0.979 to below 0.8 means seams were most of the tell
and T goes back into the queue as an output stage for R1. A step of a few points means the tell is the missing
80% of busy blocks, and (2) is the next gate, not (3).

## The queue

1. **R1, many references in context**, after the rank gate frees the card. It goes first because R0 shows the set
   carries more of the target than any single pick, and the build reuses everything.
2. **T, seams and token size (CPU, running beside R1)**: quilting (T2) fixed the seams, structure matching (T3)
   took reals rebuilt to 0.854 and a 4x bank to 0.819; T4 (8x8 with 4x4 fallback) rebuilds deploy at 0.531 / 0.906,
   worse on SigLIP than the draws (0.869), so retrieval is closed as an output stage. T7 (learned token renderer) fails
   too: reals redrawn 0.972, deploy redrawn 0.987. With pix_render v2 and gate 2 that closes conditional renderers.
3. **M2's cloud full fine-tune**, if the rank gate says capacity binds. It needs the owner's OK to spend.
4. **T as a generator (owner, 2026-10-29: "an LLM over image patches").** A from-scratch model over patch tokens
   is VQGAN+GPT / MaskGIT, and T0 says what the tokens buy it: sequences about 3.7x shorter, and a palette, grid
   and dither that are exact by construction because the output is discrete. They do not buy composition, which
   is where the student's 100-1000x compute gap lies. So the token model should draw, not compose: **Iris lays
   out, a discrete token model renders**. It is a MaskGIT over ramp-relative 4x4 tokens plus the palette,
   conditioned on a coarse layout (a downscaled real image in training, Iris's draft at sampling). This is local
   work, which a small model learns on one card, unlike T's retrieval, which cannot invent a block that is
   missing from the bank. Its gate needs no Iris: draw reals back from their own layout at 1/4 scale, and score
   the drawings against the 0.8 SigLIP line and the pixel line. It is built after T4 and ramp tokens, which
   define the vocabulary it predicts.
