# T. A vocabulary of artists' patches

previous: [R. Many references](01-r-many-references.md) · part of [Many references, and a vocabulary of artists'
patches: the owner's two ideas, gated (2026-10-29)](../multiref-and-tokens.md) · next: [The queue](03-the-queue.md)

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

**T1 kills the patch renderer as M1 joined it.** Giving every rebuilt real its own exact palette moved SigLIP by 0.012,
from
0.991 to 0.979, and pixel by 0.031. Both critics still separate it almost perfectly, half a scale above the
floor. The palette was a small part of M1's tell. Seams between patches drawn by different artists and broken
one-pixel strokes are the rest, and no vocabulary of real patches avoids them, because T0 shows that 80% of busy
blocks have no match to copy. T and M1 close together, as the gate said they would. Real patches are not a
usable output stage for R1 either: a renderer that turns a perfect real image into 0.98 cannot finish a draw.

**Odds (before T2):** under 10% as a generator paradigm on this card. The structure-plus-binding representation is still
the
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
