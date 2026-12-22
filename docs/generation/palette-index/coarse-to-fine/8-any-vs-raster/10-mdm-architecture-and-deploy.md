# The MDM, part by part, and what it needs at deploy (2026-11-18, night)

previous: [A pixel model that sees four sides](09-four-sided-pixels.md) · [index](../8-any-vs-raster.md)
next: [Why the MDM stalls](11-stall-diagnosis.md)

`Net` in `probes/palette/mdm.py`, 15.9M parameters, 0.2 s a step at batch 32. Weak points and fixes in the order to
test them are in part 09; this part says what each block is for and what could replace it.

| part | what it is | why | weakness | alternatives |
|---|---|---|---|---|
| Data | 64x64 palette-index windows, a palette of up to 64 Oklab colours, a DINO plan code per 4x4 block | predict a pixel from all four sides, not top-left only | the palette is the real one | generate the palette; larger windows when gating up |
| Stem | conv + 3 dilated convs, width 96, reach about 5 px | one-pixel outlines and dither need full resolution | thin; a known pixel is only its Oklab, not an identity | W 192, more convs, palette-index embedding |
| Trunk | 2x2 patches, D 384, learned positions, 8 pre-norm blocks, 6 heads, full attention over 1024 tokens | global layout (sky above, object here) decides the early steps | absolute positions do not carry to 128/256 px; depth may be small | rotary or relative positions, a hierarchical trunk, deeper |
| Plan | 1024-code DINO index per 4x4 block, embedded and added per patch, dropped 10% | the plan carries the semantics; compares with the raster oracle arm | the real plan is oracle; noplan path gets 10% of batches | dropout 30%, cross-attention or FiLM, a plan prior |
| Decode | transposed conv, skip to the stem, 4 dilated convs (1, 2, 4, 1), reach about 8 px | joins global context to the local pattern | the last place neighbours interact, at W 96 | W 192, windowed local attention |
| Head | each allowed colour scored from its Oklab and 8 neighbour-equality flags, by an MLP on a sum | works for any palette; "continue the neighbour" is easy | one hidden layer of interaction; equality only at radius 1 | wider head, dot-product score, attention to 5x5 neighbours, radius-2 flags |
| Loss | per window rate r ~ U(0,1), CE on hidden pixels, subsampled to 8192 | the MaskGIT / MDLM objective | late (nearly complete) states get few pixels; hides are iid | weight by 1/rate, structured masks |
| Draw | 256 steps, random rank, linear commit share, T 1, no revision | few spread pixels a step (rule 11) | an early error stays | confidence order, low T early, T 0.7, 512 steps, ReMDM |
| Optimiser | AdamW 3e-4, constant LR, EMA 0.999, bf16, clip 1 | settled | 4 h is about 2.3M windows, under one pass of the pool | train longer |

## What the draw uses at deploy, and what it takes from the real image

Evaluation draws three things from the real image. Each must be supplied some other way at deploy:

1. **The palette** (`ball`, the colours the real window uses). It restricts the head's candidates and gives their
   Oklab values. The model never chooses a colour. At deploy a palette comes from a palette sampler (the raster chain
   has one, and the dyno-conditioned palette work).
2. **The shape** (`ins`, which pixels are inside the scene). At deploy this is the requested canvas size, and a
   rectangle for a scene, so it is free.
3. **The plan** (`bpl`, the DINO codes of the real image). The plan arm uses the real one, so it is an oracle. The
   noplan arm drops it, and is the arm that a deploy without a plan looks like. A deploy with a plan takes it from a
   plan prior, as the raster chain's prior arm does, or from a caption.

So the plan arm's FD says how well the pixel stage does given a perfect plan and palette. The noplan arm still has
the real palette and shape. A full deploy number needs the palette sampler and the plan prior in front of it, and the
two stages' errors add. That end-to-end arm has not been run.

Nothing else comes from the real image: draws start all hidden, and the net sees no real pixel.

## Options if FD stalls (owner agreed 2026-11-18)

The random-order mask ignores how pixel art is made: silhouette, flat regions, outlines, then shading and dither. In
order of cost, all on the same net unless noted:

1. **Colour-rank masking.** Reveal the window's big flat colours first, then rarer ones, then outlines and dither.
   Only the training mask and the draw order change. Train on that mask distribution, or it repeats confidence
   order's train/draw mismatch (weak point 2 in part 09).
2. **Edge-then-colour hierarchy.** First whether a pixel is an edge, then its colour. Speckle is an edge-decision
   error, and this isolates it.
3. **Subject mask as a coarse stage or an input channel.** `pad/objects.py` has the top-level subject mask: the file's
   alpha on 3.0M images, `bg.student` on 2.6M more. It is a silhouette stage (mask first, pixels inside it), and the
   mask is already a stored label. Limits: it was built for sprites, scenes mostly have no fg/bg (a painted backdrop is
   content, `pad/bg.py`), and a student mask has seams. Test it on the scene subset first, with the mask as plan
   input, before any silhouette-first draw.
   **Recolour families are a second segmentation source** (owner). `pad/variants.py` finds them exactly: a palette
   map carries A onto B. Pixels whose colour changed between two members are a material region (the shirt, not the
   skin), and a family's identical index image is structure with the palette removed. It carries information only
   for a *partial* recolour; a whole-palette hue shift changes every pixel. Unmeasured: the share of families that
   are partial, and whether those regions are semantic parts. Measure that before using them.
4. **Revisable commits** (ReMDM, Gibbs). Gibbs alone failed the control in exit 3, so a complement only.

Lower: a VQ tile latent (not cheap, leaves palette indices) and a region/vector-first model (needs a segmentation the
corpus lacks beyond the subject mask).
