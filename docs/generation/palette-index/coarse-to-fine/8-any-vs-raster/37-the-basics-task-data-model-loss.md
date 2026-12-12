# The basics: task, data, model and loss, from deploy back (2026-12-10)

previous: [the design](36-one-model-end-to-end.md) · next: [one3's draws](38-one3-draws-and-its-start.md) ·
[index](../8-any-vs-raster.md)

The owner asked for a check of the basics before the one model grows: what the data is, whether the net and the
loss fit it, and what deploy needs when there is no real image and everything comes from the prompt. This part
replaces part 36's data, token and loss sections where they differ; its gates and reasons stand. The numbers are
from [`probes/palette/data_look.py`](../../../../../probes/palette/data_look.py) (4,000 training windows,
20,000 rows, the 256 bench reals), and the sheets were looked at per row kind.

## What the data is

s64b, the set every stage of the chain and G1 train on, holds 2.61M rows:

| rows | share | size (median) | captioned | what a training window is |
|---|---|---|---|---|
| scenes (s64 v1, the bench's kind) | 3.6% | 48 x 48 | 100% | the whole image, top left on the 64 canvas |
| whole images <= 64 px | 20.2% | 48 x 48 | 12% | the whole image |
| images with a short side of 32-127 | 76.2% | 100 x 100 | 12% | a random 64 px crop of it |

Four findings, each one a gap between what the model sees and what deploy asks of it:

1. **Three windows in four are crops.** A crop of a 100 px sprite is a cut-off face or half a body (the kind-2
   sheet), and its caption, where there is one, describes the whole image. Yet 91.4% of the rows fit whole on a
   128 px canvas (99.3% on 256). The bench, small whole scenes, is 3.6% of what the model trains on.
2. **Transparency is faked as a key colour.** `pad.gen.data.composite` puts a transparent image on whichever of 8
   saturated key colours (magenta, green, cyan, ...) is farthest from its palette. That is 42.7% of the non-scene
   rows, and the key colour covers 0.67 of their pixels: about a quarter of all training pixels are a colour
   chosen to be unlike the image. The palette spends a slot on it, the pixel loss spends most of a sprite's
   pixels on it, and a sprite drawn at deploy comes out on a neon background.
3. **The text is missing where it counts.** At deploy the prompt is the only content input, yet 12% of the
   non-scene rows have a caption. SigLIP2 image vectors are stored for 23.6% of the rows (98.4% of those <= 64 px,
   none of the larger ones); the store holds one for every image (`dupes.vectors`).
4. **The colours are near exact, but held in a lossy frame.** The tokeniser (`pad.gen.tokens`) gives 16 lightness
   bands x 4 hue slots and merges a band's fifth hue. On the bench reals 98.8% round-trip with no merge and no
   pixel moves; 43% of training windows use a band's fourth slot, so merges happen off the bench. A map uses 15
   tokens at the median (p90 42), and 0.35% reach the cap of 64. Part 36 planned 1,024 Oklab codes for a drawn
   palette, which merge two used colours in 39% of real palettes (part 20).

The plan has a cost of its own: `edgecol.data.Planner` runs DINOv3 on every training batch, on the composited
image, key colour and all.

## The task, from deploy back

Deploy has a prompt and nothing else. So the task is: **prompt (+ size, + taste) to a whole pixel-art image at
native resolution, at most 128 x 128, with an exact palette of up to 64 colours and binary transparency.** Every
input the model reads in training must exist at deploy or be drawn by the model itself:

| input | in training | at deploy |
|---|---|---|
| size (h, w) | the image's | the user's choice |
| text | the image's SigLIP2 vector (noised); its caption's text vector where it has one | the prompt's text vector |
| taste | the image's score (dropped 10%) | a high score |
| palette, plan, pixels | real, a masked share of each | drawn by the model, in that order |

Bigger scenes come later and from the same model. A masked model inpaints for free, so a 256 px scene is drawn as
overlapping 128 px windows, each with its place (as `geo` gives the prior now) and the pixels its neighbours
already drew as known tokens. No second model.

## The representation

- **Palette**: the image's exact colours, sorted by pixel count (slot 0 is the commonest, usually the
  background), each colour three tokens R, G, B of 256 values; unused slots read "none". Exact (rule 66), no
  codebook and no merge; the sort makes the slot order mean something, so a slot index is a fair input.
- **Pixels**: a pointer to a palette slot, or **clear** (transparent), or pad outside the size. Clear replaces
  the key colour: a sprite's silhouette becomes a shape the model draws, and deploy outputs RGBA.
  An opaque image's stand-in for transparency is clear too: `pad.bg.detect`'s border-connected flat fill when the
  image is not a scene (`images.scene_p` < 0.5), and a baked-in checker always. On the owner's 110 judged
  flat-fill cards (§ 14fg, dealt to oversample hard cases) the 0.5 cut keeps 20 of the 25 scenes and gives up 5
  of the 55 true fills; no cut fixes the rest, which are mask errors (a figure drawn in the fill's colour, frames,
  dither). In the 1,000-image sample 23% of images had a fill made clear and 8% kept a flat fill as a scene, so
  72% of rows have clear pixels; read by eye, about 6 of 48 converted images lost content (dark scene backdrops,
  a dark figure on its own colour). A foreground model ANDed in (BiRefNet_lite, about 80 images a second) is the
  fix if those leaks show in draws.
- **Plan**: one DINOv3 code a 4 x 4 block (32 x 32 at 128 px), computed once at build time on the image over mid
  grey, and "clear" where a block is mostly transparent. A block is one token of the global level, so plan and
  patch are the same position.

## The model

Part 36's hourglass, one level taller: convs at 128 x 128 (width 64) and 64 x 64 (width 128), then one transformer
over 1,024 block tokens (each carrying its plan code), the 64 palette slots and the condition tokens (text, taste,
size), and back up with skips. The transformer sees the same 1,024 tokens it sees now, so a 128 px image costs
about one more conv level, not 4x. Heads: the pixel pointer (scored against the slot outputs plus one learned
"clear" key), the plan code on each block token, R, G and B on each slot token.

## The loss and the order

One masked discrete diffusion over all three groups. Each training image draws one time t (skewed to mostly
hidden, as A's rp 3), and each group hides its own share of it: pixels t, plan t^2, palette t^3, so for any t the
coarse groups are more revealed. The sampler walks t from 1 to 0 on the same curves, so the order it draws in is
the order it trained on (rule 76), and every other order stays in reach. The loss is each group's mean
cross-entropy over its hidden tokens, the groups weighted alike, so the 64 slots are not drowned by 16,384
pixels. The links head stays as a small auxiliary until G1 shows whether it pays in a model that already
predicts the pixels.

Text: the SigLIP2 image vector of the whole image (normalised, with Gaussian noise so the model cannot read the
exact image from it: LAFITE's language-free training), or, half the time on a captioned row, its caption's
text vector, so the model sees both sides of the modality gap. Dropped 10% for guidance; the plan dropped as a
group 10% for plan guidance.

Sampler: the guidance the chain found (caption about 2, plan about 1.5 at every step: apcfg1 showed early-only
guidance costs texture), a temperature a group, revise.

## What this changes, and what it keeps

| | part 36 | now |
|---|---|---|
| training unit | 64 px windows, 76% crops | whole images <= 128 px; 128 px windows of larger scenes |
| background | key colour | a clear token; RGBA out |
| palette | NK 1,024 Oklab codes | exact R, G, B tokens, sorted by count |
| text | caption vector, 12% of rows | SigLIP2 image vector on every row, caption text where there is one |
| plan | DINOv3 per batch on the card | precomputed, alpha-aware |
| order | per-group mask rates | one t, a curve a group |

Kept: the pointer head, the hourglass, masked any-order training, guidance by dropout, revise, the judges.

## Gates, revised

- **G0, data v3**: every gated lossless live image <= 128 px whole, plus up to 4 windows of 128 px from each larger
  scene, with exact palette, index map with clear, plan codes, the store's SigLIP2 vector, caption text vectors
  and taste. A new bench of 256 held whole images across the row kinds, with captions. Passes when the reals
  round-trip exactly (rule 66). Building since 2026-12-10 (`probes/palette/one_data.py`). Its 1,000-image sample:
  5.31M source images (2.54M whole, 2.77M larger), about 10.1M rows and 9.7 GB, 2 h on 12 cores; 54% of images
  have transparency. Over 64 colours: 16% of whole images and 23% of windows. The tail is not limited-palette
  art (10.7% of crops have over 256 colours, p99 5,690), and a cap of 128 would keep 6 points more, so the cap
  stays 64 and the drops are counted. Raising it costs 192 palette tokens per 64 slots.
  Built 2026-12-10 in 43 min: 10.60M rows from 5.31M images, 10.3 GB, a SigLIP2 vector on every row; dropped
  403k whole images and 2.12M windows over 64 colours and 493k all-clear crops. **G0 passes**: 400 / 400 random
  rows decode back to their source exactly on every opaque pixel, 22.5% of them with a stand-in fill made clear
  (`probes/palette/v3_roundtrip.py`).
- **G1 (running)** stays: the current net on s64b with palette and plan given is the check that the pointer
  hourglass learns at A's rate. Its answer carries to v3 unchanged.
- **G2-small**: the 128 px model at about 40M on v3 for 6 card-hours, read caption-only (the deploy read) and with
  palette and plan given (the diagnosis), against the chain on the bench it shares (64 px scenes) and on the new
  bench. If it is on the chain's curve, G2 scales it.

## Risks

- **The image vector leaks.** Conditioned on its own image's vector, the model may learn detail a prompt never
  gives. The noise level is the knob, and the caption-only read on the new bench is the judge, not the clamped one.
- **Exact colours as three tokens.** R, G and B are drawn as separate tokens and could land on an off colour
  early in a draw; the palette is drawn first and coarse-to-fine, so the model sees its own channels as it goes.
  The colour judge (stat_gap, colour AUC) reads it.
- **Whole images make the canvas sparse.** A 48 px sprite fills 14% of a 128 canvas. Pad costs compute, not loss.
  If the card time binds, bucket by size.

## Built so far (2026-12-10)

`pad/gen/one3.py` with `pad/gen/recipes/one3_s.toml` is the first version: palette and pixels as above, the text
from the image vector with LAFITE noise 0.5, taste and place as tokens, no plan group yet. It is the simplest
model of the design; the plan (16 x 16 codes at 8 px, computed once, a fresh k-means for the scale) is an arm on
top once it reads. Its in-run read draws 256 held rows from their own image vector and size, judged against them,
plus the held CE of both groups, and with captions the same rows drawn from a composed caption (`cap_*`, the
deploy input). Queued after G1 with the store's side data below (`scratchpad/queue_one3b.sh`).

## What the store adds (2026-12-10)

Every image in v3 already carries what the store's stages measured, so a signal joins by id with no rebuild. Coverage
on a 0.4% sample of v3's 5.31M source images (21,056; `v3_side.py --prep` prints the full set's):

| signal | covers | what it is | in one3 |
|---|---|---|---|
| florence2 caption | 47.6% | a long description, kept where a title or the noun tags vouch for it | caption part `desc` |
| qwen3-vl caption | 24.6% | a terse title ("A saddled donkey") plus a view and colour paragraph | parts `title`, `view` |
| noun head (`nouns:v1`) | 100% | up to 12 nouns off the stored SigLIP2 vector | part `tags` |
| author title | the side table's titles | the uploader's name for the image | part `author` |
| `reject_p` | 100% | the reject stage's "a person would throw this away" head; >= 0.5 on 7.8% | rows left out |
| copy / variant / sheet groups | 2.1% / 3.4% / 0.1% | near-copies of one image | held by group |
| `scene_p` (bg:scene head) | 100% | scene against subject | stand-in fills (above) |
| `pref_pred` (taste) | 99% | the owner's 1-5 taste head; >= 4 on 0.7% | a token, and now the judge |
| `bg:subject` student mask | model on disk | ToonOut distilled to SegFormer-b0, 162 img/s | not yet: the leak fix |

On all 4.45M images v3 kept (`v3_side.py --prep`): a qwen3-vl title 21.9%, its view line 20.2%, a florence2
description that another source vouches for 32.0%, noun tags 100%, an author title 98.0%; reject_p >= 0.5 8.1%;
in a copy, variant or sheet group 3.0%; taste >= 4 1.09% (none 4.4%).

The finding that changes the plan is the first three rows. Part 37 said 12% of rows have a caption; that was
s64b's caption file. The store has a caption for over half of v3's images and noun tags for all of them, so the
model can train on what deploy gives it, a prompt through SigLIP2's text tower, instead of only on the image
vector with LAFITE noise as a stand-in. `probes/palette/v3_side.py` encodes each image's caption segments once
(cond_cache's format and composition: each part kept at `pad.gen.captions.KEEP`'s rate, a part's segments
averaged, the parts summed and normalised), and one3 conditions half its rows on a fresh composition each visit.
The noun tags are one "It shows <noun>." segment per noun, so 734 tower calls cover all of them.

`reject_p` reads as its name says: a sheet of v3 images at 0.5-0.7 is sprite sheets, palette swatches, MS Paint
doodles, a photo and UI; below 0.1 it is clean game assets. One3 leaves out rows at 0.5 and over (`Train.rej`).

Left out, each with its reason: `tier` (history, unwritten since 2026-10-09); `medium:kind` (v3's gate already
makes it 'pixel art' on 5,382 of 5,383); snow (0 at p99 on v3); `emb_text` (Qwen3-Embedding, not the deploy
encoder); edge `wraps` (tileable, 0.35%, a condition for later); the dither and AA scores (style words a prompt
could carry, but the palette and pixels already show them).

**The taste head is the target's yardstick (owner, 2026-12-10: the model should draw 4s and 5s).** Until now it was only
an input: a token in one3 and the chain, read at each held row's own taste, so nothing measured whether a draw scores
high or whether asking for a high taste moves it. `pad.gen.judges.Heads` now reads three of the store's heads off one
SigLIP2 embedding of each draw (as `emb_image` embeds): taste (`pad.pref`'s weighted ridge, refit on 8,595 cards and
cached), reject (v5's vector-only head; the full gate also reads source and upload metadata a draw lacks) and medium's
P(pixel art). They overlap only in part: on 15,828 gated images reject_p ranks against taste at -0.65 and the vector
head at -0.62, P(pixel art) with taste at 0.12. Reject guards the bottom, taste ranks the top, and pixel art is its own
axis. On 40 random real images the judge reads the stored taste back at r 0.968 and ranks with stored reject_p at 0.64
(the gate's other features are the rest). One3's read prints the bench reals' values and reports `taste_mean`,
`taste_ge4`, `reject` (share at P >= 0.5) and `pix` for the image-vector draws, the caption draws and the caption draws
at taste 4.5 (`hi_*`). `hi_` against `cap_` is the knob's effect. v3_side also takes taste by source: one_data read
`conf` of any `pref_pred` row, and the gate decks' rows carry a deal order of 7-10 there. The steps after the knob are
the target's D1 and D2 (the-target.md): taste guidance at draw time, an anneal on >= 4 plus the owner's 3,344 4s and 5s,
then reward tuning. The ridge is a yardstick, not a reward, until the owner's blind scores of draws agree with it.