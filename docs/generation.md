# Generation

How the corpus described in [dataset.md](dataset.md) becomes two generative
models. This document is the design and the reasoning behind it; it is written
so that implementation can start without redoing the survey.

Nothing here is built yet. Everything it depends on — `clean`, `groups`,
`stats.notpix`, `emb_image`, `attrs`, `variants`, `dupe_edges` — already is.

## Requirements

Fixed at the outset, and every choice below is downstream of them.

| | |
|---|---|
| GPU | one RTX 4070, **12 GB VRAM** |
| CPU / RAM | 20 threads (8 physical), ~80 GB DDR5 |
| Cloud | acceptable only if there is no feasible local route |
| Must do | text → single sprite at a **true native grid** |
| Must do | copy **style** from reference image(s) |
| Must do | copy **character** from reference image(s) |
| Target size | up to 512 px, scenes as well as sprites; resolution is negotiable |
| Transparency | wanted for sprites, if it can be had cheaply |
| From scratch | acceptable, if it measurably wins |

The corpus is diverse on purpose: isolated sprites, full scenes, and some
non-pixel digital art. That diversity is an asset here, not noise — see
[Curriculum](#curriculum-the-notpix-anneal).

## The split

**Two models, not one.**

| | Sprite model | Scene model |
|---|---|---|
| Job | one subject, transparent, native grid | full scenes, 512 px, complex prompts |
| Base | **from scratch**, pixel-space DiT | **FLUX.2 [klein] 4B base**, finetuned |
| Latent space | none — RGB(A) pixels | VAE, damage undone afterwards |
| Resolution | ≤128 px native | 512 px, snapped back to native |
| Alpha | 4th channel, free | keyed out of a flat background |
| Text | tag-conditioned, narrow | free text, klein's own encoder |
| Curriculum | yes — all digital art, annealed to pixel art | no — pixel art only |
| Trains on the 4070 | yes | yes, as a LoRA |

They are different problems and they fail differently. A single model good
enough at both would need the semantic breadth of a web-scale pretrain *and* the
exactness of a pixel-space decoder, and nothing available has both.

The two meet at one interface: the sprite model's output, upscaled
nearest-neighbour, is a valid reference image for the scene model. See
[Handoff](#handoff-between-the-two-models).

## Why the split falls where it does

**Pixel space wins on exactness and loses on semantics.** A pixel-space
diffusion transformer (PixelDiT, NVIDIA, CVPR 2026) drops the autoencoder
entirely and generates in RGB. That means a 1 px hard edge and a 12-colour
palette are exactly representable, and alpha is one more channel rather than the
whole latent-transparency apparatus that LayerDiffuse needs. It also means the
model knows only what our corpus teaches it. 1.35M pixel-art images will never
teach it what a watermill, a phylactery or an isometric tavern is. PixelDiT's
own text-to-image model is 1.3B parameters trained on a general web corpus; we
cannot reproduce that on one 4070.

So: pixel space for the job where semantics are shallow and exactness is
everything (one sprite, ≤128 px), pretrained latent model for the job where
semantics are everything (a scene).

**The VAE problem is a problem we have already solved once.** The standard
failure of latent models on pixel art is well documented — output is
*pixel-styled*, grid alignment breaks, a 16-colour sprite comes back with 200+
colours and gradients. We do not fight it. We generate at scale and snap back:

1. Train on `clean_path` upscaled **nearest-neighbour** to 512 px. A 64×64
   sprite at 8× is 512×512 of hard 8 px blocks, which a VAE reconstructs fine.
2. Condition on `native_w`/`native_h`, `pixel_scale`, `n_colors`.
3. Generate at 512, then run **`pad/clean.py` on the output**.

`clean` was written to undo JPEG damage: find the grid, per-block median, merge
the colour cloud back to a palette. VAE damage is the same shape of problem and
the same code applies. It is already benchmarked against sprites whose true
palette is known. This is the single biggest reason this project starts ahead of
where anyone else would.

**Base model choice.** FLUX.2 [klein] 4B base, because it is Apache 2.0,
undistilled specifically for finetuning, fits ~13 GB in bf16 (FP8/NVFP4
checkpoints exist), and BFL's own training guide gives 12 GB as the LoRA
requirement for the 4B. Decisively, it does **multi-reference conditioning
natively**, inside the model, with no IP-Adapter — which is two of our three
must-haves for free.

Rejected, with reasons worth not relitigating:

* **SDXL** — deepest LoRA and ControlNet ecosystem, but weakest prompt
  adherence of the candidates and no native multi-reference.
* **SD 3.5 Medium** — fits 12 GB, no reference conditioning story.
* **Z-Image (Tongyi, 6B, Apache 2.0)** — a strong, efficient S3-DiT and a real
  candidate on licence and size, but the editing/reference variant's
  availability was unclear at the time of writing. Recheck before committing; if
  `Z-Image-Edit` has shipped with multi-reference, it is worth benching against
  klein.
* **klein 9B** — better, non-commercial licence, will not train on 12 GB.

## Sprite model

### Architecture

A pixel-space DiT in the PixelDiT family: patch-level blocks for global
structure, pixel-level blocks for exactness, no VAE. Target ~200–400M
parameters — sized to train on one 4070 in weeks, not months.

* **Channels: 4.** RGBA. Alpha in pixel art is binary, not a matte, so this is
  an easy channel to learn and it removes the need for any transparency
  machinery.
* **Resolution stages: 32 → 64 → 128.** Native, not upscaled. A 64×64 sprite is
  12,288 values; the whole point of this model is that the data is tiny.
* **Conditioning: tags, not free text.** See
  [Conditioning text](#conditioning-text). The sprite model gets the tag prefix
  and a short subject phrase, not paragraphs.

### REPA supervision, from vectors we already have

Representation alignment (REPA) regularises a DiT's hidden states toward a
pretrained encoder's features and cuts training iterations by >17.5×; the REG
variant reports an L-size model at 400K iterations beating an XL+REPA model
trained 10× longer. This is the difference between "trainable on a 4070" and
"not".

The alignment target is normally computed on the fly with a frozen DINOv2. We do
not need to: **`emb_image` already holds a SigLIP2 vector for every image in the
corpus**, 1.35M of them, computed once. Feed those as the REPA target. If bench
says DINOv3 aligns better, `pad bench embed` is the existing mechanism for
deciding that, and a second stored column is cheap.

This is the strongest structural advantage the store gives the sprite model, and
it should be in from the first training run, not added later.

### Curriculum: the `notpix` anneal

Broad first, narrow at the end. Non-pixel digital art teaches silhouette,
anatomy, composition and colour relationships — knowledge that transfers to a
64×64 knight. Pixel art teaches grid, palette and dithering, which is a much
narrower thing and does not need a million images.

The knob is **not** a binary pixel-art flag. It is `stats.notpix`, which is
already a continuous ranking of how unlike pixel art an image looks.

| Phase | ~Steps | Data |
|---|---|---|
| 1 | 40% | no cutoff — everything, including smooth digital painting |
| 2 | 40% | sample-weighted by `notpix`, weight sliding toward the low end |
| 3 | 20% | hard cutoff at the review-established threshold, low LR, **5–10% replay of phase-1 data** |

The replay in phase 3 is load-bearing: without it the semantic knowledge from
phase 1 decays while the style locks in, and the model forgets what a watermill
is at exactly the moment it learns to draw pixels.

**Tag the style in phases 1 and 2.** Put `pixel art` / `digital painting` /
`photo` in the conditioning prefix from the start. Then the model never unlearns
anything — it learns the styles as distinct conditions and the anneal sharpens
the pixel-art mode rather than fighting the others. This also yields a CFG
handle at inference, and incidentally produces the style-contrast set that
[sources.md](sources.md) wanted Lexica for.

Two process rules:

* **Do not run the resolution curriculum and the style anneal at once.**
  Resolution stages first, then anneal style inside the final stage, or a
  quality change cannot be attributed to either.
* **Checkpoint at every phase boundary.** The end of the anneal is not
  automatically the best model; grid integrity and `notpix`-on-outputs will show
  where it peaked.

## Scene model

### No curriculum here

klein has already had phase 1, at a scale we cannot approach. Feeding it
non-pixel digital art spends adapter capacity re-teaching what it knows and
risks drift. **Train the scene LoRA on pixel art only, from the first step.**

The one thing worth borrowing is the *ordering within* pixel art: start on the
cleanest, most canonical material (low `notpix`, licensed sources,
artist-titled), then widen. That is a data-quality ramp, not a style curriculum,
and it is a different thing.

### Reference conditioning

klein handles reference images internally. What is normally missing is the data:
*same subject, different pose* pairs. We have them.

* **Character ref** — `groups` of kind `animation` or `variant`. Reference =
  frame A, target = frame B, caption describes B's pose. Sheet cells sharing a
  `meta.sheet_of` work the same way.
* **Style ref** — OGA carries the author in `meta`. Two pieces by one author are
  same-style, different-content. OpenGameArt is 53% of the corpus (2026-09-11).

### Sprite-conditioned scenes

"Sprite → scene containing that sprite" pairs do not exist as such. Three
sources, mixed:

1. **Self-supervised crops** (unlimited, do most of the work). Crop a region of
   any scene; crop is the reference, full scene is the target. Teaches the
   mechanism — place this element into a larger image, consistently.
2. **Asset packs** (the real signal, harder). OGA submissions and itch.io
   projects bundle sprites *and* screenshots of them in use. `meta` carries the
   pack/project title and page url, so pack membership is recoverable; group by
   submission and any (sprite, screenshot) pair from one pack is a training
   pair. This is the cross-domain case — reference is an isolated sprite on a
   flat background, target is that sprite in context — and it is the case that
   matters. Expect tens of thousands of pairs, which is plenty for a LoRA.
3. **Sheets.** A sheet and its cells are already a group. Cell-as-reference,
   sheet-as-target teaches multi-instance consistency.

Weight crops heavily early, ramp pack pairs up late — the same annealing logic
applied to pair quality instead of style.

## Conditioning text

Neither raw JSON nor unstructured free text. **A fixed-order tag prefix, then a
prose caption:**

```
pixel art, side view, 64x64, 8x, 12 colours, dark fantasy | A knight in
plate armour holding a kite shield, facing left, plain background.
```

JSON spends tokens on syntax that a text encoder trained on prose gains nothing
from. Pure free text loses the control handles. Every prefix field already
exists: `style` and `perspective` from `attrs`, `native_w`/`native_h`,
`pixel_scale` and `n_colors` from `features`.

**Drop each field independently ~20% of the time during training.** That makes
every field optional at inference and lets CFG work per-field.

Caption source, in the ranking `attrs` already establishes: the artist's title
outranks every model. Use `images.caption` (the reconciled facet), not raw
`captions` rows.

## Data selection

Generation is far less forgiving of corpus junk than retrieval is. Four training
sets are needed. All of them share these rules:

* **Dedupe hard, and know what a duplicate is.** Near-duplicates are
  memorisation fuel: take one image per `copy` family (`variants`), and drop
  or down-weight suspected duplicates (`dupe_edges`, the predicate
  `dupes.last()` builds). A recolour is not one - it is a second answer to the
  colour half of the condition, and the best positive pair the embedder had.
* **Rebalance by source and author.** 53% OGA means the model learns OGA's house
  style as "pixel art". Cap per-source and per-author contribution — a
  per-`(source, author)` sampling weight of `1/sqrt(n)` or a hard cap.
* **`sheet > 0` rows are excluded from the single-subject sets.** Train on
  sheets and the model returns a grid of sprites when asked for one sprite. Keep
  them as their own conditioned class.
* **Split by `group_id`, never by image.** Otherwise frame 3 of a walk cycle is
  in train and frame 4 in eval, and every evaluation number is a lie. Rows with
  a NULL `group_id` split normally.
* **Licence filter, if weights will ever be distributed.** CC0 / CC-BY / OGA-BY
  only. `searx`, `searx-things`, `pixilart` and `reddit` are unknown-licence and
  cannot go into a released model. Keep this as a flag on the set, not a
  hardcoded assumption — a personal-use model has no such constraint.

The four sets:

| Set | Contents |
|---|---|
| `sprite-pretrain` | everything cleaned and not rejected, no `notpix` cutoff, all styles, style tag present |
| `sprite-anneal` | `notpix` below threshold, single-subject, `sheet = 0`, alpha preserved |
| `scene` | pixel art only, larger `native_w`, quality-ramped |
| `refpairs` | (reference, target) tuples from groups, author-matched pairs, crops, and pack pairs — each row tagged with its provenance so the mix can be reweighted |

Sketch of the shape these queries take (adjust to the real schema):

```sql
-- sprite-anneal: single subjects, clean, deduped, group-aware
SELECT i.id, COALESCE(i.clean_path, i.path) AS file, i.caption, i.style,
       i.perspective, i.native_w, i.native_h, i.pixel_scale, i.n_colors,
       i.group_id
FROM images i
JOIN stats s ON s.image_id = i.id
WHERE i.clean_path IS NOT NULL
  AND i.sheet = 0
  AND s.notpix < :cutoff
  AND i.native_w <= 128 AND i.native_h <= 128
  -- a rejected image is not in `images` at all; a suspected duplicate is
  AND NOT EXISTS (SELECT 1 FROM dupe_edges e WHERE e.path = i.path);
```

Materialise each set as a table (`gen_set_<name>`) rather than re-running the
query, so a training run is reproducible and a set can be diffed between runs.
Same principle as the rest of the pipeline: the query defines the state, the
table records which state a given run saw.

## Handoff between the two models

The sprite model emits RGBA at native resolution. The scene model wants a
512 px reference. The bridge is nearest-neighbour upscale — and **the scale must
be part of the scene prompt**, or a 64×64-native character lands in a
16×16-native-looking tavern.

Condition the scene model on `pixel_scale` explicitly during training (the
features table has ground truth for every image) and it becomes a controllable
parameter at inference instead of a lottery.

## Alpha

For the sprite model: a fourth channel. Done.

For the scene model, do **not** reach for LayerDiffuse. Pixel-art alpha is
binary, and `true_palette` is stored per image — so composite each training
image onto a flat background colour that is *not in that image's palette*, and
name the colour in the caption. After `clean` returns the output to native
resolution with a small palette, removing that background is a flood fill from
the corners.

Cheaper and more reliable than latent transparency, and only possible because
the palette was stored.

## Evaluation

`pad bench gen`, in the spirit of `pad/bench.py` — measure, do not guess. The
store makes metrics available here that are not available to anyone else.

| Metric | How |
|---|---|
| **Grid integrity** | round-trip the output through `clean`. Does it find a consistent `pixel_scale`, and what fraction of pixels change when snapped? This is what separates pixel art from pixel-styled, and `clean` is the only tool that measures it |
| **Palette discipline** | output `n_colors` after clean vs. the count requested in the prompt |
| **Prompt adherence** | SigLIP2 cosine (generation, prompt), the space `align` already scores in |
| **Identity retention** | SigLIP2 cosine (generation, reference), **calibrated against** the cosine between two real frames of the same animation group — that gives a ceiling, not a bare number |
| **Is it pixel art** | `notpix`, unchanged, run on outputs |
| **Alpha correctness** | fraction of alpha values that are 0 or 255 |

Hold out whole groups. Report per-phase-checkpoint, not just final.

## Scope, and the cloud question

**v1 is entirely local.** A klein-4B LoRA trains on the 4070; the sprite model is
sized to.

Be honest about capacity afterwards: a LoRA is a small adapter and this is a
1.35M-image domain shift, which is closer to a full finetune's job. So the
sequence is — train locally, measure, and only if the bench says *adapter
capacity* is the binding constraint (rather than data selection or caption
quality) does a few hundred dollars of rented H100 for one full 4B finetune pass
become justified.

Let the measurement decide, the same way `pad/bench.py` already overrules
`docs/measured/README.md`.

## Build order

1. **Data selection.** The four `gen_set_*` tables, with dedupe, source
   rebalancing and group-aware splits. Everything else depends on this and
   nothing else can be validated without it.
2. **`pad bench gen`.** Build the metrics before the models, so the first
   checkpoint is measurable on the day it exists. Grid integrity via `clean`
   first — it is the metric the whole design turns on.
3. **Scene LoRA.** Fastest route to something usable, and it validates the
   generate-at-512-then-`clean` loop end to end.
4. **Reference conditioning** on the scene model, crops first, pack pairs after.
5. **Sprite model**, resolution stages then the `notpix` anneal.
6. **Handoff**, once both exist.

## Open questions

* Does `Z-Image-Edit` exist with multi-reference? If so, bench it against klein
  before the scene LoRA is trained, not after.
* Is SigLIP2 or DINOv3 the better REPA target for sprites? `pad bench embed`
  answers this; the vectors for the former are already stored.
* What `notpix` cutoff defines phase 3? Requires the review pass that
  [pipeline.md](pipeline.md) says `notpix` was built to support — it is a
  ranking, and someone has to pick the line.
* Do asset-pack pairs recover cleanly from `meta`, and how many are there? This
  determines whether sprite-conditioned scenes are a real capability or a
  best-effort one.
