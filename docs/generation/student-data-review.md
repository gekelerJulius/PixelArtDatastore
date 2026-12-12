# The student's data, reviewed: backgrounds, augmentation, more data, a pref anneal

Asked 2026-10-25 after the cool branch's first strip drew the knight on magenta. Measured on CPU the same day
over `student/corpus` (1,117,940 rows of 16-512 px) and `student/corpus_big` (247,104 crops of larger pictures),
which together are 1,365,044 rows and 101 Gpx (303 GB of uint8). The scripts were scratch reads of those parts and of
the store.

## The magenta is ours

`_decode` composites every transparent file through `klein_vae_roundtrip.composite`. That function keys the
transparent pixels to whichever of eight saturated colours lies farthest from the palette, and magenta is first
in the list, so it wins most ties. Nothing writes the key into the caption, and the captioner saw the file on black
or through `convert("RGB")` (`caption.prepare`, `bg` off). Here is what one 20,000-row part looked like:

| rows | share |
|---|---|
| from a file with any alpha < 255 | 25.9% |
| ...whose border is mostly the key: a cut-out sprite on a key | **5.8%** (1,155) |
| opaque files whose border really is one of the eight colours | 0.14% (27) |

Over 9,000 rows drawn across five parts, 2.1% have a magenta border and 4.9% have any key border. Of the 190
magenta rows, 5 captions say "magenta" and 8 say "pink". Six of `scene128`'s 128 held-out reals are also keyed.
The model was taught that a figure can sit on a saturated colour nobody asked for, about one draw in twenty. That
is the knight, and not the owner's 4s, which are almost all opaque. `docs/generation/alpha.md` already prescribed
the fix before the student existed: composite onto a flat colour that is not in the palette, *and name it in the
caption*. The student's build kept the first half and dropped the second.

**Pinholes, the second half.** Over 6,000 rows of one part, 13.4% are opaque pictures with a few pixels
never painted: 1-60 px in blobs of 1-44, none touching the border (transparent share <= 1%, border-connected part
of it 0.00). The same composite keyed those to the farthest saturated colour too, so one row in eight carried
bright specks *inside* the drawing, which is the opposite of clean. Above 5% transparent, the clear pixels
are all border-connected: those are the real cut-outs.

**The fix** (`student.composite`, commit 0a4d61f). Clear pixels connected to the border, when they cover
>= 1% of the picture, are a backdrop. They take the key, and the caption gains "Transparent background, shown as
flat <colour>.", unless it already names the black or white background the captioner saw. Every other clear pixel
is a pinhole and takes the colour of its nearest painted pixel (`distance_transform_edt`), so it adds no colour.
The palette line does not count the key. On 4,000 rows, 28.6% have alpha and 8.6% get a named key (magenta 50%,
green 22%, cyan 13%), at 1,088 rows/s, so `repair` patches the 1.37M built rows in place in about 21 min. The
text cache now hashes each row's words and re-encodes only the rows that changed, so the rewrite reaches the model.
A prompt can ask for a transparent sprite and get one that keys out exactly.

## What an augmentation may take as its source

The rule is the one [augmentation](augmentation.md) sets: the result must still be pixel art, and the caption and
the style line must still be true of it. A background swap passes only where the mask is exact to the pixel,
because a one-pixel fringe of the old backdrop is exactly the dirty edge the discriminators and the owner punish.

| mask source | exact? | reach in the corpus | verdict |
|---|---|---|---|
| the file's alpha | yes, drawn | 5.8% cut-outs (26% have *some* alpha, mostly a few px; p50 zero-alpha share 0.001) | **use** |
| `bg.detect` `flat` (fill connected to the border) | yes, by construction on a lossless file | sprites on a canvas; few in a 93%-scene corpus | use for the sprite pool |
| `bg.student` (ToonOut distilled to SegFormer-b0 at 512) | no: a soft mask at 512, 87/107 of the owner's fg rights, only box and frac stored | -- | **no** for pixels. A fringe on 1 image in 5 is the artefact we fight |
| `objects.compose` (synthetic sheets and clutter) | labels exact, captions not | -- | built for the segmenter; a composite has no true caption |
| a sprite pasted into a scene | the mask is exact, the picture is not: two palettes, two light directions | -- | **no**. It teaches a pasted look, which SigLIP and the pixel discriminator are there to catch |

Each kept swap, and what it invalidates:

* **Caption.** Of 1,151 cut-out rows, 53 (4.6%) mention a background, 12 of them "black", which is what the
  captioner saw. Those rows keep the backdrop their caption names. The rest get one appended phrase that
  states the new backdrop.
* **Style line.** `iris_caption.style` was computed on the keyed pixels and cached per id. A new backdrop
  changes the colour count by at most one for a binary cut-out. A semi-transparent glow (26% of transparent
  files carry some) blends into new colours, so the palette bucket and the soft/edge shares have to be
  recomputed on the composited pixels, not inherited.
* **Text cache.** It is keyed by order, not by words ("Nothing checks the prefix's words"), so a changed
  caption is silently ignored until the cache is rebuilt. A per-draw colour also cannot be cached per row.
  Qwen3 is causal, so the caption's own states do not depend on an appended suffix. The suffix can therefore
  be a separately encoded, small vocabulary (about 12 colour families plus "transparent") if inference
  encodes it the same way. A fixed phrase per row avoids that, at the cost of one rebuild.
* **Flip.** Unaffected. **Crop line, size line.** Unaffected.
* **REPA target.** Computed on the fly from the composited canvas, so it follows for free.

Other augmentations, with the corpus as it stands:

* **The corpus is under one epoch.** The trunk has streamed about 94 Gpx at 1.66 Mpx/s against a 101 Gpx
  corpus, so no image has repeated yet. Augmentation regularises repeated data. At under one epoch it buys
  nothing, and it cannot explain a plateau. The background change is a **correctness** fix, not an
  augmentation win.
* **More big-scene crops.** Each picture past 512 px is one fixed crop. A second crop per picture costs
  about 190 GB of decode (727 GB is free). It is new data once the corpus repeats, and not before.
* **Hue swap, rotation, integer scale.** Still no, for the reasons [augmentation](augmentation.md) gives:
  colour words, gravity, and a size claim made false.

## Use everything, then anneal by pref

**The pool.** Every gated, lossless, qwen3-vl-captioned row is already in the corpus (1,365,208 in the store
against 1,365,044 rows). The other 3,995,238 gated rows have no qwen3-vl caption, because that stage was
ordered and later gated scenes-first. They are 1.1% `scene_p >= 0.5` against the corpus's 92.8%, with a p50
longest side of 144 px against 200. In other words they are the sprites. Their only caption is florence2's, a
418-character p50 paragraph against qwen3-vl's 128, and it names franchises it cannot know ("Sonic the
Hedgehog" for a horse girl).

**When more data pays.** Muennighoff et al. (2305.16264, § 2.2) found up to 4 epochs of repeated data
"negligible" against fresh data at a fixed compute budget. Four epochs of the corpus as it stands is about
400 Gpx, roughly 68 h at the trunk's rate. So the 4M sprites add nothing to the student's scenes until it has
trained about three times longer than it has. They are still the right pretraining data for sprites, and
`data-selection.md`'s `sprite-pretrain` set is "every live row past the gate". The real cost is a caption in
qwen3-vl's register: 4M at 200/min is 14 days of the card the student needs. Florence2's text can stand in
behind a source tag, so the model and the prompt know which register they are in.

**The anneal.** Emu (2309.15807) pretrained on 1.1B pairs and quality-tuned on "a few thousand" hand-picked
images: an 82.9% visual-appeal win rate, with text faithfulness improving rather than regressing, and early
stopping (no more than 15k iterations at batch 64) because a small set overfits. MiniCPM (2404.06395, § 5) puts
the high-quality data into the WSD decay stage, mixed with pretraining data, so the loss drop of the decay is
spent on the target distribution. The student already has the decay (`COOL_S`, a branch off the constant-LR
trunk). What it lacks is the mix.

* **The scorer is good enough to pick a set now.** `pref.model()` refitted on today's 8,484 non-bulk cards (5
  folds grouped by variant family): Spearman 0.873, AUC 0.948 for 4-5 against 3, 0.783 for 5 against 4, and the
  top quarter 99.5% 4-or-5 against a 38.1% base. The stored `pref_pred` is from 2026-09-22, fitted on 1,632
  cards, and covers only 438k of the corpus's rows, so the scores have to be rewritten first. Caveat: the 4s and
  5s were dealt by the old head's `prefhi` deck and the 1s largely by gate decks, so some of 0.948 may be the
  deck rather than the taste. 5 against 4, where both came from the same deck, is the cleaner 0.783.
* **Size of the set.** Refit scores over the corpus: 3.0% at >= 4 (40,850 rows) and 12.6% at >= 3.5. The
  uncaptioned pool adds little: 0.5% and 4.7% of a 200k sample. A 5,400 s decay at 1.66 Mpx/s streams 9 Gpx,
  about the >= 3.5 slice once over. That makes the decay the natural place for it, not a separate fine-tune.
* **The yardstick has to move with it.** `scene128`'s reals are a random gated draw, so an anneal toward the
  owner's taste can *lose* pixel_ens against them while winning on what the owner wants. The anneal needs a
  second held-out set of high-pref reals, checked against `near_hold` like the first, and its result is read
  on both sets.
