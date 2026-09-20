# § 14e. What the wd-tagger bug reached, and what the re-run costs (2026-09-03)


**How much actually changes.** 48 images sampled by id, tagged both ways on the
E-cores (2.5s an image on CPU; the numbers are the model's, not the device's):

* mean Jaccard(old tags, new tags) **0.614**, median 0.600
* the tag set changes on **97.9%** of images
* the colour words in it change on **66.7%**

So this is not a colour-word patch on an otherwise sound line: two fifths of the
tag mass moves. Nothing that read a `wd-tagger` line can keep its answer.

**Who read it.** Counts are live, 2026-09-03.

| consumer | rows carrying the bug | redo |
|---|---|---|
| `captions.model='wd-tagger'` | 694,666 (all of them) | `pad caption wd-tagger --redo`, ~3.3h |
| `align` rows `source='wd-tagger'` | 336,160 scored (the other 358k are simply not reached yet, and cost nothing) | `pad align --redo` over those images |
| `emb_text` | 693,807 - `run_texts` concatenates every captioner where no `merged` caption exists, and only 1,171 images have one | delete the rows, the pipeline repends (`attrs` already does exactly this at `attrs.py:588`) |
| `captions.model='merged'` + the facet columns | **1,171** captions, 1,177 images with `style` | `pad attrs --redo`, 1,171 x 8.4s = 2.7h |
| `image_facets` / `image_tags` | the same 1,177, plus their family members by inheritance | falls out of the `attrs` redo |
| `verdicts` `tag:%` | 152 verdicts, 104 distinct tags, 13 images | re-ask in /label; they name tags that may not survive |
| `bench` § 2e numbers - subject 0.129, corroboration 0.520 vs florence2's 0.516 | measured on the bad tags | re-measure after the re-tag |

**Not affected, checked.** `neighbours` reads `artist_text` / `dataset` / the
title, never the tags (`neighbors.NEIGHBOUR_TEXT`). `finetune`'s pairs are
`captions.model='dataset'` only - the entry-1 write-up's -0.018 wd-tagger
regression is a number about the broken tags, not a dependency. Everything on
the image side - `emb_image`, `emb_naflex`, `notpix`, `dupes`, `variants`,
`outliers.emb_iso` - never sees a caption. `cap_iso` is over `emb_text` and is
NULL on every row, so there is nothing to redo there.

**The one piece of luck is the schedule.** `attrs` has answered 1,171 images of
694k. The same bug found after entry 16's family sharing had run would have
been 68 days of merge calls to undo; today it is 2.7 hours.

**Speed of the re-tag: there is no lever worth writing.** The forward is the
whole cost. CPU-side, on the E-cores, one image is 4.8ms to decode and
NEAREST-upscale (`caption.prepare`) plus 6.4ms to pad and transform, so
`tmap`'s 3 workers feed ~280 img/s into a stage that consumes 58 - the
preprocessing hid behind the card long ago and is not what to attack.
Resize-to-448-then-pad instead of pad-then-resize is 5.4ms against 6.4ms and
changes the tensor (mean abs 0.0029, max 1.56 in normalised units), which is
the same trade § 14d's `prep` comment already refused for the same reason.
On the GPU, `fused_attn` is already True on every block, fp16 and
`torch.compile` are already on (45 -> 58 img/s), and batch size was measured
irrelevant above 16.

What is left is cutting rows, and it is small: images whose stored `palette`
has `|R-B| <= 8` on every colour are *provably* unchanged by the swap (4.54%
of tagged images), and non-representative members of a `copy` family are
pixel-identical to their rep so one forward answers both (27,336 rows). Both
together are **8.50%** of the corpus - 3.33h becomes 3.05h, for a palette scan
and a copy-out. Not worth the code; the honest plan is one 3.3h pass.
