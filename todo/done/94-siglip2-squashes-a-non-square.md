## 94. SigLIP2 squashes a non-square sprite, and NaFlex was retired untested on the question that mattered

* **Status quo** - `embed._open` upscales nearest-neighbour to >=384px
  (`caption.prepare`) and the patch14-384 processor then resizes to 384x384:
  a 4:1 strip is compressed 4x across, and 384/14 lands no patch edge on a
  pixel edge. NaFlex (`IMAGE_MODELS["naflex"]`, patch16, native aspect) was
  the better embedder in August - **+0.022 cat@1 on pixelgpt, +0.052 class@1
  on the asset set**, both without an interval (`pad/bench.py`'s table) - and
  tied on the one head it was asked about (`outline`, 13 discordant rows,
  McNemar p=0.581, § 14ae). It was retired because nothing read it
  (docs/pipeline.md § 5), not because it lost. Its bench also never got the
  preprocessing its case rests on: the processor re-samples our NN upscale
  bilinearly to fit 256 patches, so the edges it was praised for keeping
  were blurred on the way in. Entry 37's decline is the precedent for what a
  retrieval gain alone buys: nothing, unless a head that reads the vectors
  moves.
* **Improvement** - one CPU bench, four preps, results split by
  `facets.aspect` (square / not) with paired bootstrap intervals: (a) today's
  squash; (b) pad-to-square with a fixed colour, then patch14-384; (c) NaFlex
  as benched; (d) NaFlex with a patch-aligned NN upscale - k chosen so the
  image's sides are whole multiples of 16 and it fits `max_num_patches`, so
  the processor never resamples. Sets: `--set variants`, the asset set,
  pixelgpt. **Kill** unless a prep beats (a) by >= +0.02 with its lower
  bound above zero on two of the three sets. **Pass**, and before any card
  is booked: the medium and suspects heads refit out-of-fold on the winner's
  vectors for a few thousand labelled rows must clear entry 49's bar, +0.011
  AUC with the interval excluding zero. Only then a re-embed under a new
  name, and it is the whole cut-over, not just the pass: ~23h of card for
  5.03M live at ~62 img/s, then a `dupes` re-score and every head refit.
  **Content step (2026-10-02):** the same preps also go through entry
  101's chip deck, the only yardstick on which the stored vector is the
  binding ceiling (0.854 against the teacher's 0.889, every head and LoRA
  flat, § 14fv). Embed the 50k P(yes) rows and the deck images under each
  prep and refit heads with `probes/content_distill.py tower <name>`. A
  prep that beats `emb_image` by >= +0.02 with its lower bound above zero
  passes on content alone, whatever the retrieval sets say. A bigger
  encoder (SigLIP2 giant, 512px) is the same test under another name.
  50k images is ~14 min of card per prep at 61.5 img/s, so this one step
  takes the card (CPU is 15h at 55.9 img/min).
  **§ 14gg weakens this step**: paired, the teacher-head gap is +0.016
  [-0.011, +0.044] and the teacher wins only 56% of their disagreements, so
  nothing shows the vector is what the head lacks. Run it with the corpus
  bench rather than ahead of it.
  Whatever the corpus verdict, (d)'s result answers entry 90's per-patch
  target and entry 92's prompt-adherence encoder: generated samples are
  embedded fresh, so the generator can use the better prep without any
  stored vector changing.
* **Code ready** - partial. The model registry and `pad bench embed` score
  (a) and (c) today; (b) and (d) are two prep functions in `embed.ADAPTERS`,
  and the per-aspect split is a join on `image_facets` for `--set variants`.
* **Time** - ~2h of code, ~1h of CPU on cores 8-19 beside the pipeline,
  ~1h of card for the content step. No re-embed unless a gate passes.

**2026-10-03 - killed (§ 14gp).** `probes/aspect_prep.py` ran all four preps
on CPU. On variants' 1,549 non-square images, no prep beats the squash: pad
-0.0032 [-0.0136, +0.0071] top-1, NaFlex as benched -0.0039 [-0.0168,
+0.0084], and NaFlex aligned the same as NaFlex as benched. Only one set of
three clears +0.02: NaFlex wins +0.056 [+0.014, +0.098] on the asset set,
but on its square images, so that is the model and not the aspect.
pixelgpt's +0.018 for (d) crosses zero. Neither the head refit, the
re-embed nor the content step is booked; the content step was already
behind § 14gg.
