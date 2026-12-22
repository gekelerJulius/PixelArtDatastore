# Finished TODO entries

Finished entries, one file each, keeping the number they had. Read one when a newer entry or a doc cites its
number.

An entry whose *result* is a measurement belongs in [docs/measured/](../../docs/measured/README.md) as well - the file
here is the plan that was carried out, not the evidence. The table at the end of [TODO.md](../../TODO.md) says where
each spent number landed.

- [5. `verify-tags`: the ensemble is 0.8038 and nothing reads it](5-verify-tags-the-ensemble-is.md)
- [7. CapFilt round two: fine-tune the captioner](7-capfilt-round-two-fine-tune.md)
- [13. Medium tags: the starved kinds, by the medium deck](13-medium-tags-the-starved-kinds.md)
- [14. The ruler is the limiting instrument, not the models](14-the-ruler-is-the-limiting.md)
- [16. Duplicates are tracked and worked last, never retired on a cutoff](16-duplicates-are-tracked-and-worked.md)
- [17. How does a recolour get its caption? (done)](17-does-a-family-member-need.md)
- [43. A rule that may reject without asking, certified on its own fire set](43-a-rule-that-may-reject.md)
- [46. Push the train tier to its ceiling (parked at v36)](46-push-the-train-tier-to.md)
- [57. Tile and sprite geometry in the `pixels` stage (low priority)](57-tile-and-sprite-geometry-in.md)
- [58. Known-palette match (low priority, likely a small population)](58-known-palette-match-low-priority.md)
- [65. A purged rejection cannot be restored from its url (low priority)](65-a-purged-rejection-cannot-be.md)
- [66. The GIF montage is in `clean`; the pass is running](66-the-gif-montage-is-in.md)
- [67. Refit the taste model on the larger deck, and score it per class](67-the-preference-score-has-no.md)
- [68. How many preference scores are enough, and does the person agree with
  themselves?](68-how-many-preference-scores-are.md)
- [69. Decompose the preference score into what it is made of (low priority)](69-decompose-the-preference-score-into.md)
- [73. The Postgres redesign: the three yardsticks that missed](73-the-postgres-redesign-the-three.md)
- [76. Make the medium gate a standing rule, not the one fire it has been](76-arm-the-medium-gate-to.md)
- [77. A reject head trained on every retired row, not on 5k cards](77-a-reject-head-trained-on.md)
- [78. A domain embedder: VISReg plus a SigLIP2 map](78-a-domain-embedder-visreg-plus.md)
- [79. Feed the caption model the content half of the embedding, as a feature](79-feed-the-caption-model-the.md)
- [81. Learn the content subspace from content labels, not by subtraction](81-learn-the-content-subspace-from.md)
- [82. The axis catalogue: one recipe, several named directions](82-the-axis-catalogue-one-recipe.md)
- [83. Rerank sampled captions by the content-only image-text cosine — done](83-rerank-captions-by-the-content.md)
- [84. Tell the captioner the medium instead of asking it to find one](84-tell-the-captioner-the-medium.md)
- [85. The dashboard is 3.8s a load, and none of it is per-request](85-the-dashboard-is-3-8s.md)
- [87. The grid detector only sees grids that start at (0,0) and divide gcd(w,h)](87-the-grid-detector-only-sees.md)
- [88. Near-binary alpha on lossless files is never binarized - is there
  any?](88-near-binary-alpha-on-lossless-files.md)
- [89. CFG needs an unconditional branch, and the sprite stages have no aspect
  buckets](89-cfg-needs-an-unconditional-branch.md)
- [90. REPA needs per-patch targets; `emb_image` holds one pooled vector](90-repa-needs-per-patch-targets.md)
- [91. The train/eval split leaks through variant families and dupe edges](91-the-train-eval-split-leaks-through.md)
- [94. SigLIP2 squashes a non-square sprite, and NaFlex was retired untested on the question that
  mattered](94-siglip2-squashes-a-non-square.md)
- [95. Do the models read a sheet or a montage as well as they read its cells?](95-do-the-models-read-a.md)
- [96. Read what the v4 gate retired from the older sources](96-auto-reject-arrivals-with-the.md)
- [97. Snow retires art under grain and drawings on static](97-snow-spares-art-under-grain.md)
- [99. `/label`'s default queue serves the most label-starved question, 100 cards at a
  time](99-label-scheduler-serve-the-starved.md)
- [101. A content tagger from caption nouns, with a chip deck to score it](101-a-content-tagger-from-caption-nouns.md)
- [102. Do the captioners and SigLIP2 fail on the same images?](102-do-vlm-and-siglip-fail-together.md)
- [105. A nonlinear content head: predict the caption's subject from `emb_image`](105-a-nonlinear-content-head.md)
- [106. Canvas fill and backdrop: two decks, then a scene head on stored vectors](106-canvas-fill-and-backdrop.md)
- [107. `stats.dither` scores every 1-bit image 0](107-dither-misses-every-1-bit-image.md)
- [108. Calibrate the noun head on the human chip answers](108-calibrate-the-noun-head-on-human-chips.md)
- [110. A text tower that scores any noun, tuned on qwen3-vl's P(yes)](110-a-text-tower-that-reads-any-noun.md)
- [111. Does `pad search` read better through `emb_pixel_nouns`'s text
  tower?](111-search-with-the-noun-tuned-text-tower.md)
- [112. Blend the noun head with `pixel_nouns`' zero-shot score on the 2,000
  nouns](112-blend-the-noun-head-with-zero-shot.md)
- [113. Content tags for nouns outside the 2,000, from `pixel_nouns`](113-content-tags-for-any-noun.md)
- [114. Joint image+text tower training, killed or kept by one alternating step](114-joint-tower-kill-gate.md)
- [115. Where does the 0.035 between the noun head and qwen3-vl live?](115-where-the-teacher-gap-lives.md)
- [116. qwen3-vl on the noun head's shortlist, combined on the owner's chips](116-the-teacher-on-a-shortlist.md)
- [120. Re-tier the 3.78M rows that passed the gate as `unscored`](120-re-tier-the-unscored-rows.md)
- [121. Retire the `embed-text` stage: nothing in the pipeline reads `emb_text`](121-retire-the-embed-text-stage.md)
- [122. Read the captioners' rate on restart: several chunks a call](122-read-the-captioners-rate.md)
- [123. One queue for every owed card: `/label` deals `/style` and `/pairs` too](123-one-queue-for-every-owed-card.md)
- [124. Stop a cohort deck when its interval has already decided the
  question](124-stop-a-cohort-when-its-bound-decides.md)
- [125. Labels the corpus already proves: GIF frames, sheet cells, proved
  families](125-labels-the-corpus-already-proves.md)
- [128. Is Qwen-Image-Layered any use on pixel art: as cut, as occlusion fill, or as
  augmentation?](128-qwen-image-layered-probe.md)
- [129. FP8 against bf16 on the 4070: when it can, and when it should, replace the
  default](129-fp8-against-bf16-on-the.md)
- [130. Nothing watches the disk, and nothing purges on its own](130-nothing-watches-the-disk.md)
- [131. `content_tags` reads a table nothing writes](131-content-tags-reads-a-table-nothing-writes.md)
- [132. `attrs` works its backlog in id order, and the train tier waits behind
  it](132-attrs-works-the-backlog-in-id-order.md)
- [133. Four documents describe a store that has moved](133-docs-that-describe-a-store-that-moved.md)
- [134. The generator's prefix reads facets that are on 1,991 images](134-the-prefix-facets-are-on-1991-images.md)
- [135. `dupe_edges.relation` holds a float inside a category (low priority)](135-a-float-inside-dupe-edges-relation.md)
- [136. Retire the `suspects` stage: the reject model replaced it](136-retire-the-suspects-stage.md)
- [137. What text conditions a row with no `merged` caption?](137-what-text-conditions-a-row-with-no-merged.md)
- [138. `caption-wd-tagger` leaves 30% of the card idle and nothing explains
  it](138-wd-tagger-leaves-thirty-percent-of-the-card.md)
- [139. Captions and tags from the stored SigLIP2 vector, not from a captioner per
  image](139-captions-from-the-stored-vector.md)
- [141. Retire the `attrs` stage: the `merged` caption it writes has no reader on a row with a
  vector](141-retire-the-attrs-stage.md)
- [142. Retire `caption-florence2`: its one real reader is `attrs`](142-retire-the-florence2-stage.md)
- [143. `content_tags` from the noun head instead of `caption-wd-tagger`](143-content-tags-from-the-noun-head.md)
- [144. `artist-focus` without `attrs` behind it, and off the VLM](144-artist-focus-off-the-card.md)
- [145. A captioner that reads SigLIP2's patch tokens, not the pooled vector](145-a-patch-token-student.md)
- [147. Speculative decoding on the `qwen3-vl` entry](147-speculative-decoding-for-qwen3-vl.md)
- [148. Re-measure the transparent rows' `aa` on black](148-aa-and-dither-read-alpha-as-colour.md)
- [149. A lint gate in the offline suite](149-a-lint-gate-in-the-offline-suite.md)
- [150. Rejected rows out of the hot table](150-rejected-rows-out-of-the-hot-table.md)
- [151. A standing eval of every stored head](151-a-standing-eval-of-every-stored-head.md)
- [154. The sprite model's phase 1 has no non-pixel data on disk (decided:
  dropped)](154-sprite-phase-1-has-no-data-on-disk.md)
- [158. klein's VAE round trip: which integer scales survive, before any LoRA](158-klein-vae-round-trip.md)
- [160. The Iris LoRA draws half the reals' detail: change the objective, not the step
  count](160-detail-objective-for-the-iris-lora.md)
- [162. Detail by data and by canvas: train on the dense two-thirds, tell the model its native
  size](162-dense-subset-and-scale-conditioning.md)
- [176. Many references in context: draw a new scene from up to 8 retrieved reals](176-many-references-in-context.md)
- [178. The owner's region plan: per-quadrant text, gated before training](178-region-plan.md)
- [179. Critic guidance in SigLIP's own space, along the trajectory](179-siglip-critic-guidance.md)
