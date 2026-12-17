# TODO

What to do next, best first. **Best is expected value per hour of work**: an entry that lifts every stage outranks one
that polishes a single one, and a half-hour fix that stops the corpus losing data outranks a research question worth
more and costing days of card. Every entry opens with four lines, so two can be compared without reading either:

* **Status quo** — what happens today, in numbers.
* **Improvement** — what changes, and the yardstick that decides whether it
  did. No yardstick, not ready.
* **Code ready** — yes / partial / no, and exactly what exists.
* **Time** — in the unit that binds: human hours, or hours of card.

**One entry is one file under [todo/](todo/), and this file is the ranking.**
The order of the links below is the whole ordering; the four-line header lives in the entry. That split is what lets two
of us edit different entries without either losing the other's words, which this file's own live-count header had
already managed to do once.

Finish an entry and move its file to [`todo/done/`](todo/done/README.md), keeping its number; learn
something that changes its worth and move its line; rule something out and it becomes a section in
[docs/measured/](docs/measured/README.md), so nothing is re-litigated from
memory. Numbers are stable identifiers, cited from `docs/` and the code: a
promoted entry keeps its number, a missing number was spent ([todo/spent-numbers.md](todo/spent-numbers.md)
says where), and 24 and 27 were folded into entry 5.

The file is cut in two - **Runs without the card** and **Needs the GPU** -
because one 4070 holds one model and the pipeline is mid-pass most of the time.
The split is a projection of the one ordering, not a second ranking.

---

The state as of 2026-10-19 is in [todo/where-this-stood.md](todo/where-this-stood.md), and what each spent
number became is in [todo/spent-numbers.md](todo/spent-numbers.md).

# Runs without the card

**The generator, build steps 1-2, first** (2026-10-19): the pipeline has drained, so the critical path is the training
sets and the bench, in [build order](docs/generation/build-order.md).

* [202. One AR package in pad/gen for L4, L2, G9 and the chain](todo/202-one-ar-package.md) — five scratchpad scripts
  each copy train loop, checkpoints, stop file, EMA, bench and eval; TOML recipes; CPU, cut over at a restart
* [191. Train every Iris LoRA on the padded caption it is drawn with](todo/191-iris-text-padding.md) — the trunk reads
  all 300 text slots; every trainer feeds real tokens only and every sampler pads, a 16-37% velocity gap on base Iris; a
  20-min draw check first
* [190. Iris-3B Turbo: hand the critics' knowledge over by a denoiser, not by their
  gradient](todo/190-turbo-change-the-carrier.md) — every critic-gradient route is closed (the-wall.md); plain Turbo
  follows prompts like h18 at 4.6 s/image but both critics catch it, and the h18 LoRA does not transfer; gates: step
  memory, then a data-ward test of DMD's score difference
* [189. A critic-trained student whose gradient survives the snap](todo/189-snap-aware-critic-training.md) — best-of-16
  by the head transfers (SigLIP -0.045, KID -0.043, R@1 +0.172); RAFT on finished picks lost pixel, and v3 closed the
  generator-gradient route (the averaged pull is a colour/stripe drift); superseded by 190
* [186. Efficient adjoint matching on a frozen-feature reward](todo/186-eam-frozen-feature-reward.md) — the one route
  that fixes both failure classes (surrogate gradient, bad reward shape); SigLIP's gap is a mean offset a linear reward
  reaches, DINO's half is not; base is the guided teacher (distillation missed its gate), trainer written, head fitting
* [188. Contrastive flow matching](todo/188-contrastive-flow-matching.md) — the cheapest way to pay for prompt-specific
  draws without guidance: the velocity under a row's caption is pushed off the one under a shuffled caption; no reward
  to game; after the distillation's verdict
* [187. The finish's colour count and chroma, for the distilled sampler](todo/187-finish-colour-count-and-chroma.md) —
  the cfg 1 student finishes at 0.72x the reals' chroma and median 23 colours against 34.5; chroma 1.0 first, then twins
  merged by shape not distance, then the palette head learns the count (and a transparent slot)
* [185. Discriminator guidance on the deploy sampler's noisy state](todo/185-discriminator-guidance-noisy-state.md) —
  done as a probe: a caption-agnostic head buys SigLIP by dropping the prompt, the caption-aware one is too weak; 3/6 is
  the guidance peak both ways; the distillation to cfg 1 is running, then the critics' held-out AUC
* [184. Student objects: elicit or teach?](todo/184-student-objects.md) — the coarse layout ties Iris, the objects do
  not (R@1 -0.41 vs SANA's start); best-of-16 and a synthetic-data gate pick RL, synthetic data or a SANA conversion
* [183. Student DUO: reach Iris DUO hour 18 with the 97M student](todo/183-student-duo.md) — running: 8 steps from
  noise, G every step, Iris's two critics and controller; Iris stopped at hour 18 as the target
* [180. DUO: the scene LoRA against two live critics](todo/180-duo-two-live-critics.md) — stopped at hour 18 (pixel_ens
  0.695, siglip 0.607, kid 0.009 with twin 3), now the target for 183
* [181. Quality anneal: DUO's critics shown only the best reals](todo/181-quality-anneal.md) - gated on 180 reaching the
  floor; then the critics learn only the quality gap
* [182. OCR loss on the caption's quoted text](todo/182-ocr-text-loss.md) - low priority (owner): DUO draws lettering as
  glyph soup; a recogniser's CTC loss through the rollout; gated on 180
* [177. A vocabulary of artists' patches: solve the seams](todo/177-patch-vocabulary-seams.md) — owner (2026-10-29):
  T5/T6 give a palette-free token alphabet (owner's fixed patterns + role-coded colours): 0.055 tokens + 0.04 palette
  pointers per px, exact; T4 closes retrieval as an output stage (deploy rebuilt 0.906 SigLIP > 0.869 drawn); T7 learned
  renderer fails (reals 0.972, deploy 0.987); output stages closed
* [175. Moonshots: change what the generator learns from, not how it samples](todo/175-moonshots-change-the-regime.md) —
  owner (2026-10-29): stop tuning; M1 killed, retrieval alone beats every generator so novelty joins the bar; M3 dead;
  M2's gates fail: rank 128 overfits and 1.6x rows ties (2026-10-30), so a rented fine-tune on this data is not worth
  asking for
* [174. The small student: shape C, distilled from Iris, then the
  corpus](todo/174-shape-c-student-distilled-from-iris.md) — owner's choice (2026-10-23): checks -> upgrades -> Iris KD
  -> corpus; five ~1 h arms queued, scored on `scene128` against Iris tmu1 (0.69 / 0.92)
* [170. ADT: adversarial tuning on rollouts, frozen DINOv2 critic](todo/170-discriminator-guidance.md) — closed: ADT
  flat, Iris tokens and every frozen DINO/CLIP head miss SigLIP's within-fake ranking (best-of-4 0.794 against the bound
  0.754)
* [171. Potts re-assignment: the soft share is the palette's, not the model's](todo/171-potts-reassignment.md) — k-means
  spends the budget on gradients (soft 0.25-0.53 against 0.096); an ICM pass on the image's own palette brings
  soft/iso/edge/run to the reals' offline; chain-v samples CFG 1-2 raw to apply it to, minutes of CPU per arm
* [168. CFG 3 oversaturates, and saturation is most of what the pixel critic reads](todo/168-cfg-oversaturation.md) —
  chroma x0.8 takes DDO r1 to pixel 0.467 / SigLIP 0.500, both inside the floor at n = 64, R@1 0.953; certify at n = 256
  with the factor fixed, and fix the cause with APG eta 0 at the best CFG ratio (chain-guide, queued, with FDG and CFG_T
  arms); chain-v, ~2 h of card ([read](docs/generation/why-guidance-works.md))
* [161. The matched bench cannot certify a pass](todo/161-bench-that-can-certify-a-pass.md) — bench256 is built (floor
  pixel 0.430 / SigLIP 0.475, ±0.05); adds the named-stats critic (0.77 where the CNN reads 0.47), PRDC recall and TOST;
  scores 168's run, CPU
* [167. DDO: train the LoRA on its own samples, with MSE as the discriminator](todo/167-ddo-on-the-iris-lora.md) —
  closed as a lever: round 2 bought nothing at tau 1e-3 or 5e-3, nor on scenes (§ 14kh; the fake term saturates because
  the fakes are separable); W and the scene LoRA stay round 1
* [169. Dither on request: the ordered projection when the prompt asks](todo/169-dither-on-request.md) — dither rho
  +0.24 [-0.01, +0.44]; `dith` arm per prompt tag; ~25 min of card after 168
* [165. A stronger whole-image critic as the final exam](todo/165-whole-image-final-exam.md) — after 161 certifies a
  tie: non-linear whole-canvas critics + owner A/B; the named-stats critic is its first member; ~2 h CPU
* [163. Hybrid: Iris composes, the MaskGIT refiner draws the detail](todo/163-discrete-refiner-on-detail-targets.md) —
  demoted behind DDO: fallback for texture if 170 fails, ~2 h of card
* [166. Adversarial distillation to a few-step sampler](todo/166-adversarial-few-step-distillation.md) — 170 (b) is its
  multi-step form and goes first; last resort before 157
* [164. LoRA rank and the last blocks](todo/164-lora-capacity.md) — demoted: chain-r's ladder closes on real inputs, so
  capacity is not the binding limit; reopen only if a later ladder opens at some t
* [159. Dithered GIFs sit on the wrong grid: the rule is in `clean`, the live rows are not
  re-cleaned](todo/159-dithered-gifs-sit-on-the-wrong-grid.md) — `clean.dither_grid` ships (§ 14ju: 0.090 of reddit/itch
  200+ colour GIFs on their grid, 0/400 pixeljoint); one `pad clean --redo` puts ~1,670 of 18,515 live rows on their
  native grid; minutes of CPU
* [153. Build step 1: the four `gen_set_*` tables](todo/153-build-step-1-the-training-sets.md) — nothing exists in
  `pad/`; the query (`anneal_sketch`), the component split (`split_leak`) and the text (`nouns.captions`) do. 5.86M
  gated rows, 70% pixilart, so per-author weights; ~1-1.5 days, CPU
* [50. The train set is a cut on `reject_p` nobody has certified](todo/50-the-train-tier-has-no.md) — 5,856,918 gated
  rows, 689,823 at `reject_p` <= 0.05 (2026-10-19); the suspects listing was tried and dropped with the stage (136).
  Left: a deck under a candidate cut (bar <= 2%, ub <= 3%) and one frozen id file; an hour + ~300 cards, and 153's
  anneal table needs it now
* [86. Cut `sprite-anneal` with the taste head, and measure what it costs in
  diversity](todo/86-cut-the-sprite-anneal-set.md) — ~3h plus 200 cards; a column in 153's anneal table
* [93. There is no augmentation policy for the generator](todo/93-no-augmentation-policy-for-the.md) — the policy is
  written (`docs/generation/augmentation.md`); the transform and a paired 200-card read are 153's loader, ~2h
* [92. Generator eval has no distribution metric, no memorisation check, no human
  read](todo/92-generator-eval-has-no-distribution.md) — ~a day; it is build step 2, `pad bench gen` with
  evaluation.md's per-output table, built before any model
* [155. Reference pairs for style and character copy](todo/155-reference-pairs-for-style-and-character.md) — two of the
  four musts and the one set with no query; no `animation` group kind, OGA is 12,245 rows so asset-pack pairs have no
  source; count per provenance, then 100 cards each at a 0.80 lower bound; ~a day + ~500 cards
* [56. Animation sequences: ordered frames out of sheets and GIFs](todo/56-animation-sequences-ordered-frames-out.md) —
  the rate is measured: **150 frames/s** one frame at a time, so the corpus's 18.96M frames in 910,096 live animated
  rows is **2.9 h on the 12 E-cores**; 99.8% of frames carry a duration, and 67% are already a montage with a recorded
  grid (§ 14hn). Now the character half of 155's pairs (no `animation` group kind exists). Left: the GIF frames first,
  then the sequence table, the row detector, and the owner's 100-card check (bar 0.80)

**The rest, without the card:**

* [100. Blind re-asks in every deck, and a soft label weighted towards the newest
  answer](todo/100-blind-re-asks-in-every-deck.md) — uniform medium flip 3.7% [0.008, 0.103], cleanlab-ranked 68/74 and
  not thinning; soft labels tie, so hard stays (§ 14fn). The four answers are one axis now (`medium.pixelness`, § 14fp).
  The first 222 `--split` re-asks: half borderline, and a blind model is one step lower but within a step 59/60 (§
  14fq). Taste 3-5s are not worth training on (AUC -0.0010 [-0.0061, +0.0042]). Borderline is a negative now (owner), so
  the refit on the score is dropped; the taste model ranks true pixel art at AUC 0.864. As a 0 borderline costs the head
  AUC -0.012, so it trains on neither side; the refit beats v4 by +0.147 AUC and lands at the next medium round. Left:
  495 split cards (a larger true-vs-rest test set); ranked re-asks until they converge
* [173. Re-clean the live JPEGs whose grid the lattice test changes](todo/173-the-tolerant-grid-on-jpeg.md) — the
  detector shipped (§ 14jz); 54,930 of the first 120,000 live JPEGs change k; left: finish the scan (resumes, ~35 min
  CPU) and `pad clean --redo --ids` (hours of CPU), then the card re-embeds them
* [109. Who made this image: author claims, merges, and an author space](todo/109-who-made-this-image.md) —
  `image_author` resolves a person or game on 97.4% of live rows, 76,940 reposts flagged (§ 14fz); author head +0.024 /
  +0.057 mAP@10 (§ 14ga); title names fail the bar at 0.79 (§ 14gb), signatures at 4% (§ 14gc) and no cut makes a
  same-hand cluster (§ 14gd), so none of the three passes is booked; one handle on two sites in one copy or recolour
  family merges without a card, 424 edges (§ 14ge); left: the owner's 500 "same hand?" cards and the call on the title
  flag
* [103. A style vector: from reference images or an author's name, apart from
  content](todo/103-a-style-subspace-and-a-triplet-deck.md) — triplet deck dealt: 360 cards at `/style`, held-out
  train/middle-tier authors, arms same-author-other-content / SigLIP2 / stacked / random (`probes/style_triplets.py`).
  Left: the owner's 360 cards, then `--tally` and the author-fit subspace (~a day of CPU); decides 98's store
* [118. Objects, the top level: the subject mask's islands](todo/118-objects-the-top-level-from.md) — graded: alpha
  98/100 passes, student 78/100 does not and SAM 3 cannot lift it cheaply (§ 14he); two seam-channel runs failed
  (precision 0.20); alpha is stored (3.0M); Mask2Former learns composites (382/500), and neither a real-image fine-tune
  nor any decode or referee gets past ~82; panels kept as subject are ~9 of the 22 wrongs
* [127. The object tree: EoMT-DINOv3 with parent pointers](todo/127-object-tree-eomt-dinov3.md) — #1 of six
  architectures (docs/model-research/object-hierarchy.md); frozen probe 0.853 vs Swin 0.632; phase 1 flat on the cards5
  recipe (bar 366/400), phase 2 a parent head on compose nesting, attachments, recolour and motion parts, held-out
  joins; **phase 1 failed**: fair held 74-76 vs cards5 78 (diff ≤+3 at 95%), but joins 12/16 vs 5 and text 27/87 vs 49;
  parent pointer 0.572 (bar 0.80); the tap deck (1,087 cards, SAM 3 decoder tuned 36 -> 46 of 50) stores its taps since
  2026-10-13. Left: the owner's taps, then zero-shot against the tuned decoder on them
* [126. Text is not an object: a text class in the object model](todo/126-text-is-not-an-object.md) — lettering is cut
  as objects today; a second Mask2Former class trained on bitmap-font composites and the graded cards' text, so the
  object pass stores text regions apart; gate passed, text on 20.7% of graded cards; cards4 is its first run
* [119. Parts, named by their neighbours, then a palette-native segmenter](todo/119-parts-named-by-their-neighbours.md)
  — 300 part crops named three ways are dealt (§ 14im, deck `parts`); **next is the owner's 300 cards**, then `--tally`;
  the model waits on it
* [48. Which styles did the gates wipe out?](todo/48-does-a-tier-wipe-out.md) — read (§ 14gr): the gates empty 274
  clusters (4.2M images) and a person kept 1.1% [0.6, 1.7] of the retirements scored there, no more than where they only
  thin. Left: the owner's cards on cluster 552 (spriters, kept 5/9)
* [140. Invented content in captions: a measure, then ways to lower it](todo/140-invented-content-in-captions.md) — §
  14jj, 1,845 owner chips: out of sample the filter (noun head + judge cut, rewritten by qwen3-vl) holds on merge +
  image (0.148 -> 0.091) and mostly not on stored qwen3-vl (-0.014 [-0.056, +0.012]; § 14hy's 0.121 was the cut fitting
  its own chips); no prompt, refit head or fitted combiner moves the cut; left is step 4 for stored qwen3-vl or
  accepting its ~0.15, owner's call, and the 727 unanswered chips
* [39. Can a VLM tell an animation frame from a different sprite?](todo/39-can-a-vlm-tell-an.md) — the 54 labels the
  conversion dropped are restored; ~96 more `/pairs` verdicts, then a minute of card; a GIF's own frames do not stand in
  for them (recall 0.587 against 0.909, § 14io), and on those proved frames the instrument is at chance against
  `different` (AUC 0.475 [0.385, 0.564])
* [30. The attribute answer key and its instruments (low priority)](todo/30-the-attribute-answer-key-and.md) — the
  owner's cards, behind the more important decks; ~4,500 to the targets
* [104. Measured pixel evidence for the medium heads: across sources, and as a label
  audit](todo/104-measured-evidence-for-the-medium-heads.md) — 1, 2 and 4 done: no held-out lift for pixel (§ 14fa) or
  kind (§ 14gu, +0.004 [-0.005, +0.013] accuracy), the outline detector ties the head (§ 14fb); left: the owner's 61
  audit cards (§ 14fc)
* [117. A lossy or resampled copy is saved as a frame (low)](todo/117-a-lossy-copy-is-saved-as.md) — ~2h + 200 cards

# Needs the GPU

* [219. One model, end to end](todo/219-one-model-end-to-end.md) — paused for Colab: start one3_pyr8 (better captions)
* [221. Where the caption is lost](todo/221-where-the-caption-is-lost.md) — ladder done: real plan + palette still .087 top 5; pixels
* [222. Every word into the model](todo/222-every-word-into-the-model.md) — own captions, LLM tokens
* [218. A keeps the subject](todo/218-a-keeps-the-subject.md) — caption top5: reals 94.5%, A on real inputs 64%
* [208. The scene prior draws on-model](todo/208-scene-prior-on-model.md) — deploys at guidance 2: 56%, DINO 5.56
* [216. B's colours cooled](todo/216-b-s-colours-cooled.md) — B T 0.3: -1.80 DINO; min-p, share bias, B revises
* [217. A reads provisional colours](todo/217-colour-aware-a.md) — shape and colour together; oracle first
* [214. A on its own draws](todo/214-on-policy-a.md) — GRPO trades layout for texture; random block redraws +0.87
* [215. A coarse code that commits](todo/215-a-coarse-code-that-commits.md) — learned layout codes, oracle first
* [212. A whole-window seed for A](todo/212-a-whole-window-seed.md) — a VAE seed fitted to the real layout
* [211. A tiny A, and the hole test](todo/211-tiny-a-and-the-hole-test.md) — capacity, local drawing or whole draw?
* [213. A on its deep map, with the seed](todo/213-deep-map-training-with-the-seed.md) — deep1/chain1 were confounded
* [210. Critic-tilted draws](todo/210-critic-tilted-draws.md) — DDO on B -0.27 DINO (paired), round 2 failed; pick -0.41
* [207. A commits without hedging](todo/207-commit-without-hedging.md) — arms 1-3 closed; draft particles: owner's call
* [209. A and the scene prior together](todo/209-a-and-prior-together.md) — prior states into A lost (+0.42 DINO)
* [205. Exposure bias in the 64 px pixel model](todo/205-exposure-bias-fixes.md) — draws flatten down the raster
* [199. Scene data: the 1.95M lossless scenes the generator does not see](todo/199-scene-data-13x.md) — 146k used
* [201. L4/L2 step speed: compile, skip out-of-scene blocks](todo/201-l4-speed.md) — 0.84 s/step; bench at 199
* [200. A SigLIP2 cluster code: condition on a centroid, measure and push variety](todo/200-siglip-cluster-code.md) —
  e-means (arXiv 2611.09501) on the 2M table; cluster id as a condition, caption-to-cluster prior; sig_var/sig_spread in
  the suite since 2026-11-14; waits on REPA's 6 h
* [203. One network for L4 and L2](todo/203-one-net-two-scales.md) — VAR-style scale embedding; after 202, only if the
  two-net chain stalls
* [206. A in fewer steps: distil the 512-step chain into itself](todo/206-a-fewer-steps-self-distilled.md) — A's map
  converges, so predict the converged guess early; owner 2026-11-22: only once small scenes are solved and we scale up
* [204. L2 correction moves](todo/204-l2-correction-moves.md) — a mask plus a one-cell shift, then a gibbs fill; after
  ANY wins or ties raster
* [193. The native palette-index model: gates G1, G2, G4](todo/193-native-palette-index-gates.md) — palette-blind tokens
  (L band x hue slot), palette picked after; all palette ideas: [palette-index.md](docs/generation/palette-index.md)
* [194. Palette vocabulary, picked slot by slot](todo/194-palette-vocabulary.md) — G1 passed (DINO 0.578 / SigLIP 0.456
  without the oracle), so it waits; only for G1's remaining pixel gap, 0.583 vs 0.505, once a drawn map is near parity;
  10-min CPU snap gate first
* [220. Do the one model's draws copy training images?](todo/220-do-draws-copy-training-images.md) — not booked yet
* [195. The index model on verdicts of refitted critics](todo/195-index-model-critic-policy-gradient.md) — six variants
  (G10m-G10r: group, batch and positive-only advantages, KL to the EMA) either speckled or held the EMA at G10j within
  noise. The review (2026-11-13) found the sampler's last steps untrained: G10s (queue26, `CLEAN=2`) trains on them, and
  G10t (`PG_DENSE`, one advantage per 8x8 region) is next
* [198. G10's layout from a coarse first stage](todo/198-g10-coarse-layout-stage.md) — review point 1's cascade: a
  256-token model draws the coarse map, G10 fills detail on it; owner: after REG (queue14) if it holds at FD32 ~40,
  before 197; ceiling first on real coarse maps ; 2026-11-13 review: the real-map ceiling (G10j/G10l) moved the tell
  into the fine model, so this waits on todo/195
* [197. G10f's layout from Iris at the noisy end](todo/197-g10-iris-layout-kd.md) — review point 1: from scratch, 24 h
  is ~4M windows where DiT-S needs 100M+; Iris E[x1] at t < 0.5 as a CE term through `lik`'s Gaussian; owner: after REG
  and 198, with stored teacher targets; 1 h per-t bias gate first
* [196. G10's palette-probability head](todo/196-palette-probability-head.md) — gate passed on G10c: +35% in-between
  tones at cfg 2, lower bound above 0 (`probes/inbetween.py`); G10d; CE over palette slots in place of MSE

* [156. Build steps 3, 4 and 6: the scene LoRA on klein-4B, reference conditioning,
  handoff](todo/156-scene-lora-on-klein.md) — klein stands: `Z-Image-Edit` is unreleased (Tongyi-MAI's HF, 2026-10-19);
  scene LoRA plus a sprite arm (157's bar) and a grid snap inside the sampler; trains at 8x (6x to fit 1024; § 14jn); a
  200-step kill-gate prices the run; waits on 153 and 92

* [157. Build step 5: the sprite model, from scratch - if it can beat klein](todo/157-sprite-model-from-scratch.md) —
  x-prediction pixel-space transformer, PixelDiT and PixelU shapes both in the kill-gate, REG from `emb_image`, REPA and
  timestep-shift benches first, no phase 1; built only if it beats 156's sprite arm, whose VAE loses close-shade
  palettes (§ 14jn); waits on 153, 92 and 156, its anneal on 50 and 86
* [192. Palette completion: given some of a palette's colours, predict the rest](todo/192-palette-completion.md) — a
  masked-set model over colour tokens plus the caption learns which colours complement each other (k = 0 is zero-shot);
  157's index-per-pixel model needs a palette as input; yardstick held-out completion distance vs `pal_head`, then
  scene128

* [152. Rebuild the text run's pair cache before the next text fine-tune](todo/152-rebuild-the-text-pair-cache.md) —
  `trainpairs.npz` is half retired rows and `pad finetune` refuses it (§ 14jl); `--build` is ~80 min of card on 4.22M
  live texts, after chunking the text cache and pricing the titles. Only when a text run is booked

* [172. Re-caption the rows whose qwen3-vl input changed, if the A/B says so](todo/172-recaption-on-the-new-input.md) —
  arrivals are captioned on black and bicubic to 768 since 2026-10-22; ~160k over-cap and ~248k transparent scene rows
  are not. `probes/caption_input.py` (5 min of card, not queued: owner holds the card) decides per subset on its CI; ~13
  h + ~21 h of card

* [146. Distil Qwen3-VL-2B on the 4B's captions](todo/146-distil-the-2b-on-the-4b.md) — not booked on its own eta gate
  (2026-10-17): the 4B clears the 351k backlog in ~26 h, before the student would exist, and has 2x the heaviest day of
  scene arrivals; re-open if the pending set holds above ~450k for a week
* [98. Store the VISReg vector corpus-wide for retrieval: style and author
  neighbours](todo/98-store-the-visreg-vector-corpus-wide.md) — heads gate closed (§ 14ey), and the stacking weight
  stays 1/2 (§ 14ho: no w in [0.3, 0.7] beats it, authors +.0370 replicated); store + stage a day, ~1h15 of card, booked
  only if 103's triplets agree with authors +.037

---

**Ruled out, with numbers** — all in [docs/measured/](docs/measured/README.md):

* re-rolls, `<OD>` as a proposer, retry loops, a fourth captioner, wd-tagger or
  joycaption as label sources (§ 1, § 2);
* `bench.score_captions` as the fine-grained ruler - resolves nothing below
  0.057 and inverts the human read; its judge is Qwen3-Embedding (§ 2b, § 2c);
* one pass emitting the whole schema from the image (§ 14t), and one sighted
  call replacing four stages: -0.1233 subject (§ 14bv);
* `align.cos` or agreement as an arbitrator: 0.290 and 0.320 against the
  fixed order's 0.397 (§ 2h);
* a 0.6-4B model in place of the merge: -0.040 [-0.074, -0.006] (§ 9);
* a model-free neighbour vote: 0.412 precision at best (§ 2g);
* skipping `attrs` on the uncorroborated rows, or abstaining on subject below
  the tier boundary: those are the rows the merge is worth +0.111 on (§ 12b);
* the closed yes/no question per tag with a logprob: ~6 calls an image;
* `qwen-daily`'s prompt-cache fix: moot, no stage uses that endpoint (§ 14h);
* `hf:opengameart`'s missing per-image text as a task - no field is per-image;
  it stays a constraint on entry 7 (§ 2c, § 14m);
* projecting colour out of the `neighbours` ranking: flat at every rank,
  +0.005 [-0.027,+0.037] on a 0.464 base where the identical projection is
  worth +0.2796 on recolour retrieval (§ 14ed, § 14ee);
* retiring duplicates on a cosine cut: a third of 417,268 were not copies
  (§ 14by, § 14bz) - entry 16 replaced it.
