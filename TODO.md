# TODO

What to do next, best first. **Best is expected value per hour of work**: an
entry that lifts every stage outranks one that polishes a single one, and a
half-hour fix that stops the corpus losing data outranks a research question
worth more and costing days of card. Every entry opens with four lines, so two
can be compared without reading either:

* **Status quo** — what happens today, in numbers.
* **Improvement** — what changes, and the yardstick that decides whether it
  did. No yardstick, not ready.
* **Code ready** — yes / partial / no, and exactly what exists.
* **Time** — in the unit that binds: human hours, or hours of card.

**One entry is one file under [todo/](todo/), and this file is the ranking.**
The order of the links below is the whole ordering; the four-line header lives
in the entry. That split is what lets two of us edit different entries without
either losing the other's words, which this file's own live-count header had
already managed to do once.

Finish an entry and move its file to `todo/done/`, keeping its number; learn
something that changes its worth and move its line; rule something out and it becomes a section in
[docs/measured/](docs/measured/README.md), so nothing is re-litigated from
memory. Numbers are stable identifiers, cited from `docs/` and the code: a
promoted entry keeps its number, a missing number was spent (the table at the
end says where), and 24 and 27 were folded into entry 5.

The file is cut in two - **Runs without the card** and **Needs the GPU** -
because one 4070 holds one model and the pipeline is mid-pass most of the time.
The split is a projection of the one ordering, not a second ranking.

---

## Where this stands (2026-10-19)

* **The pipeline has drained** (2026-10-20): every stage is at 0 pending,
  `artist-focus`'s 1.42M included, and arrivals (~180/h) clear in minutes.
  What the predicates still hold back on purpose is `caption-qwen3-vl` on the
  4.31M gated non-scene rows, whose subject text is the noun head's (0.696
  against qwen3-vl's 0.728, § 14hu, unmeasured on sprites). The generator
  entries lead now.

* **The end of the pipeline is three stages, not seven** (2026-10-17). Most
  of the GPU backlog wrote text nothing read (§ 14iy): `attrs` (1.89M rows,
  10-21 days), `neighbours` and florence2 left on 2026-10-16 (done/141, 142),
  and the tagger on 2026-10-17 for `noun-tags`, which writes `content_tags`
  off the stored vector (done/143, § 14jd). What is left past the gate is
  `caption-qwen3-vl` (Qwen3-VL-4B on scene rows, § 14ja), `align` and
  `artist-focus`.
* **The gate had a hole the size of half the corpus** (§ 14hf). 3,783,316
  live rows - the largest tier - passed as `unscored`, because `_iso` dropped
  every arrival newer than its cached matrix. They were 84% of `attrs`'
  backlog, and the scored rows on the same source are 85% reject. Fixed and
  re-tiered the same day (done/120, 117 min): unscored 2,316, `attrs`' gated
  backlog 2.63M -> **638,886** (~14 days -> ~3.4). `embed-text` (retired, done/121) and the
  captioners' chunking (122, applied) are the same lane's smaller two.
* **Labels are minutes, not weeks** (§ 14hg): a card is 0.7-2.7s, and every
  owner-blocked entry together owes ~6,500 cards, ~3 hours. What binds is
  how many each deck asks for (`/label` deals style, same-hand and pair
  cards since done/123), and the half of a deck the store
  already proves needs no card (though not 39's: § 14io). Read a "Time" line in cards at
  ~1.5 s/card.
* **The corpus is 5,749,197 live** (17,443,351 rejected): pixilart 4.10M,
  spriters 1.04M. It was 8,925,027 on 2026-10-09; the reject gate has retired
  6.43M rows since 10-05, the per-source cuts on v5 among them (§ 14ie,
  § 14if). 263,044 live rows have a merged caption.
* **`tier` gates nothing and nothing writes it.** `pg.gate_sql()` stopped
  reading it on 2026-10-07 and `suspects` left `STAGES` on 10-09 (§ 14hp), so
  860,447 live rows have none. A train set is a cut on `reject_p` that nobody
  has certified (entry 50). The stage is gone from `pg.PENDING` too, with
  its index, its tier writers and its round loop (done/136, § 14ii).

The notes from 2026-09-27 below still hold except where the lines above
replace their numbers.

* **Every head is limited by its labels, not its vector** (§ 14ey: the
  seventh representation change inside ±.002). So the labelling itself is now
  the top of the list. The scheduler (99, done) serves the SEEN four first,
  because they are the heads still climbing (§ 14ez); reject, pixel art, kind
  and pref are flat. Blind re-asks turn label noise into a number (100). The owner
  treats the old medium answers as noisy; they are re-asked first.
* **The generator's conditioning is content, style, palette, medium,
  perspective and mood, each as a clean part of the embedding.** Content
  (101, 102; a linear span or a nonlinear head of the image is ruled out, § 14fd, § 14fe) and style
  (103) build on the axis catalogue (§ 14ff: colour, medium, dither, aa,
  perspective and bg are stored bases; the flip is not an axis);
  VISReg's corpus-wide store (98) waits on 103's style eval.
* **The corpus was 5,032,125 live (2026-09-27).** Three rules have retired most of what
  arrived: the medium gate at 0.5 (1,786,603, § 14ej), the v4 reject gate
  over the whole corpus (3,251,999, entry 96) and head77's top 20% (374,875
  with families, § 14en), besides 683,307 proved duplicates. Pixilart is
  3.02M of the live rows and spriters 1.42M.
* **What was retired is read far less than what was kept.** v4's retirements
  are now read (990 cards, § 14fl): v4 could not rank its own mistakes, and
  v5 replaced it on 2026-09-29. The medium gate runs daily since 2026-10-22
  at 0.46% loss against 5%; its denominator still predates `borderline`, which
  is a tenfold margin away from mattering (todo/done/76).
* **The captioners are told things now** - the layout of a montage (§ 14ew)
  and the kind head's medium (§ 14ex) - so the kind head's weak kinds are
  written into captions. Entry 13's kind strata do not fix that: their
  labels buy nothing a kind label from elsewhere does not (§ 14iv).
* **The generator is next** (2026-10-19): every stage but `artist-focus` is at 0
  pending, so 153 (the sets) and 92 (the bench) head the list, and 50, 86,
  93 and 155 are their parts. Phase 1 is dropped (done/154). klein trains at
  8x (done/158, § 14jn); 156 and 157 are the models, and 157 is built only if it
  beats 156's sprite arm.
* **The instruments** (5, 14, 17, 30, 39) are labelling budgets with no
  consumer asking; they sit low until one does.

**The method lessons, one line each** (each cost a wrong conclusion or a
booked pass):

* Split by source or class before quoting a difference (§ 14af, § 14ah, § 14ai).
* Ask a kill-gate of a few hundred rows before booking the pass (§ 14u, § 14ah).
* Read the card while the stage runs (§ 14f, § 14g).
* A single-process bench of a CPU stage is a floor, 1.4x low twice (§ 14am).
* A phase that prints nothing is a phase nobody measures (§ 13c, § 10b, § 10c).
* A hand-labelled queue is its own residue, not a clean population (§ 14bk, § 14bl).
* A bar without its bound is decoration, and a perfect run is where a point
  estimate misleads most (§ 14bh).
* Re-derive a pre-registered bar when the population under it changed: 23
  pairs became 54 and "clears chance" became "clears the majority" (§ 14cg).
* A filter on a column an audit wrote is only as complete as the audit; where
  a proof is cheap, filter on the proof (§ 14ci).
* A pending set over the columns a stage *writes* is only resumable while its
  *inputs* are immutable: the re-embed left `stats.notpix` wrong on 28.5% of
  rows and unable to re-pend (§ 14de).
* Read the row before pricing a probabilistic join. The snapshot had held the
  path since the day it was written, and a 70.5% fingerprint was specified,
  measured and nearly booked around a field nobody re-read (§ 14cp).

# Runs without the card

**The generator, build steps 1-2, first** (2026-10-19): the pipeline has drained, so the critical path is the training sets and the bench, in [build order](docs/generation/build-order.md).


* [186. Efficient adjoint matching on a frozen-feature reward](todo/186-eam-frozen-feature-reward.md) — the one route that fixes both failure classes (surrogate gradient, bad reward shape); SigLIP's gap is a mean offset a linear reward reaches, DINO's half is not; base is the guided teacher (distillation missed its gate), trainer written, head fitting
* [188. Contrastive flow matching](todo/188-contrastive-flow-matching.md) — the cheapest way to pay for prompt-specific draws without guidance: the velocity under a row's caption is pushed off the one under a shuffled caption; no reward to game; after the distillation's verdict
* [187. The finish's colour count and chroma, for the distilled sampler](todo/187-finish-colour-count-and-chroma.md) — the cfg 1 student finishes at 0.72x the reals' chroma and median 23 colours against 34.5; chroma 1.0 first, then twins merged by shape not distance, then the palette head learns the count (and a transparent slot)
* [185. Discriminator guidance on the deploy sampler's noisy state](todo/185-discriminator-guidance-noisy-state.md) — done as a probe: a caption-agnostic head buys SigLIP by dropping the prompt, the caption-aware one is too weak; 3/6 is the guidance peak both ways; the distillation to cfg 1 is running, then the critics' held-out AUC
* [184. Student objects: elicit or teach?](todo/184-student-objects.md) — the coarse layout ties Iris, the objects do not (R@1 -0.41 vs SANA's start); best-of-16 and a synthetic-data gate pick RL, synthetic data or a SANA conversion
* [183. Student DUO: reach Iris DUO hour 18 with the 97M student](todo/183-student-duo.md) — running: 8 steps from noise, G every step, Iris's two critics and controller; Iris stopped at hour 18 as the target
* [180. DUO: the scene LoRA against two live critics](todo/180-duo-two-live-critics.md) — stopped at hour 18 (pixel_ens 0.695, siglip 0.607, kid 0.009 with twin 3), now the target for 183
* [181. Quality anneal: DUO's critics shown only the best reals](todo/181-quality-anneal.md) - gated on 180 reaching the floor; then the critics learn only the quality gap
* [182. OCR loss on the caption's quoted text](todo/182-ocr-text-loss.md) - low priority (owner): DUO draws lettering as glyph soup; a recogniser's CTC loss through the rollout; gated on 180
* [177. A vocabulary of artists' patches: solve the seams](todo/177-patch-vocabulary-seams.md) — owner (2026-10-29): T5/T6 give a palette-free token alphabet (owner's fixed patterns + role-coded colours): 0.055 tokens + 0.04 palette pointers per px, exact; T4 closes retrieval as an output stage (deploy rebuilt 0.906 SigLIP > 0.869 drawn); T7 learned renderer fails (reals 0.972, deploy 0.987); output stages closed
* [175. Moonshots: change what the generator learns from, not how it samples](todo/175-moonshots-change-the-regime.md) — owner (2026-10-29): stop tuning; M1 killed, retrieval alone beats every generator so novelty joins the bar; M3 dead; M2's gates fail: rank 128 overfits and 1.6x rows ties (2026-10-30), so a rented fine-tune on this data is not worth asking for
* [174. The small student: shape C, distilled from Iris, then the corpus](todo/174-shape-c-student-distilled-from-iris.md) — owner's choice (2026-10-23): checks -> upgrades -> Iris KD -> corpus; five ~1 h arms queued, scored on `scene128` against Iris tmu1 (0.69 / 0.92)
* [170. ADT: adversarial tuning on rollouts, frozen DINOv2 critic](todo/170-discriminator-guidance.md) — closed: ADT flat, Iris tokens and every frozen DINO/CLIP head miss SigLIP's within-fake ranking (best-of-4 0.794 against the bound 0.754)
* [171. Potts re-assignment: the soft share is the palette's, not the model's](todo/171-potts-reassignment.md) — k-means spends the budget on gradients (soft 0.25-0.53 against 0.096); an ICM pass on the image's own palette brings soft/iso/edge/run to the reals' offline; chain-v samples CFG 1-2 raw to apply it to, minutes of CPU per arm
* [168. CFG 3 oversaturates, and saturation is most of what the pixel critic reads](todo/168-cfg-oversaturation.md) — chroma x0.8 takes DDO r1 to pixel 0.467 / SigLIP 0.500, both inside the floor at n = 64, R@1 0.953; certify at n = 256 with the factor fixed, and fix the cause with APG eta 0 at the best CFG ratio (chain-guide, queued, with FDG and CFG_T arms); chain-v, ~2 h of card ([read](docs/generation/why-guidance-works.md))
* [161. The matched bench cannot certify a pass](todo/161-bench-that-can-certify-a-pass.md) — bench256 is built (floor pixel 0.430 / SigLIP 0.475, ±0.05); adds the named-stats critic (0.77 where the CNN reads 0.47), PRDC recall and TOST; scores 168's run, CPU
* [167. DDO: train the LoRA on its own samples, with MSE as the discriminator](todo/167-ddo-on-the-iris-lora.md) — closed as a lever: round 2 bought nothing at tau 1e-3 or 5e-3, nor on scenes (§ 14kh; the fake term saturates because the fakes are separable); W and the scene LoRA stay round 1
* [169. Dither on request: the ordered projection when the prompt asks](todo/169-dither-on-request.md) — dither rho +0.24 [-0.01, +0.44]; `dith` arm per prompt tag; ~25 min of card after 168
* [165. A stronger whole-image critic as the final exam](todo/165-whole-image-final-exam.md) — after 161 certifies a tie: non-linear whole-canvas critics + owner A/B; the named-stats critic is its first member; ~2 h CPU
* [163. Hybrid: Iris composes, the MaskGIT refiner draws the detail](todo/163-discrete-refiner-on-detail-targets.md) — demoted behind DDO: fallback for texture if 170 fails, ~2 h of card
* [166. Adversarial distillation to a few-step sampler](todo/166-adversarial-few-step-distillation.md) — 170 (b) is its multi-step form and goes first; last resort before 157
* [164. LoRA rank and the last blocks](todo/164-lora-capacity.md) — demoted: chain-r's ladder closes on real inputs, so capacity is not the binding limit; reopen only if a later ladder opens at some t
* [159. Dithered GIFs sit on the wrong grid: the rule is in `clean`, the live rows are not re-cleaned](todo/159-dithered-gifs-sit-on-the-wrong-grid.md) — `clean.dither_grid` ships (§ 14ju: 0.090 of reddit/itch 200+ colour GIFs on their grid, 0/400 pixeljoint); one `pad clean --redo` puts ~1,670 of 18,515 live rows on their native grid; minutes of CPU
* [153. Build step 1: the four `gen_set_*` tables](todo/153-build-step-1-the-training-sets.md) — nothing exists in `pad/`; the query (`anneal_sketch`), the component split (`split_leak`) and the text (`nouns.captions`) do. 5.86M gated rows, 70% pixilart, so per-author weights; ~1-1.5 days, CPU
* [50. The train set is a cut on `reject_p` nobody has certified](todo/50-the-train-tier-has-no.md) — 5,856,918 gated rows, 689,823 at `reject_p` <= 0.05 (2026-10-19); the suspects listing was tried and dropped with the stage (136). Left: a deck under a candidate cut (bar <= 2%, ub <= 3%) and one frozen id file; an hour + ~300 cards, and 153's anneal table needs it now
* [86. Cut `sprite-anneal` with the taste head, and measure what it costs in diversity](todo/86-cut-the-sprite-anneal-set.md) — ~3h plus 200 cards; a column in 153's anneal table
* [93. There is no augmentation policy for the generator](todo/93-no-augmentation-policy-for-the.md) — the policy is written (`docs/generation/augmentation.md`); the transform and a paired 200-card read are 153's loader, ~2h
* [92. Generator eval has no distribution metric, no memorisation check, no human read](todo/92-generator-eval-has-no-distribution.md) — ~a day; it is build step 2, `pad bench gen` with evaluation.md's per-output table, built before any model
* [155. Reference pairs for style and character copy](todo/155-reference-pairs-for-style-and-character.md) — two of the four musts and the one set with no query; no `animation` group kind, OGA is 12,245 rows so asset-pack pairs have no source; count per provenance, then 100 cards each at a 0.80 lower bound; ~a day + ~500 cards
* [56. Animation sequences: ordered frames out of sheets and GIFs](todo/56-animation-sequences-ordered-frames-out.md) — the rate is measured: **150 frames/s** one frame at a time, so the corpus's 18.96M frames in 910,096 live animated rows is **2.9 h on the 12 E-cores**; 99.8% of frames carry a duration, and 67% are already a montage with a recorded grid (§ 14hn). Now the character half of 155's pairs (no `animation` group kind exists). Left: the GIF frames first, then the sequence table, the row detector, and the owner's 100-card check (bar 0.80)

**The rest, without the card:**

* [100. Blind re-asks in every deck, and a soft label weighted towards the newest answer](todo/100-blind-re-asks-in-every-deck.md) — uniform medium flip 3.7% [0.008, 0.103], cleanlab-ranked 68/74 and not thinning; soft labels tie, so hard stays (§ 14fn). The four answers are one axis now (`medium.pixelness`, § 14fp). The first 222 `--split` re-asks: half borderline, and a blind model is one step lower but within a step 59/60 (§ 14fq). Taste 3-5s are not worth training on (AUC -0.0010 [-0.0061, +0.0042]). Borderline is a negative now (owner), so the refit on the score is dropped; the taste model ranks true pixel art at AUC 0.864. As a 0 borderline costs the head AUC -0.012, so it trains on neither side; the refit beats v4 by +0.147 AUC and lands at the next medium round. Left: 495 split cards (a larger true-vs-rest test set); ranked re-asks until they converge
* [173. Re-clean the live JPEGs whose grid the lattice test changes](todo/173-the-tolerant-grid-on-jpeg.md) — the detector shipped (§ 14jz); 54,930 of the first 120,000 live JPEGs change k; left: finish the scan (resumes, ~35 min CPU) and `pad clean --redo --ids` (hours of CPU), then the card re-embeds them
* [109. Who made this image: author claims, merges, and an author space](todo/109-who-made-this-image.md) — `image_author` resolves a person or game on 97.4% of live rows, 76,940 reposts flagged (§ 14fz); author head +0.024 / +0.057 mAP@10 (§ 14ga); title names fail the bar at 0.79 (§ 14gb), signatures at 4% (§ 14gc) and no cut makes a same-hand cluster (§ 14gd), so none of the three passes is booked; one handle on two sites in one copy or recolour family merges without a card, 424 edges (§ 14ge); left: the owner's 500 "same hand?" cards and the call on the title flag
* [103. A style vector: from reference images or an author's name, apart from content](todo/103-a-style-subspace-and-a-triplet-deck.md) — triplet deck dealt: 360 cards at `/style`, held-out train/middle-tier authors, arms same-author-other-content / SigLIP2 / stacked / random (`probes/style_triplets.py`). Left: the owner's 360 cards, then `--tally` and the author-fit subspace (~a day of CPU); decides 98's store
* [118. Objects, the top level: the subject mask's islands](todo/118-objects-the-top-level-from.md) — graded: alpha 98/100 passes, student 78/100 does not and SAM 3 cannot lift it cheaply (§ 14he); two seam-channel runs failed (precision 0.20); alpha is stored (3.0M); Mask2Former learns composites (382/500), and neither a real-image fine-tune nor any decode or referee gets past ~82; panels kept as subject are ~9 of the 22 wrongs
* [127. The object tree: EoMT-DINOv3 with parent pointers](todo/127-object-tree-eomt-dinov3.md) — #1 of six architectures (docs/model-research/object-hierarchy.md); frozen probe 0.853 vs Swin 0.632; phase 1 flat on the cards5 recipe (bar 366/400), phase 2 a parent head on compose nesting, attachments, recolour and motion parts, held-out joins; **phase 1 failed**: fair held 74-76 vs cards5 78 (diff ≤+3 at 95%), but joins 12/16 vs 5 and text 27/87 vs 49; parent pointer 0.572 (bar 0.80); the tap deck (1,087 cards, SAM 3 decoder tuned 36 -> 46 of 50) stores its taps since 2026-10-13. Left: the owner's taps, then zero-shot against the tuned decoder on them
* [126. Text is not an object: a text class in the object model](todo/126-text-is-not-an-object.md) — lettering is cut as objects today; a second Mask2Former class trained on bitmap-font composites and the graded cards' text, so the object pass stores text regions apart; gate passed, text on 20.7% of graded cards; cards4 is its first run
* [119. Parts, named by their neighbours, then a palette-native segmenter](todo/119-parts-named-by-their-neighbours.md) — 300 part crops named three ways are dealt (§ 14im, deck `parts`); **next is the owner's 300 cards**, then `--tally`; the model waits on it
* [48. Which styles did the gates wipe out?](todo/48-does-a-tier-wipe-out.md) — read (§ 14gr): the gates empty 274 clusters (4.2M images) and a person kept 1.1% [0.6, 1.7] of the retirements scored there, no more than where they only thin. Left: the owner's cards on cluster 552 (spriters, kept 5/9)
* [140. Invented content in captions: a measure, then ways to lower it](todo/140-invented-content-in-captions.md) — § 14jj, 1,845 owner chips: out of sample the filter (noun head + judge cut, rewritten by qwen3-vl) holds on merge + image (0.148 -> 0.091) and mostly not on stored qwen3-vl (-0.014 [-0.056, +0.012]; § 14hy's 0.121 was the cut fitting its own chips); no prompt, refit head or fitted combiner moves the cut; left is step 4 for stored qwen3-vl or accepting its ~0.15, owner's call, and the 727 unanswered chips
* [39. Can a VLM tell an animation frame from a different sprite?](todo/39-can-a-vlm-tell-an.md) — the 54 labels the conversion dropped are restored; ~96 more `/pairs` verdicts, then a minute of card; a GIF's own frames do not stand in for them (recall 0.587 against 0.909, § 14io), and on those proved frames the instrument is at chance against `different` (AUC 0.475 [0.385, 0.564])
* [30. The attribute answer key, and the instruments to score against it (low priority)](todo/30-the-attribute-answer-key-and.md) — the owner's cards, behind the more important decks; ~4,500 to the targets
* [104. Measured pixel evidence for the medium heads: across sources, and as a label audit](todo/104-measured-evidence-for-the-medium-heads.md) — 1, 2 and 4 done: no held-out lift for pixel (§ 14fa) or kind (§ 14gu, +0.004 [-0.005, +0.013] accuracy), the outline detector ties the head (§ 14fb); left: the owner's 61 audit cards (§ 14fc)
* [117. A lossy or resampled copy is saved as a frame (low priority)](todo/117-a-lossy-copy-is-saved-as.md) — a JPEG side on 0.43% of live suspect edges and a same-aspect resample on 2.2%; a tolerant test is easy, the labels are not (a third tap state on group cards). ~2h + 200 cards

# Needs the GPU

* [156. Build steps 3, 4 and 6: the scene LoRA on klein-4B, reference conditioning, handoff](todo/156-scene-lora-on-klein.md) — klein stands: `Z-Image-Edit` is unreleased (Tongyi-MAI's HF, 2026-10-19); scene LoRA plus a sprite arm (157's bar) and a grid snap inside the sampler; trains at 8x (6x to fit 1024; § 14jn); a 200-step kill-gate prices the run; waits on 153 and 92

* [157. Build step 5: the sprite model, from scratch - if it can beat klein](todo/157-sprite-model-from-scratch.md) — x-prediction pixel-space transformer, PixelDiT and PixelU shapes both in the kill-gate, REG from `emb_image`, REPA and timestep-shift benches first, no phase 1; built only if it beats 156's sprite arm, whose VAE loses close-shade palettes (§ 14jn); waits on 153, 92 and 156, its anneal on 50 and 86

* [152. Rebuild the text run's pair cache before the next text fine-tune](todo/152-rebuild-the-text-pair-cache.md) — `trainpairs.npz` is half retired rows and `pad finetune` refuses it (§ 14jl); `--build` is ~80 min of card on 4.22M live texts, after chunking the text cache and pricing the titles. Only when a text run is booked

* [172. Re-caption the rows whose qwen3-vl input changed, if the A/B says so](todo/172-recaption-on-the-new-input.md) — arrivals are captioned on black and bicubic to 768 since 2026-10-22; ~160k over-cap and ~248k transparent scene rows are not. `probes/caption_input.py` (5 min of card, not queued: owner holds the card) decides per subset on its CI; ~13 h + ~21 h of card

* [146. Distil Qwen3-VL-2B on the 4B's captions](todo/146-distil-the-2b-on-the-4b.md) — not booked on its own eta gate (2026-10-17): the 4B clears the 351k backlog in ~26 h, before the student would exist, and has 2x the heaviest day of scene arrivals; re-open if the pending set holds above ~450k for a week

* [98. Store the VISReg vector corpus-wide for retrieval: style and author neighbours](todo/98-store-the-visreg-vector-corpus-wide.md) — heads gate closed (§ 14ey), and the stacking weight stays 1/2 (§ 14ho: no w in [0.3, 0.7] beats it, authors +.0370 replicated); store + stage a day, ~1h15 of card, booked only if 103's triplets agree with authors +.037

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

**Where the spent numbers went:**

| # | What it was | Landed |
|---|---|---|
| 0 | Recaption the five weakest slices with qwen3-vl | § 2i, § 14t — +0.091 pooled, predicted to three places |
| 1 | Fine-tune the embedder on our own pairs | § 4–4c, § 14ax, § 14ba, § 14bc, § 14bi — text half saturated; image half became 36 and 37 |
| 8 | Cut `attrs` rows by tier | § 12b, § 14ai — dead: the merge earns its call on exactly those rows |
| 9 | Report the caption server's abort upstream | § 14s — fixed upstream a day after our build |
| 14 | The ruler: ~1,000 verdicts a captioner | § 14gx — closed: 2 and 4 closed without it, and 17 was answered by a measurement instead |
| 17 | How a recolour gets its caption | § 14ha, § 14hb — C by filter plus the member's own diff tags, tying A for no card; `variants.captions` |
| 18 | wd-tagger was fed RGB | § 14d, § 14e, § 14i, § 14j — re-tagged; right colours, same subjects |
| 19 | Read the card while `attrs` runs | § 14g — 9.2x, and the entry's own fix was the wrong one |
| 20 | Conditional llama-swap unload | § 14aa — 3.54s a chunk, 1.50%, deployed |
| 22 | Re-embed `emb_image` as one encoder | § 14l, § 14v, § 14w, § 14y |
| 23 | wd-tagger's confidence as a verifier feature | § 14u — 0.3382, a frequency prior |
| 25 | Rank a verifier with no human labels | § 14p — the true tag against a stolen one |
| 26 | The neighbour vote | § 14z — +0.078 |
| 29 | A per-tag calibration deck | § 14ao — `/label?q=tags` |
| 31 | The two sheet sources with `sheet = 0` | § 14ag — two unrelated bugs |
| 32 | A deterministic dither detector | § 14al, § 14at — `stats.dither` |
| 33 | Repair the grain-overlay images | § 14ay — declined: 91 repairable |
| 34 | Re-clean the rows the grid detector damaged | § 14bd, § 14bf — 222,804 changed, 518,374 captions retired |
| 35 | Walk the reject-like deck | § 14cf, § 14ck — 91 of the top 100 rejected [0.836, 0.958] |
| 36 | Ask a stage whether `emb_pixel_img` is better | § 14bg — retrieval blind, `dupes` 0.4505 -> 0.8393 |
| 75 | The 1.43M cells are retired and their bytes purged | § 14ea — 722,959 files, 41.5 GB freed |
| 74 | Sheets stay whole: delete the cut, keep the grid | § 14ea — 32.8 rows/s against 23.2, 0 rows inserted |
| 81 | Learn the content subspace from caption labels | § 14fd — every reading ties random; content comes from text, not a span of `emb_image` |
| 105 | A nonlinear content head | § 14fe — +0.016 cos on the ridge, no retrieval gain; a shuffled head ties it |
| 106 | Canvas fill and backdrop | § 14fg — blind second labeller kappa 0.730; student masks 110/150 against ToonOut 106/150 |
| 90 | REPA needs per-patch targets | § 14fi — `emb_image` serves REG only; a small DINO on the fly is ≤3.3% of a 300M DiT step, SigLIP2 @384 is 52%, a cached grid is dominated; the alignment bench stays in build step 5 on a shortlist |
| 89 | CFG's unconditional branch and aspect buckets | § 14fh - a 10% whole-condition drop and prose by length in `conditioning-text.md`; s² stages with 4-6 buckets admit +7.6% of the train tier, fill barely moves |
| 82 | The axis catalogue | § 14ff — five clean axes and bg stored in `STORE/axes/v1.npz`; the flip fails survival (-0.026 recolour) |
| 95 | Do the models read a montage as well as its cells? | § 14ev, § 14ew — whole wins or ties at 1/15 the cost; the captioners are now told the layout and a clear background |
| 38 | Re-cut the sheets the grid detector mis-cut | § 14bo–§ 14bx — 0 stale cells left |
| 40 | Collapse the ensemble into one qwen3-vl call | § 14bv — -0.1233 subject |
| 42 | Eagle2.5 as a stage below 32px | § 14ch — declined: the merge gains +0.037 [-0.005, +0.079], not clear of zero |
| 45 | Take the combined rule's round loop to certification | § 14cs-§ 14dc — v31 certified on two looks, 516,479 retired |
| 47 | How often does a person agree with their own answer? | § 14cw, § 14cx — stricter over time; re-asks feed a soft label |
| 49 | Fine-tune an image model for the suspects head | § 14cv — the LoRA fine-tune of the tower loses |
| 51 | One model for every per-image judgement, on stored SigLIP2 | § 14df — no task gains from another's labels; the shared MLP loses reject by 0.0055 |
| 53 | `notpix` recomputes a column `medium` already has | § 14de — 1.2e-07 apart; the stage is retired and the stale column repaired |
| 88 | Near-binary alpha on lossless files | § 14fj — 0.0665 [0.0560, 0.0783] of the train tier's transparent files; the export thresholds those at 128, `clean` unchanged |
| 87 | Grids off the corner | § 14fk — 0.0260 [0.0186, 0.0354] of full-size rows; lossless fixed exactly (`features.grid`), lossy offset search overshot 29% and was not adopted; corpus scan moved 23,187 lossless rows (0.0041); those, lossless WebPs and parked rows re-cleaned |
| 64 | `clean`'s PNG compression level | § 14dt — the wrong knob: lossless WebP is 0.34x *and* faster to read, and 71% of `derived/` should not have existed at all |
| 54 | `browse.py` is one module for eleven views | no § — it buys no measurement: five modules plus `pad/static/*.js`, 25 views rendered byte-identical before and after |
| 55 | `dither` and `aa` as one stage | § 14dd — 1.35x, identical answers; shipped as `pixels` |
| 52 | DINOv3-S on unscaled pixels, frozen and nested LoRA | § 14dh — LoRA ties frozen on every task, its heads lose; frozen +0.0009 pixel-art AUC; not adopted |
| 4 | Promote `neighbours` to a primary source | § 14di — -0.164 [-0.217, -0.114] against `merged` where it fires; last resort stays |
| 15 | What a merge call has to cost | § 14dj — literals first 1.12x and +0.023 subject, shipped; the schema split 1.19x at -0.011, declined |
| 2 | Which Florence-2 task token? | § 14dk, § 14do — `<CAPTION>` ties alone at 1.6x, but the merge loses -0.026 [-0.046, -0.008] from it; the detailed token stays |
| 12 | Raise the wd-tagger cut to 0.50 | § 14dg, § 14dm — declined 2026-09-15: 0.50 drops a quarter of the shipped tags and three in four of those are right; 0.35 stays |
| 37 | Cut the corpus over to `emb_pixel_img` | § 14dl, § 14dn — declined 2026-09-15: no per-image head moves, and the one gain (a tenth of the false duplicate suspects at `VETO` 0.997) does not buy ~6.1h of card plus a `dupes` re-score. The adapter stays in `STORE` |
| 59 | Answer the medium gate's cards and retire what they bound | § 14dp — 104/104 not pixel art, lb 0.965; 16,439 retired, only the population the cards were drawn from |
| 60 | Scraper yield per source | § 14dp — every source clears 100 gated/h but Pixilart (384/h, a quarter of a page new); rate limits now cool the whole host, and `pad status` reads it daily |
| 61 | Scrapers never retried a transient failure, and walked past zips | § 14dq — `seen.err` + `pad scrape retry` a day later; zips land per member; Pixilart 3.0x on curl_cffi |
| 62 | `embed-image` starves while llama-server holds the card | § 14dr — the card reading busy hid every card-hungry stage, so `_evict_llm` never ran; `step` now takes back a card our own LLM holds |
| 73 | The Postgres redesign's three missed yardsticks | § 14ft — the gate in the index predicate (27ms/25,895 buffers -> 0.3ms/8 buffers) and `scoring()` 66.2s -> 0.50s with the detail page's outlier panel at 0.007s both clear their bars; `?q=knight` is 12.05s -> 0.62s against a 0.5s bar, 19x and still short, with the residual bounded and named. `dash_rows` 4.34s -> 2.13s. The fourth (`measure` 1.06x) stays unsettleable |
| 63 | The pipeline's lanes, chunks and per-image costs for a 10k images/min scrape | § 14dr — four lanes with round-robin in the CPU pair, `medium` off the card, 14 pool workers, 8-chunk calls, `stats` 2.05x on OpenCV's median |
| 84 | Tell the captioner the medium | § 14ex — shipped: non-pixel images called pixel art 0.805 -> 0.249; "do not name it" frees the opening and buys no subject, -0.014 [-0.044, +0.017] |
| 99 | `/label`'s default deck serves the most label-starved question | § 14ez — the SEEN four still climb and get targets (viewpoint 2,439, outline 1,501, edges 1,956, dither 1,934); reject, pixel art, kind and pref are flat and leave the default deck (`browse_label.QUEUE`) |
| 43 | A rule that may reject without asking | § 14cl-§ 14dc — v9 and v31 certified on two looks; the standing rules are now entries 96 and 76 |
| 46 | Push v36's train tier to its ceiling | closed 2026-09-25, superseded: at most 2% of a population 295k of which is still live, and the gates replaced the loop |
| 66 | The GIF montage in `clean` | § 14ea, § 14ev — 471,835 montages written; the heads read them at least as well as their frames |
| 67 | Refit the taste model and score it per class | § 14el, § 14em — an ordering, not a classifier: 3.8x on the top decile, never predicts a 5 |
| 77 | A reject head trained on every retired row | § 14en — head77's top 20% retired, 89.2% bad |
| 83 | Rerank captions by the content-only cosine | § 14eh — the rerank works; the content-only half is chance |
| 96 | Read what the v4 gate retired | § 14fl — 990 blind cards; v4 ranks its own retirements at AUC 0.47, v5 0.77; v5 armed 2026-09-29, `bulk:` answers never train, v6 not adopted |
| 97 | Snow spares art under grain and drawings on static | § 14fm — `spared` keeps all 7 known art pieces; 0/200 of what is still flagged scored 4-5; applied 2026-09-29 (79 retired) under the owner's five-score reading |
| 68 | How many preference scores are enough | § 14fx — 2,441 uniform cards, every bin within +-0.02 (1,875 needed); the re-ask half became entry 100 |
| 91 | The train/eval split leaks | § 14fy — 10.09% [9.99%, 10.20%] of eval has a relative in train; the component split is in `data-selection.md` |
| 108 | Calibrate the noun head on the human chip answers | § 14gg — per-noun calibration is blind to the pair yardstick; a combiner on corpus signals is +0.004 [-0.002, +0.011], with the teacher +0.032 (entry 116) |
| 116 | qwen3-vl on the noun head's shortlist | § 14gi — top 10 adds +0.014 [+0.002, +0.026], short of +0.02; top 50 clears it at ~88 days of qwen3-vl |
| 112 | Blend the noun head with `pixel_nouns` zero-shot | § 14gl — +0.005 [-0.008, +0.020] at a=0.25 picked on held rows; not adopted |
| 115 | Where the noun head's gap to qwen3-vl lives | § 14gg, § 14go — paired gap +0.016 [-0.011, +0.044]; the owner re-answering blind beats the teacher as a yes/no by +0.129 [+0.036, +0.240], so labels do not cap the deck |
| 107 | `stats.dither` scores every 1-bit image 0 | § 14gn — 3x3 patches with no limit at <=4 colours: AUC 0.977 against 0.576 on a fresh banded deck; > 0 is a rank, not a tag |
| 111 | Search through `emb_pixel_nouns`' text tower | § 14gh — recall@10 +0.045 on captions, +0.026 on noun phrases; `embed.search` swapped 2026-10-03 |
| 113 | Content tags for nouns outside the 2,000 | § 14gm — precision@50 0.848 [0.800, 0.890], +0.122 over `pixel`; a top-k query through 111's search, not a stored tag |
| 94 | SigLIP2 squashes a non-square sprite; NaFlex retired untested | § 14gp — killed: pad -0.0032 [-0.0136, +0.0071], NaFlex aligned -0.0039 [-0.0168, +0.0084] top-1 on 1,549 non-square family images; NaFlex's square-asset win is one set of three |
| 102 | Do the captioners and SigLIP2 fail on the same images? | § 14gq — yes: `merged` x noun head OR 4.5 [3.9, 5.3], a caption-blind reading 1.6 of a 2.3 ceiling; qwen3-vl the complementary witness (0.69), no small-sprite concentration |
| 85 | The dashboard is 3.8s a load | § 14gs — `/` 6.1-6.4s (the corpus grew) -> 0.38s warm, ~2s cold; `/labels` 0.4s; `/label` first fetch 0.4s and tally 0.6s; `pending_counts` stays live |
| 101 | A content tagger from caption nouns, with a chip deck to score it | § 14fd, § 14fr, § 14fv, § 14gf, § 14gv — noun heads on qwen3-vl's P(yes) 0.825 pair AUC beat wd (0.726) and entry 5's ensemble (0.788, -0.037 [-0.060, -0.013]); the image-vector route is spent, open vocabulary went to 110's text tower |
| 5 | `verify-tags`: the ensemble with the neighbour vote | § 14p, § 14z, § 14gv — 0.8038 on the negative control, but dominated on the chip deck by the noun head (-0.030 [-0.052, -0.006] even refit there); never had a consumer |
| 110 | A text tower that scores any noun | § 14gf — zero-shot 0.804 on never-trained nouns, +0.258 over `pixel`; read by `pad search` (111) and, as a top-k query, the tag for any noun outside the 2,000 (113) |
| 114 | Joint image+text tower training | § 14gw — killed: one alternating step (110's text LoRA on `pixel_content2`'s vectors) ties `pixel_nouns`, +0.001 [-0.011, +0.011] against a +0.02 bar; the towers co-adapt to the same deck level |
| 16 | Duplicates worked last; a person's cut and groups | § 14gt, § 14gy — closed: no original waits behind a suspect; `/pairs?draw=groups` writes star verdicts and `frames` groups, and `settings.dupe_cut` is read live by `last()`; 653,257 live suspects after the rescore |
| 78 | A domain embedder: VISReg plus a SigLIP2 map | § 14ey — 70,600-step run; heads +.0018 pixel AUC only, not adopted; stacked +.037 [+.033, +.041] mAP@10 on held-out authors, so storing it is entry 98 |
| 79 | Feed the captioner the content half of the embedding | § 14ex, § 14fd — ruled out: the opening was not holding the subject back (-0.014 [-0.044, +0.017]), and the subtractive span is no better than the stored vector on content (KnownWorld ≤ +0.000, neighbours ≤ +0.016) |
| 124 | Stop a cohort deck when its interval has decided the question | § 14hi — dropped: the stop agrees with the full deck on 4/4 finished bar-bearing cohorts, but saves 141/2,236 cards, 6.31% [5.33%, 7.39%], under the 10% that drops it, and the two cohorts holding the most cards never stop |
| 69 | Decompose the preference score into what it is made of | § 14hj — 1 of 7,255 labelled pref cards carries an `attrs` facet, so the decomposition is out-of-sample; best facet 5.8% [5.8, 11.0] of the size-adjusted variance, >= 89% unattributable, re-ask self-agreement 0.131 [0.069, 0.200] = 26% of entry 68's 0.5 bar |
| 65 | A purged rejection cannot be restored from its url | § 14hk — 13.5% [0.091, 0.190] of the tier's urls serve their own bytes, 94.2% of the tier has no file, and `manual_review` is out of `purge.REVIEW` |
| 138 | `caption-wd-tagger` leaves 30% of the card idle | § 14hq — 38.7 -> 57.4 img/s, card 66% -> 93%: the pending select sorted the whole backlog per call (13.1s -> 56ms, revision 0016), the write sat on the card's thread and the decode read-ahead was 8 under a batch of 32; the copy to the card is worth <= 1.2% |
| 130 | Nothing watches the disk, and nothing purges on its own | § 14ig — scrapers park under 100 GB free (0 landed and the reason printed with the floor set above free space), `./status.py` prints free space and days to the floor (154.1 GB/day gross, 12 days), `pad-purge` runs the gate and review tiers daily with one unlabelled row in 500 kept; a week's flat free space is not read yet |
| 131 | `content_tags` reads a table nothing writes | § 14ih — `ingest.sync_tags` is the one writer (tagger, caption retirement, `pad sync-tags`); 746,146 -> 3,933,204 images, equal to the `wd-tagger` captions, 0 orphan rows; `tag = 'robot'` index-only in 101.7 ms; the unnest alternative was a seq scan of `captions` |
| 133 | Four documents describe a store that has moved | no § — `docs/generation/data-selection.md`: the loader sketch runs as written (`probes/anneal_sketch.py`, 158,627 rows at `reject_p` <= 0.05 in 21.0s, worst window 0.32s, no seq scan of `images`; with `LIMIT` it was one, 5.4s a page, and `image_facets` per window was 193s of 220s); standing notes, README and pyproject corrected; `sqlite-vec` stays, three cited probes import it |
| 136 | Retire the `suspects` stage | § 14ii — it held the vec lane 61.6% of its busy time at 22.6 s/1k rows, 10x `reject`; a 100k-row burst through the gate's stages 86 -> 46 min, the untouched stages within 1.2 s/1k of themselves; `idx_pend_suspects` (184 MB, 860,457 rows nothing would stamp) dropped in revision 0020; `tiers`, `_iso`, `next_round` deleted, `tier` and the decks kept as history; no reader of `images.tier` in `pad/` |
| 122 | Read the captioners' rate on restart | § 14hq, § 14ij — the tagger 57.4 img/s at 93% against a bar of 45; florence2 10.3 rows/s over three cells at 94-95% card, short of an 11 that over-priced the picking (9.66 in the pipeline); the chunk multipliers stay |
| 128 | Qwen-Image-Layered on pixel art | § 14ik — killed at 8 of 50 images: 528 s/img at 98% card (43 years for 2.6M); as a cut 0/4 of cards5's wrongs [0.000, 0.602] against 0.80; a median 33.1% of opaque pixels off the source palette against 2%, alpha on the grid; occlusion-fill cards not dealt |

| 129 | FP8 against bf16 on the 4070 | § 14il — FP8 for compiled inference of a big encoder nothing has stored (+9-19% EoMT-L, +37% SigLIP2's forward, 0.62x eager), never for training (ties at 0.44 s/step, no memory freed), never for a stored embedder: SigLIP2 family top-1 -0.0110 [-0.0173, -0.0050] against fp16, and bf16 -0.0060 [-0.0111, -0.0010]; rule in CLAUDE.md |
| 134 | The generator's prefix reads facets that are on 1,991 images | § 14in — killed on its gate: against 264 human `viewpoint` answers only "flat" clears a 0.85 lower bound, from the full vector (0.648 strict), § 14ff's 70 directions (0.644) or `attrs`' labels as teacher (0.534); side view 0.655 [0.457, 0.821], perspective 0.548 [0.360, 0.727]; no fact written, the prefix drops perspective (it is in the prose), style waits on 103, and `conditioning-text.md` lists each field's source |
| 125 | Labels the corpus already proves | § 14io — killed for 39: 300 proved GIF frame pairs read 0.587 "same" against 0.909 on the 22 hand frames, -0.322 [-0.437, -0.179] against a +-0.05 bound, AUC 0.475 against the hand `different` pairs; the free half is dropped and 39 keeps its cards. The sheet-cells half for 118 was not run (118 stopped asking for labels) |
| 132 | `attrs` works its backlog in id order | § 14hu, § 14ip — scene rows first is in (`scene_p`, revision 0017, selection 9.3 s -> 0.6 ms); `reject_p` behind it orders nothing (1.14 pending rows per distinct `scene_p`); scene rows by `reject_p` would be 0.9 days against 5.2 to 90% of `attrs`' pending train-tier scene rows and is not adopted: it waits on whether `attrs` keeps scene rows (139); `merged` is on 29.0% of the train tier and qwen3-vl on 75.5% of its scene rows |
| 58 | Known-palette match | § 14hm, § 14ir — 3.05% [0.0259, 0.0356] on the sample cleared the ~2% gate; corpus-wide 152,590 of 5,732,745 gated rows, 2.66%, pixilart 1.83% and reddit 7-8%; the pass had run on 2026-10-09 unrecorded and its module was then overwritten (restored, the colour-use columns are `palette_use.py`); a pass, not a stage - `pad palette` again for arrivals |
| 57 | Tile and sprite geometry | § 14hl, § 14is, § 14it — the four columns are on every live row (1.007x the stage, 1h53m backfill) and `edge` = `flat` is a solid-ground flag on 11.9% of the corpus (`bg` cards: scene 0/14 [0, 0.232]); no tile flag: `seam = 0` is a flat border on 97.0%, and the step across the wrap is at most 5 of 48 tiles, 0.104 [0.035, 0.227], so the pass and the 300 cards are not booked |
| 137 | What text conditions a row with no `merged` caption? | § 14hs, § 14ht, § 14hu, § 14iu — `nouns.captions`: `qwen3-vl` (0.728 on the subject), else the subject head's noun + z-ranked nouns off the stored vector (0.696), else `merged` (0.609 as the backlog gets it); heads frozen in `STORE/nouns/v1.npz`, lexical -0.003 [-0.007, +0.000] against the judged text, 1,573 rows/s; not a stored caption (it would enter the merge prompt and re-pend `align`); a scene row's paragraph stays with 139's deck |
| 141 | Retire the `attrs` stage | § 14iy — retired 2026-10-16: `merged` has no reader on a row with a vector, and the owner's whole-caption cards prefer qwen3-vl alone over the merge given it, 20 of 28, 0.71 [0.51, 0.87]; `neighbours`, which fed only it, went with it |
| 142 | Retire `caption-florence2` | § 14iy — retired 2026-10-16 with `attrs`, its one real reader; 2.40M rows, 65 h of card not spent |
| 144 | `artist-focus` off the 8B | § 14ja — stays a stage, on the 4B: empty agreement with the 8B's stored answers 0.947 [0.915, 0.969] of 300 texts (8B re-run 0.993), word Jaccard 0.612 against 0.934 - the 4B paraphrases where the 8B extracts (`probes/focus_4b.py`) |
| 139 | Captions from the stored vector | § 14iz, § 14ja — the prefix student on the pooled vector is capped at 0.74 on the subject and loses the owner's cards 0.33 [0.22, 0.45]; Qwen3-VL-4B is level on the subject +0.004 [-0.031, +0.040], not worse on the cards 0.58 [0.42, 0.73], 0 of 20,000 failed in the soak at 318.5 img/min, and serves `qwen3-vl` from 2026-10-16 18:10 UTC; leftovers are 145-147 |
| 145 | A captioner on SigLIP2's patch tokens | § 14jc — killed: the 9x9 patch grid is -0.016 [-0.049, +0.018] against the pooled student on the subject and -0.057 [-0.097, -0.016] against the 4B on a ±0.042 bar; held loss 0.926 against 0.937 |
| 147 | Speculative decoding on `qwen3-vl` | § 14jb — killed: a Qwen3-VL-2B draft is 0.45x (n-max 3) and 0.27x (n-max 8) of the plain 4B's 354.4 img/min, accepting 7.2% / 2.7% of drafted tokens, because the draft never sees the image; `ngram-mod` is 0.99x |
| 13 | Medium tags: the starved kinds, by the medium deck | § 14iv — closed: six of seven kinds are past 100 answers, and the 157 labels the `:kind:` strata produced buy -0.004 [-0.017, +0.010] balanced accuracy, -0.024 [-0.039, -0.008] against the same kinds' rows from elsewhere; the deck stays at 0. `borderline` kept out of the kind head before v5 (-0.112 [-0.130, -0.094] as a class) |
| 143 | `content_tags` from the noun head instead of `caption-wd-tagger` | § 14jd — the head's sigmoid at 0.35 against wd at 0.35 on 5,729 owner chips: precision +0.124 [+0.106, +0.143], recall +0.092 [+0.068, +0.114], same tag count; `noun-tags` is a `vec` stage (revision 0021), the tagger left `STAGES` (3.39M rows, ~16 h of card), `artist-focus` stops waiting on `cap_wd_at` |
| 135 | `dupe_edges.relation` holds a float inside a category | revision 0022 — `moved` plus `dpix`, 132,873 edges over 936 distances with equal counts before and after; `relation` has 6 values |
| 7 | CapFilt round two: fine-tune the captioner | superseded — Florence-2 is retired (142); a fine-tuned captioner is 146 |
| 154 | The sprite model's phase 1 has no non-pixel data on disk | decided (owner, 2026-10-19) — phase 1 dropped: the gated pool is 5.86M (2.49M sprite-sized), its data was the medium gate's purged rejects (2 of 9,003 on disk), breadth comes from the text encoder, REG/REPA and scene crops; the purge is unchanged, and 157 now has to beat klein's sprite arm (156, 158) |
| 158 | klein's VAE round trip: which integer scales survive | § 14jn — VAE 8x/32 ch; 0 of 5,153 round trips exact (2-4 level drift), so scored on structure: from 6x `clean` finds the scale on 0.94-0.99 and the drawing survives where shades are 16+ levels apart (0.977 [0.942, 0.994] at 8x) and not under 4 (0.116); train at 8x, scenes over ~170 px have no grid-safe scale in 1024 |
| 160 | The Iris LoRA draws half the reals' detail | docs/generation/detail-without-a-fight.md, past-ddo.md — no x0 loss and no sampler knob carried it; DDO round 1 closed three quarters of the large-canvas gap (TODO 167), and with chroma x0.8 (168) both critics sit inside their n = 64 floors; certification is 161 and 168 |
| 178 | The owner's region plan | moonshots.md § region plan — Iris follows a written quadrant layout untrained (pick 0.577 against 0.260) and SigLIP pays +0.057 [+0.003, +0.114]; a prompt-following tool, not a realism one |
| 179 | Critic guidance in SigLIP's space | moonshots.md § SigLIP-critic guidance — step 0.03: SigLIP -0.017 [-0.032, -0.004], DINO flat; step 0.1: SigLIP +0.025, DINO 0.993; the head's gradient draws an adversarial texture |
| 162 | Dense subset and size in the caption | closed: the dense arm trains on a tilted set; the size arm's large-canvas gap was closed by DDO from the same weights |
| 76 | Make the medium gate a standing rule | 2026-10-22 — 2 of 209 fresh gate cards true pixel art, 0.46% lost at 95% ub against 5%; 417,310 retired at 0.5; `pad-gate` runs it daily with 20 fresh cards it waits on, and a restored row stays restored |
