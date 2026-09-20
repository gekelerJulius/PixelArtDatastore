# Measured on this corpus

Numbers from the store itself, one section per measurement, filed by the
question it answers. [model-research.md](../model-research.md) is outside
reading; where the two disagree, this wins. Every date is when the number was
taken, not when it was written up, and the card was free unless the section
says otherwise.

**The rules of the log.** A section id (`§ 14bz`) is global and permanent:
the code, TODO.md and the other docs cite it, so it is never renumbered,
moved between ids or deleted. A number that turns out wrong is corrected by a
*later* section, and the correction is marked in the table below - **read the
marker before quoting**. A new section goes at the end of the file whose
question it answers, under the next free id: **`14dw`**.

One renumbering exists and is the only one: `14bd` was issued twice on
2026-09-08, and the second (the image tower's kill-gate) became **`14bi`**. The
cleaner keeps `14bd` because it was written first.

| File | The question |
|---|---|
| [method.md](method.md) | How to measure here, and how to run a measurement (§ 5, § 6) |
| [captioners.md](captioners.md) | Which captioner, which merge, and the ruler they are scored on |
| [embedder.md](embedder.md) | The image and text embedders, the fine-tune, `emb_image` itself |
| [duplicates.md](duplicates.md) | Copies, recolours, frames, families, and the duplicate retirements |
| [tag-verification.md](tag-verification.md) | Is this tag true of this image |
| [attributes.md](attributes.md) | The SEEN attributes: the answer key and the instruments scored on it |
| [pixels-and-sheets.md](pixels-and-sheets.md) | The pixels on disk: the cleaner, noise, sheets, and what they damaged |
| [throughput.md](throughput.md) | Rates, serving flags, and the card |
| [bookkeeping.md](bookkeeping.md) | The scheduler's own costs, the schema, the test suite |
| [dependencies.md](dependencies.md) | A closed record: where hand-rolled code was benchmarked against a library |

**A standing caveat, checked and cleared.** Every cosine AUC before
2026-09-05 (§ 4c, § 14n, § 14p, § 14r, § 14x) was read off the two-encoder
`emb_image` of § 14l; § 14z re-ran the one the rest are built on after the
re-embed and it moved 0.0004.

## Method — [method.md](method.md)

| § | Claim |
|---|---|
| 5 | The rules that each cost a wrong conclusion: same-kind negatives, same-pipe negatives, hold out the axis, cluster-bootstrap by image |
| 6 | Detached jobs, in-loop validation, the local VLMs, growing the hand-labelled set |

## Captioners — [captioners.md](captioners.md)

| § | Claim |
|---|---|
| 1 | Where the pipeline loses information |
| 2 | The captioners, blind-tested — the fixed order stands |
| 2b | The caption bench cannot resolve the differences it is used for (its judge is Qwen3-Embedding, not SigLIP2) |
| 2c | A ruler with the right units, and it reverses the ranking |
| 2d | The size-conditional order survives, at one end |
| 2e | Agreement between captioners is the trust signal, and it is free |
| 2f | "The artist is right" is false on average, and `align` knows which ones |
| 2g | kNN label propagation has the material; the extraction is the problem |
| 2h | Neither `align` nor agreement can arbitrate; the fixed order wins |
| 2i | What the finished `reddit:PixelArt` pass bought: +0.091, not +0.131 |
| 9 | The merge model cannot be demoted — **rate column superseded by § 14g** |
| 12 / 12b / 12c / 12d | The tier rule; the merge earns its call on tier 0 only; the split on what `attrs` still owes; the ten free-form fields compared to a human, three of them constants |
| 14d / 14e | wd-tagger was fed RGB where it wants BGR, and what that reached |
| 14j | The tags are right after the re-tag, and wd-tagger is still not a labeller |
| 14t | Entry 0 collected, and it predicted its own result to three places |
| 14ah | The 45-hour qwen3-vl backfill, killed on a 6-minute ablation |
| 14bv | One qwen3-vl call does not replace four stages: -0.1233 [-0.1833, -0.0633] subject |
| 14cd | Five challengers on their own slots: Eagle2.5 ties pooled and flips by size; WeMM, Qwen3.8-27B, Spark-X2.5, LocateAnything lose |
| 14ch | **Eagle2.5's sub-32px lead holds at n=500 (+0.103) and mostly washes out in the merge: +0.037 [-0.005, +0.079]** — declined as a stage |
| 14di | Entry 4: neighbour keywords lose to `merged` by -0.164 [-0.217, -0.114] where they fire; promotion -0.116; the below-GATE region is n=1 on `opus` |
| 14dk | Entry 2: `<CAPTION>` ties on subject within ±0.037 at 1.6x the rate; its +0.017 align cos is length, not quality; the merge arm is unread |
| 14do | Entry 2: the merge from `<CAPTION>` names fewer subjects, -0.026 [-0.046, -0.008]; the detailed token stays |

## The embedder — [embedder.md](embedder.md)

| § | Claim |
|---|---|
| 3 | How much of the corpus is training data |
| 4 / 4b / 4c | The fine-tune moved the wrong number; `--freeze-image` fixes it; `emb_pixel` is a better verifier and moves every gate |
| 4d / 4e | `emb_pixel` must not touch `notpix`; `notpix` against real negatives — the ranking is fine, the cutoff is not |
| 14l | **`emb_image` was two encoders** — every cosine before § 14y was read off the mixture |
| 14m | Per source, `emb_pixel` wins on all 14 |
| 14v / 14w / 14y | The re-embed: 61.5 img/s; no delete needed (`INSERT OR REPLACE` never worked on vec0); landed, 4,000 of 4,000 identical pairs at 1.0000 |
| 14ax | Entry 1's second run is 0.001 *below* the first, and `pad bench embed` cannot see a `--freeze-image` run |
| 14ba | The image tower has free supervision: 42% of proved variant families lose to a random negative |
| 14bb | `emb_image` is far from isotropic, and making it isotropic fixes nothing we have |
| 14bc | The image tower's training path, and the two things the sampler had to be told |
| 14bi | The image tower's kill-gate: family violations 40.0% -> 26.7% for -0.0103 tag AUC (issued as a second `14bd`) |
| 14bg | Retrieval cannot see the image tower (±0.034), the duplicate cosine can: 0.4505 -> 0.8393 held out — **its pair count corrected by § 14bj** |
| 14df | Entry 51: no per-image task gains from another task's labels (reject ±0.0015 AUC); the shared MLP loses reject by 0.0055 |
| 14dh | Entry 52: DINOv3-S on unscaled pixels - LoRA ties frozen on every task (reject ±0.003 AUC), its own heads lose, frozen adds +0.0009 pixel-art AUC; not adopted |
| 14dl | Entry 37's kill-gate: `emb_pixel_img` moves `GATE` 0.115 -> 0.105, puts the median recolour at 0.983 under `VETO` 0.99, and is equivalent on reject/pixel-art heads (±0.0017 AUC) |
| 14dn | Entry 37: VETO re-read held out (§ 14dl ignored --heldout) - 0.9947 on proved pairs, 0.9969 on the band; at today's recolour share moved pairs clearing it fall 12.1% -> 1.1% |
| 14eb | **The medium head at 7,623 answers: P(pixel art) AUC 0.9846 family-folded and beats zero-shot on every held-out source - but `spriters` has 210 labels against 4.42M rows and `pixilart` none against 2.10M, so the number is read on the corpus this project used to be** |

## Duplicates and families — [duplicates.md](duplicates.md)

| § | Claim |
|---|---|
| 13 | The duplicate cosine cannot tell a copy from a recolour from a frame (p50 0.98980) |
| 13b | What a recolour is worth, and what it costs to keep |
| 13c | `pad variants` spent 4h47m electing representatives: a query plan nobody read |
| 13d | Entry 17 has five rows, and `REP_ORDER` is why |
| 14k | The restore cost a quarter of what it looked like |
| 14bh | Both labelling queues quoted point estimates as results (1.000 on 32 cards is a 0.891 bound) |
| 14bj | § 14bg's "3 of 108" was a join bug: 82 of 166 pairs are scoreable |
| 14bk | Neither tower separates an animation frame from a different sprite; 12% of boundary retirements were not duplicates |
| 14bl | Why § 14bk's copies invert: 0 of 15 were training positives, 32 of 44 recolours were |
| 14bt | `/pairs?draw=uniform`, the only draw a retirement rate can be read off |
| 14by | **The uniform draw: a third of the 417,268 retirements were not copies** (0.327 [0.242, 0.422]); `copy` is 44/44 |
| 14bz | The retirements were the old cleaner's: unrelated drawings at cosine 1.0000, 0.8673 once cleaned |
| 14ca | The repair: 12,930 `different canvas` restored, 10,241,811 cosines re-scored on today's pixels |
| 14ce | **Entry 16's mechanism: 420,257 edges by path, every runner works a suspect last, 277,508 images restored** — **corpus and suspect counts corrected by § 14ci** |
| 14cg | **A VLM tells a frame from a different sprite, weakly: balanced accuracy 0.642 [0.537, 0.744], AUC 0.670** |
| 14ci | **The restore over-reached: 141,457 of its rows were proved copies; `--apply` now retires exactly equal bytes or pixels, and did** — **the pixel half narrowed by § 14cj** |
| 14cj | **A copy is proved on the original file: 115,721 retired, 161 the cleaner made equal stay; the veto left 96,084 suspects** |

## Tag verification — [tag-verification.md](tag-verification.md)

| § | Claim |
|---|---|
| 14n | SAM3 sees pixel art only above 128px and its localisation carries nothing — **"inside the incumbent's band" corrected by § 14p** |
| 14o | What the verification problem consists of — **its 184 verdicts over 25 images superseded** (450 over 38, TODO entry 5) |
| 14p | The negative control as a harness: the incumbent was under-reported by a quarter — **its `tags` column superseded by § 14x** |
| 14r | Entry 5's ensemble, per condition |
| 14u | wd-tagger's confidence is a tag prior, not evidence (0.3382 on the non-circular subset); the `tags` draw was never seedable |
| 14x | § 14p's `tags` column, re-collected on a draw that reproduces |
| 14z | The neighbour vote is worth +0.078; the re-embed was worth nothing |
| 14dg | Entry 12: wd-tagger precision per confidence band - 0.60-0.72 below the 0.35 cut, 0.845 at it, 0.877 [0.844, 0.908] at 0.50; no usable lower cut |
| 14dm | Entry 12: a 0.50 cut drops 0.255 [0.250, 0.259] of shipped tags, 0.739 of them right - ~3.6 right lost per ~1.3 wrong removed, per image |

## The SEEN attributes — [attributes.md](attributes.md)

| § | Claim |
|---|---|
| 14ab | The answer key, blind-scored: the bar is 0.86 inter-annotator agreement |
| 14ac / 14aw | qwen3-vl cannot answer these questions — ruled out at n=96, and again at n=60 on a balanced stratum |
| 14ad / 14ae | The probe ladder: `outline` is real; four backbones ceiling at ~0.75 |
| 14af | **Accuracy was the wrong yardstick** — a SEEN column ships as precision at a coverage |
| 14aj / 14ak | `outline` settled (0.791); `viewpoint` resolved and weak |
| 14al / 14am | `dither`'s 2x2 detector priced by its deck; `aa` is its complement, ~137 rows/s in the lane |
| 14an / 14ap / 14ar | The dither deck exhausted; the `edges` deck bought the negative tail and forced a third value |
| 14ao | `/label?q=tags` exists |
| 14aq / 14at | A score-ordered deck labels the wrong end; log-bin draws moved `dither`'s threshold 34x in coverage |
| 14as | The two strata do not overlap, so the reweighting cannot be validated |
| 14au | A group's clean sweep certifies almost nothing; its instrument certifies a lot |
| 14av | Five decks became one: need is `spend / entitlement` over five axes |
| 14az | The v3 `edges` key: rewriting the question beat every model (0.681), 0.03 short of shipping |
| 14bm | `hf:lpc-4view` is 44/44 `soft shading only`: lb 0.93 over 248,798 images |
| 14bn | The `edges` probe is provenance: 0.440 against a 0.568 majority inside r/PixelArt |

## Pixels and sheets — [pixels-and-sheets.md](pixels-and-sheets.md)

| § | Claim |
|---|---|
| 14ag | Entry 31 was two unrelated bugs, neither a threshold |
| 14ay | The "corrupted downloads" were reddit's preview, and channel independence (`stats.noise`) finds the real thing |
| 14bd | **The cleaner destroyed one image in five**: a quantile over the canvas |
| 14be | `notpix` is nearly blind to the hand-rejects (AUC 0.6693), and the neighbour ranking was unreadable until the repair |
| 14bf | The repair ran; the captions of the destroyed images were retired with it |
| 14bo / 14bp | `images.sheet` was stale all three ways; the census confirms the sample, 483 sheets unsplit |
| 14bq / 14br | `/cuts` asks the precision question; 261 hand-judged cuts, zero artworks |
| 14bs | Scoping the re-grid queue took it from 5,842 rows to 388 |
| 14bw / 14bx | 15,623 cells cut from pixels that no longer existed; re-cut, 0 stale cells left |
| 14cf | **The reject-like ranking on repaired vectors: 40 of its top 100 are byte-identical copies of a manual reject** |
| 14ck | **A person rejected 91 of the reject-like top 100 [0.836, 0.958]** |
| 14cl | **No single signal reaches the reject bar; a logistic ranks better than any one axis, held out** |
| 14cm | **Five rounds: the rule reads 99% and still cannot pass; 287k-549k images are rejectable, and the submission says which** |
| 14cn | **The drawing, not the canvas: `opaque_area` is worth 2.15x the fire set at equal precision, and AUC nearly hid it** |
| 14co | **The loop reaches 0.83% of the rejectable corpus; below rank ~300k the ranking carries no detectable signal, and retiring deletes the vector and orphans the label** — *its recovery route is corrected by 14cp* |
| 14cp | **The snapshot already named the file, so recovery is a join by name; the vector is kept at retire, and the embedding does not yet beat the scalars** — *its entry-45 verdict is superseded by 14cq* |
| 14cq | **The vector beats the scalars by +0.0232 AUC at n=754, both together beat the vector by +0.0011 (all CIs exclude zero), and cutting near-duplicate leakage widens the gap to +0.0440** — *its finding 2 is superseded by 14cr: at n=803 that +0.0011 straddles zero* |
| 14cr | **The combined rule holds at n=803 (+0.0216 over the scalars) but the concat margin does not resolve; the deck was spending 200 cards a round on bands that are 40/40 reject, and the crossover is at corpus rank ~560k-840k** |
| 14cs | **v17 retired (4,492, lb 0.9700); v18's real fire-set cut failed (lb 0.7269) despite winning the proxy AUC, v19 recovered half the gap on cards alone, and the per-block penalty sub-item is tested and ruled out - the uniform-stratum AUC should never have been read as a prediction of the fire-set cut** |
| 14ct | **Uncertainty rounds took `:top` from 96/108 to 108/110 (lb 0.9359, one card from BAR); the model is ~25 points short on rejects where it says 0.5 (71-80% rejected), so its errors lean towards keep; four rounds overwrote `v23.json` (fixed); `:keep`/`:rejectable` strata added** |
| 14cu | **Train tier (kept set <= 2% bad) on uniform cards: the logistic leaves 5.1% bad at a 50% cut and loses 15.6% of good; HistGradientBoosting on the same features is +0.021 AUC [+0.010, +0.032], log loss 0.326 vs 0.516; DINOv3-L vectors add nothing measurable (0.955 vs 0.953, interval ~+-0.011)** |
| 14cv | **Model search on 11,444 cards, near-duplicates guarded, three fold seeds: tuned LightGBM is AUC 0.958 / log loss 0.279 / 70.4% good kept at 2% bad against the logistic's 0.936 / 0.460 / 58.4%, and is the round head from v24 (1.6 min corpus pass); a LoRA fine-tune of SigLIP2 loses on its fold-0 kill-gate, AUC -0.012 [-0.027, +0.002]** |
| 14cw | **The frozen LightGBM on the 600-card test deck: AUC 0.994, 90.2% [80.2%, 95.3%] good kept at 2% bad (0.993 without near-copies of training cards), but 11.2% bad at its own p < 0.5; the owner agrees with their own earlier answer 87/100 on uniform cards, and flips 30 to 4 towards reject** |
| 14cx | **The three-tier deck: cuts off uniform out-of-fold scores (v25: train s <= 0.095, no 99% reject cut yet), soft labels from re-asked keeps, one card per recolour family; a reject now takes its recolours, and the 128,650 live recolours of the 22,035 earlier rejects were retired (v25 shelved for it, v26 dealt)** |
| 14cy | **v26 answered: `:top` 110/110 and `:rejectedge` 90/90 (the top 5,000 was far too tight), `:train` 2/110 [0.2%, 6.4%], a third of old keeps now rejected; v27 places a 99% reject cut firing on 62,170; the auto round had died in `certify` on 3 retired cards with no vector** |
| 14cz | **v27 answered: `:top` 110/110 on a 62,170-image tier, `:train` 2/110 again (4/220 pooled); `certify:<round> fresh` had counted answers that trained the round - v26 still certifies at 80/80 lb 0.955, dry run 2,768; v28 lost the reject cut** |
| 14dc | **v31's reject tier is retired (v32 missed its second look by 0.00006): at the cut 4 of 10 lost keeps were real keepers on a second look, at 500k 10 of 11; card places count from the bottom so a retire does not move them; `_eligible` had let the holdout's keeps and unanswered cards through, and the apply still took 117 `rejectlike` keeps (112 restored from prerepair.db); 516,479 rows retired; the deck moves to the train cut, and v36's train tier is 578,456 of 663,428 (1.60% weighted, ub 2.63%), parked 13k under its ceiling** |
| 14db | **The curve's train size is only a ceiling: at 46% the `:train` cards were 7/220 bad and the 40-50% share 11-15%; the pooled cards now set the tier, 331k (0/133, ub 0.027) against the curve's 533k** |
| 14da | **Tier cuts as sizes on one isotonic P(bad \| rank) curve: non-uniform cards read the upper half a third too bad (0.71-0.77 vs 0.54), uniform cards put the reject tier at 428k and the train tier at 543k of 1.2M; rounds probe each rule's band at three sizes** |
| 14ea | **Cutting sheets cost 25 days of the vec lane and 1.43M cell rows (17.8% of the corpus); a GIF's keyframes are a sheet nobody has, and `MIN_CHANGE` moves the montage by <= 0.9 cells over a fourfold range - the cap decides, not the threshold. The cut is deleted: 32.8 rows/s and 0 new rows** |

## Throughput and serving — [throughput.md](throughput.md)

| § | Claim |
|---|---|
| 7 | A repeated line in the prompt crashed the LLM, and the lane hid it |
| 8 | The vision captioner ran at 44% of its rate (concurrency) |
| 14 | Why `attrs` was 7.1 calls/min — **superseded by § 14g** |
| 14b | The E-cores are free, and a bench can run on them |
| 14c | The `attrs` call's token counts (1110 in, 131 out) — **"prefill-bound" corrected by § 14g** |
| 14f | The captioner ran a third of its layers on the CPU: 85 -> 200 img/min |
| 14g | `attrs` on an 8B on the card instead of a 35B on the CPU: 9.2x, no accuracy paid |
| 14h / 14i | The re-tag pass, and the two ceilings behind it |
| 14q / 14s | The caption server's abort was fixed upstream; the rebuild was worth 1.26x |
| 14aa | The conditional unload is 3.5s a chunk, 1.50% of the stage |
| 14ai | `attrs` is 127 calls/min (the caption-only prompt is 2.04x); `viewpoint` is a constant; entry 8's cut is dead |
| 14cc | llama.cpp at master is 2.7% slower; the venv upgrade is flat and vector-identical |
| 14dd | `dither` and `aa` decoded the same file twice: one stage is 1.35x, answers identical |
| 14de | `notpix` recomputed what `medium` already had (1.2e-07 apart) — and `stats.notpix` is stale on 28.5% of rows since the § 14l re-embed |
| 14dj | Entry 15: literals-first prompt 1.12x and +0.023 [+0.006, +0.042] subject — adopted; no-schema 1.19x, -0.011 [-0.028, +0.005] — declined |
| 14dp | Entries 59/60: the medium gate retired 16,439 on 104/104 cards (lb 0.965), its cohort only; every scraper clears 100 gated/h but Pixilart's repeating listing (384/h) |
| 14dq | Entry 61: transient failures retried a day later (749 backfilled from the logs); Spriters zips land ~149 images apiece; Pixilart 3.0x on curl_cffi with no cool-down |
| 14dr | Entries 62/63: four lanes with turns in the CPU pair, `medium` off the card, 14 pool workers at one thread each, `stats` 2.05x identical on OpenCV's median, `embed-image` 47->60 img/s on prep threads; CPU idle 55% -> 6.6% and the captioners' gate open |

## Bookkeeping — [bookkeeping.md](bookkeeping.md)

| § | Claim |
|---|---|
| 10 | Four ways a row could never leave a pending set |
| 10b | The scheduler paid 7.8s a step to be told nothing changed |
| 10c | § 10b's memo cached only zeros; a floored stage is not zero (1.62x) |
| 11 | The audit's three leftovers, closed |
| 14bu | Entry 41's fact table: 20.3M rows, 0.5 GB, one minute of insert |
| 14cb | The offline suite grabbed the card again, one line below the fix |
| 14ds | 174 GB of a full disk was rejections' bytes, not their rows; `derived/` was 52% orphans and `rejects.meta` 2.0 GB of repeated prose; backups moved off the nvme |
| 14dt | 71% of `derived/` was a 1.01x re-encode of the original (326.5 GB); lossless WebP is 0.34x and *faster* to read, but `exact=True` or 4% of the `variants` hashes move; 105,495 originals were the same bytes twice (107.9 GB); 518 GB in all — retires entry 64 |
| 14du | `suspects._iso` oom-killed the pipeline 21x in a day: one 13.8 GB corpus matrix read three times, plus 14.5 GB of SQLite sorter that `ORDER BY` on a blob column builds in `temp_store=MEMORY`. 40 GB -> 10.5 GB peak; `dupes.sim_rows` sizes the chunk from a budget, not a constant |
| 14dv | every stage reads a GIF's frame 0 and nothing else, and 53% of animated GIFs have a frame below 0.95 cosine from it (21% below 0.80, where random corpus pairs sit at p50 0.62). A better *single* frame is worth +0.017 and is not the fix; GIF is 48% of our bytes and 11.2M unindexed frames |
| 14dw | every pending set that is an anti-join scans the 5.67M-row done prefix of `images`: 3.2-8.3s a probe at 6.60M rows, where the four stages with a partial index cost 0.00s. `EXCEPT` is worse and `id DESC` starves re-pends; chunk multipliers buy back 10-25% of five stages, a marker column (entry 73, docs/redesign.md § 5) is the fix with a bound. The clean pool saturates at 8 workers, not 14 |
| 14dx | the viewer is slow because `images` is 828 B a row and 5.5 GB wide, so every filter it offers is a full scan: `srcs_list()` was **22.4s on every grid render**, `/rejects` 45.2s, the dashboard's `pending_counts()` 169.5s. Two caches were the whole no-DDL fix; the rest is entries 70-72 |
| 14dy | `docs/redesign.md` § 6's PCA-to-256 gate **fails**: recall@16 0.7339 against 0.98, and \|dcos\| p50 0.0942 against 0.01 on a threshold whose whole range is 0.001 wide. `halfvec(1152)` alone; the centring confound is noted, not chased. The probe's own first run read all 5.6M vectors to use 200k |
| 14dz | the Postgres cutover re-read against its own five yardsticks: **two pass** (pending-probe clock 0.1-39ms against 3.2-8.3s; `/similar` 0.03s against 14s idle / 280s loaded), three miss. The re-measure is what found them: the three gated stages still `Seq Scan images` because `idx_pend_caption_*` does not cover `pg.GATE`; **five view functions raised rather than rendering**, so the whole review half of the viewer was a 500 since the cutover; and the ETL's COPY never advanced `images_id_seq`/`groups_id_seq`, so the first `INSERT ... RETURNING id` after it failed. `?q=knight` 12.05s wants a trigram GIN, `scoring()` is 66.2s over 4.97M rows x 20 axes, and the merged `measure` is 1.06x against a 1.08x gate on a confounded baseline |
