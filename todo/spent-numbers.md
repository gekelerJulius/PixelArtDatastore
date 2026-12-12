# Where the spent TODO numbers went

Read to find what a missing or finished TODO number became. Add a row when an entry is
finished or folded ([TODO.md](../TODO.md) is the ranking).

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
