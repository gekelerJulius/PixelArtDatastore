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

## Where this stands (2026-09-20)

* **The corpus is 5,929,115 live** (2026-09-22): the medium gate fired at 0.5
  and took **1,788,820** rows with it for 4.52% of the corpus's pixel art on
  the 95% upper bound (§ 14ej). It was 8,012,543 live and 1,842,691 retired two
  days earlier, twelve
  times the 689,529 the rules below were written against, and the source mix
  moved with it: spriters 4.42M, pixilart 2.10M, reddit-authors 474k. Entries
  74-77 are what that growth changed - sheets are no longer cut (74, done:
  32.8 rows/s and 0 new rows), their 1,428,930 cells are retired, GIFs become keyframe sheets, and
  the medium gate is armed to retire rather than only to skip (§ 14ea). The
  owner's call the same day: the 1,921,959 live rows in v36's `tier='reject'`
  **stay live** until a rule is certified on this population - they skip the
  captioners and cost only disk.

* **The suspects loop is parked at v36** (2026-09-14, § 14dc). Of the 663,428
  images it scored:
  - 578,456 are the train tier: <= 2% bad, ub 2.4%; 1.60% weighted, ub 2.63%.
  - 84,634 are middle.

  516,479 more were retired as v31's reject tier, and 40/40 of them were
  re-read as bad. Pushing the train tier to its 591,628 ceiling adds at most
  2%, so entry 46 waits behind entry 50, which gives the tier its first reader.
* **On 2026-09-14 the corpus was 689,529 live and 1,363,600 retired**, the
  first time the retired half was the larger one - v31's reject tier took
  516,294 with it and a reject takes its recolours (652,403 rows carry one).
  Since 2026-09-19 "retired" is `state <> 'live'` on the same row rather than a
  second table, so those ids are still the ids they always were.
  Entry 16's restore had brought back 277,508, and since then every proved copy
  has been retired, whether it was restored or already there (§ 14ci, § 14cj).
  Nothing was deleted to get here, so `pad restore --reason` still inverts any
  of it. The per-source breakdown is docs/dataset.md § Scale; what still pends
  is `./status.py`.
* **A duplicate is worked last, never retired on a cutoff.** 96,084 suspects
  sort last in `dupes.last()` after the veto re-scored every edge. `--apply`
  retires only equal bytes, or equal cleaned pixels whose original files decode
  equal. A person's reject takes its byte copies and its recolours with it
  (`ingest.retire_family`, 2026-09-13), sparing any file a person kept.
* **Entry 35 is done:** a person rejected 91 of the top 100 [0.836, 0.958]
  (§ 14ck). **Entry 39's gate passed, weakly** (§ 14cg). **Entry 42 is
  declined:** the merge gain does not clear zero (§ 14ch).
* **Entry 44 is done** (§ 14cp): `retire` writes the vector to `emb_retired` on
  its way out, and `--recover` re-embedded the 4,829 already orphaned, so the
  labelled set is 4,584 rejects against the 4 it had. The six-field fingerprint
  it was going to cost was never needed - the card snapshot named the file all
  along. **Entry 45's comparison passes** (§ 14cq): the 450 uniform cards were
  drawn and answered, and at n=754 the vector is **+0.0232 [+0.0078, +0.0390]**
  over the scalars - excluding zero, at the n § 14cp predicted. The winner is
  **both together**, +0.0011 [+0.0001, +0.0021] over the vector alone, so the
  scalars are not redundant and are not dropped. Cutting near-duplicate leakage
  out of the held-out set *widens* the gap to +0.0440, so it was flattering the
  scalars. Nothing is wired: the rule entry 43 certifies is still the scalars.
* **The instruments.** Answer key 2,621 answers; `/pairs` 304 verdicts (174
  copy, 76 recolour, 32 different, 22 frame); caption ruler 866 `gt-opus`
  subjects plus ~50 verdicts per captioner.
* **The measurement log is split by question** into `docs/measured/`, with an
  index that marks every correction.
* **Three stages became two** (2026-09-14). `dither` + `aa` are one `pixels`
  stage off one decode, 1.35x for identical answers (§ 14dd); `notpix` is
  folded into `medium`, which computed its score as a by-product all along
  (§ 14de) - and that merge found `stats.notpix` stale on 28.5% of rows since
  the § 14l re-embed, now repaired. `emb_naflex` (5.5 GB) and `idx_unfaceted`
  are dropped, and `browse.py` is five modules with its javascript in
  `pad/static/`.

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

* [97. Snow retires art under grain and drawings on static](todo/97-snow-spares-art-under-grain.md) — 7 real images in ~130 read flags; spare a connected non-noise region, re-score the `snow:` rejects, then `--apply`. ~2h CPU, no card
* [96. Auto-reject arrivals with the combined gate](todo/96-auto-reject-arrivals-with-the.md) — v4 armed per source on the five scores: spriters p >= 0.71, pixilart p >= 0.77 (90% of 1s, ~1.5% of 4-5s out of fold)
* [81. Learn the content subspace from content labels, not by subtraction](todo/81-learn-the-content-subspace-from.md) — a day of human work; CPU only, and the text side is cacheable the way…
* [76. Make the medium gate a standing rule, not the one fire it has been](todo/76-arm-the-medium-gate-to.md) — it fired at 0.5 and took 1,788,820 rows (§ 14ej); what is left is `_pixpop`'s pre-`borderline` denominator and a second cohort. Two labelling sessions. No card
* [50. The train tier has no reader](todo/50-the-train-tier-has-no.md) — an hour
* [89. CFG needs an unconditional branch, and the sprite stages have no aspect buckets](todo/89-cfg-needs-an-unconditional-branch.md) — ~30 min, two design docs
* [90. REPA needs per-patch targets; `emb_image` holds one pooled vector](todo/90-repa-needs-per-patch-targets.md) — 30 min for the doc; the bench is build step 5's card
* [85. The dashboard is 3.8s a load, and none of it is per-request](todo/85-the-dashboard-is-3-8s.md) — ~2h, no card
* [87. The grid detector only sees grids that start at (0,0) and divide gcd(w,h)](todo/87-the-grid-detector-only-sees.md) — ~2h kill-gate on 400 rows, CPU; a re-clean only if it passes
* [86. Cut `sprite-anneal` with the taste head, and measure what it costs in diversity](todo/86-cut-the-sprite-anneal-set.md) — ~3h plus 200 cards; no card. Blocks nothing, but it is a column in build-order step 1 and the diversity yardstick is the one at risk (§ 14em)
* [91. The train/eval split leaks through variant families and dupe edges](todo/91-the-train-eval-split-leaks-through.md) — ~2h, CPU; the leak is countable today
* [92. Generator eval has no distribution metric, no memorisation check, no human read](todo/92-generator-eval-has-no-distribution.md) — ~a day, in build step 5
* [93. There is no augmentation policy for the generator](todo/93-no-augmentation-policy-for-the.md) — ~30 min for the doc, ~2h plus 200 cards at build time
* [68. How many preference scores are enough, and does the person agree with themselves?](todo/68-how-many-preference-scores-are.md) — ~3h plus the labelling
* [69. Decompose the preference score into what it is made of (low priority)](todo/69-decompose-the-preference-score-into.md) — ~a day, after 67 and 68
* [48. Does a tier wipe out a style? Clusters that empty out](todo/48-does-a-tier-wipe-out.md) — ~half a day
* [94. SigLIP2 squashes a non-square sprite, and NaFlex was retired untested on the question that mattered](todo/94-siglip2-squashes-a-non-square.md) — ~2h plus ~1h of CPU; card only if two gates pass
* [88. Near-binary alpha on lossless files is never binarized - is there any?](todo/88-near-binary-alpha-on-lossless-files.md) — ~1h kill-gate, CPU
* [16. Duplicates are tracked and worked last, never retired on a cutoff](todo/16-duplicates-are-tracked-and-worked.md) — an hour for 1, a day for 2
* [43. A rule that may reject without asking, certified on its own fire set](todo/43-a-rule-that-may-reject.md) — `emb_iso` recomputed first (2.2h on cores 8-19 beside the live pipeline,…
* [39. Can a VLM tell an animation frame from a different sprite?](todo/39-can-a-vlm-tell-an.md) — a person working `/pairs` until ~100 more frame/different verdicts exist,…
* [30. The attribute answer key, and the instruments to score against it](todo/30-the-attribute-answer-key-and.md) — a person; no card
* [5. `verify-tags`: the ensemble is 0.8038 and nothing reads it](todo/5-verify-tags-the-ensemble-is.md) — hours
* [13. Medium tags: the starved kinds, by the medium deck](todo/13-medium-tags-the-starved-kinds.md) — a person: ~340 cards a round, a few minutes of CPU between them
* [14. The ruler is the limiting instrument, not the models](todo/14-the-ruler-is-the-limiting.md) — ~800 verdicts on the best-placed captioner and ~1,200 on the worst, per…
* [46. Push the train tier to its ceiling (parked at v36)](todo/46-push-the-train-tier-to.md) — labelling only, about two rounds (~1,100 cards)
* [56. Animation sequences: ordered frames out of sheets and GIFs (low priority)](todo/56-animation-sequences-ordered-frames-out.md) — ~2 days of work, CPU only
* [57. Tile and sprite geometry in the `pixels` stage (low priority)](todo/57-tile-and-sprite-geometry-in.md) — ~half a day, then the CPU pass
* [82. The axis catalogue: one recipe, several named directions (low priority)](todo/82-the-axis-catalogue-one-recipe.md) — roughly an hour of CPU per axis, and they are independent, so this is a…
* [58. Known-palette match (low priority, likely a small population)](todo/58-known-palette-match-low-priority.md) — ~2h, no card
* [65. A purged rejection cannot be restored from its url (low priority)](todo/65-a-purged-rejection-cannot-be.md) — ~1h, no card

# Needs the GPU

* [78. A domain embedder: VISReg plus a SigLIP2 map](todo/78-a-domain-embedder-visreg-plus.md) — a day of human work for the loss, the augmentations and the loader; ~6h of…
* [79. Feed the caption model the content half of the embedding, as a feature](todo/79-feed-the-caption-model-the.md) — hours of card for a prefix-tuning run; the axis half is minutes of CPU and…
* [66. The GIF montage is in `clean`; the pass is running](todo/66-the-gif-montage-is-in.md) — ~19 h across the CPU pool for the re-clean, ~2 h of card to re-embed
* [17. Does a family member need its own merged caption?](todo/17-does-a-family-member-need.md) — blocked on entry 14's labels, nothing else
* [7. CapFilt round two: fine-tune the captioner](todo/7-capfilt-round-two-fine-tune.md) — days of card per round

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
| 95 | Do the models read a montage as well as its cells? | § 14ev, § 14ew — whole wins or ties at 1/15 the cost; the captioners are now told the layout and a clear background |
| 38 | Re-cut the sheets the grid detector mis-cut | § 14bo–§ 14bx — 0 stale cells left |
| 40 | Collapse the ensemble into one qwen3-vl call | § 14bv — -0.1233 subject |
| 42 | Eagle2.5 as a stage below 32px | § 14ch — declined: the merge gains +0.037 [-0.005, +0.079], not clear of zero |
| 45 | Take the combined rule's round loop to certification | § 14cs-§ 14dc — v31 certified on two looks, 516,479 retired |
| 47 | How often does a person agree with their own answer? | § 14cw, § 14cx — stricter over time; re-asks feed a soft label |
| 49 | Fine-tune an image model for the suspects head | § 14cv — the LoRA fine-tune of the tower loses |
| 51 | One model for every per-image judgement, on stored SigLIP2 | § 14df — no task gains from another's labels; the shared MLP loses reject by 0.0055 |
| 53 | `notpix` recomputes a column `medium` already has | § 14de — 1.2e-07 apart; the stage is retired and the stale column repaired |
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
| 73 | The Postgres redesign's three missed yardsticks | § 14eh — the gate in the index predicate (27ms/25,895 buffers -> 0.3ms/8 buffers) and `scoring()` 66.2s -> 0.50s with the detail page's outlier panel at 0.007s both clear their bars; `?q=knight` is 12.05s -> 0.62s against a 0.5s bar, 19x and still short, with the residual bounded and named. `dash_rows` 4.34s -> 2.13s. The fourth (`measure` 1.06x) stays unsettleable |
| 63 | The pipeline's lanes, chunks and per-image costs for a 10k images/min scrape | § 14dr — four lanes with round-robin in the CPU pair, `medium` off the card, 14 pool workers, 8-chunk calls, `stats` 2.05x on OpenCV's median |
| 84 | Tell the captioner the medium | § 14ex — shipped: non-pixel images called pixel art 0.805 -> 0.249; "do not name it" frees the opening and buys no subject, -0.014 [-0.044, +0.017] |
| 99 | `/label`'s default deck serves the most label-starved question | § 14ez — the SEEN four still climb and get targets (viewpoint 2,439, outline 1,501, edges 1,956, dither 1,934); reject, pixel art, kind and pref are flat and leave the default deck (`browse_label.QUEUE`) |
| 43 | A rule that may reject without asking | § 14cl-§ 14dc — v9 and v31 certified on two looks; the standing rules are now entries 96 and 76 |
| 46 | Push v36's train tier to its ceiling | closed 2026-09-25, superseded: at most 2% of a population 295k of which is still live, and the gates replaced the loop |
| 66 | The GIF montage in `clean` | § 14ea, § 14ev — 471,835 montages written; the heads read them at least as well as their frames |
| 67 | Refit the taste model and score it per class | § 14el, § 14em — an ordering, not a classifier: 3.8x on the top decile, never predicts a 5 |
| 77 | A reject head trained on every retired row | § 14en — head77's top 20% retired, 89.2% bad |
| 83 | Rerank captions by the content-only cosine | § 14eh — the rerank works; the content-only half is chance |
