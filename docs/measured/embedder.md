# The image and text embedders, the fine-tune, and `emb_image` itself

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

## 3. How much of the corpus is training data (2026-09-01)

Counting pairs overstates them badly. Scored against 32 random images each, so
a text has to beat other images for *its own* image:

| source | pairs | true cos | null cos | lift | beats random | top 1 of 32 |
|---|---|---|---|---|---|---|
| `dataset` | 21,835 | 0.110 | 0.012 | 0.099 | 0.983 | 86% |
| `alt` | 16,809 | 0.124 | 0.017 | 0.107 | 0.933 | 79% |
| `artist` | 41,800 | 0.099 | 0.059 | 0.040 | 0.798 | 27% |
| `title` | 529,844 | 0.092 | 0.069 | 0.023 | 0.696 | 24% |

**A randomly-paired title scores 0.069, above `align.GATE` (0.068).** An
absolute cosine over titles filters on phrasing, not content: it admits
"Beginner pixel artist looking for an indie dev to work with" (0.145) and drops
"platinum band ring vintage antique" (0.003). The null is source-dependent,
which is why `align.py` refuses to compare its sources to each other — the same
conclusion reached from the opposite direction.

So the filter is a rank, not a cosine, and one text may supervise at most 8
images: `artist_text` above the gate is 33,890 pairs made of 1,647 distinct
strings, pack blurbs stamped across every sprite in the pack.

At rank ≥ 0.90 with that cap, held-out excluded: **194,937 pairs over 146,711
distinct texts** — title 157,532, dataset 17,469, alt 14,307, artist 3,845.
`alt` is the surprise: 16.8k pairs nothing was using, at the highest lift in the
corpus.

By corpus source the training set is **72% reddit** (PixelArt 52.3%, IndieDev
12.2%, gamedevscreens 6.7%), and `hf:opengameart` — 264,378 images, 38% of the
corpus — supplies 2.8%. Not a filter bug: those rows hold 1,089 distinct tag
strings and 1,143 distinct descriptions for 264k images, ~240 images per pack,
so the cap truncates them by design. Nothing per-image exists on them to scrape.

## 4. Fine-tuning the verifier: it moved the wrong number (2026-09-02)

One LoRA epoch over the 194,937 pairs (r=16, both towers' attention, 8.0M of
1.14B params, SigLIP's own sigmoid loss, batch 48 at 6.5 GiB, 4,061 steps,
~4s/step, 4.5h on the 4070). Held out: pixelgpt's own test and validation
splits plus all of knownworld (`finetune.HELD_OUT`), 2,142 images.

Coarse grain improved a lot. Fine grain regressed. Crossing the two runs'
towers says which side moved — off-manifold, so a diagnostic and not a
deployable configuration. Tag AUC over 9,557 held-out wd-tagger pairs banded to
0.5–20% document frequency, cluster-bootstrapped by image:

| img tower | txt tower | tag AUC | Δ vs base (95% CI) | cap AUC pgpt / kw |
|---|---|---|---|---|
| siglip2 | siglip2 | 0.6247 | — | 0.9609 / 0.9739 |
| siglip2 | **pixel** | 0.6226 | −0.0021 [−0.0055, +0.0012] | 0.9885 / 0.9880 |
| pixel | siglip2 | 0.6110 | −0.0136 [−0.0193, −0.0080] | 0.9965 / 0.9810 |
| pixel | pixel | 0.6065 | −0.0180 [−0.0244, −0.0115] | 0.9984 / 0.9915 |

Retrieval (`pad bench embed`) also improved: cat@1 0.188 → 0.230, cat-mAP 0.250
→ 0.291, fam@1 0.314 → 0.358, fam-mAP 0.398 → 0.417. The concatenation
`siglip2+pixel` beat both on every retrieval metric (fam-mAP 0.429).

**The whole regression is the image tower.** The adapted text tower is
indistinguishable from base on fine grain while carrying most of the caption
gain; the adapted image tower loses fine grain with or without it. The same
crossing on the smaller attrs-facet set agrees and is larger there: 0.7970
base, 0.8076 adapted-text, 0.7174 adapted-image. Sizes disagree (−0.018 vs
−0.070) because wd-tagger's labels are bad and label noise pulls every AUC
toward 0.5 — **read the wd-tagger figures as floors.**

**Why the image tower.** The loss says: make images whose texts are similar
have similar embeddings. 80% of the pairs are titles, lift 0.023, and a title
names the pack or the post rather than the object — so the image tower
reorganised toward pack-and-genre identity, which is exactly what `cat@1`
rewards and what single-tag AUC punishes. The text tower had an easy win
available (map this corpus's phrasing into an already-rich image space); the
image tower had none, because any movement destroys detail nothing in the loss
pays it to keep. General form: **when the supervision is coarser and noisier
than the representation you already have, adapting the encoder you depend on
can only cost you.** The null table in §3 predicted this before the run.

**So the next run is `pad finetune --freeze-image`**, which adapts the text
tower only. `emb_image` stores image vectors, so freezing that tower means no
re-embed of 694k, no invalidated vectors, and no image-to-image threshold to
recalibrate (`dupes`, `outliers`, `groups.sheetness` never see it). Measured
ceiling: caption AUC ~0.989 with tag AUC flat. Unfreezing the image tower needs
fine-grained supervision that does not exist yet (§2).

**Note the score scale shifts even where the fine-tune wins** — right-caption
cos 0.111 → 0.205, wrong 0.010 → 0.033. `align.GATE` and every threshold
calibrated against siglip2 must be recalibrated, never inherited.

## 4b. `--freeze-image` works, and the image tower is bit-identical (2026-09-02)

§ 4 found the first fine-tune's gain and regression were in different towers:
adapting both lifted caption AUC and cost fine grain. `pad finetune
--freeze-image` adapts the text tower only. One epoch, 4,101 steps, 196,894
pairs, ~4.5h, LoRA r=16 over the text tower's attention (3.98M of 1.14B
params), best step by fine grain = 3500.

Both towers measured on the same held-out set (800 images, 692 fine-grain
pairs from content words of human captions):

| | caption AUC | fine-grain AUC |
|---|---|---|
| base siglip2 | 0.9612 | 0.8761 |
| **`emb_pixel`, text tower only** | **0.9926** | **0.9156** |

**Fine grain went up, +0.0395.** The first run's −0.018 to −0.024 regression is
not merely avoided, it is reversed — so the regression was the image tower
drifting, exactly as the crossed-tower experiment in § 4 said.

Do not compare 0.8761 to the 0.6247 in § 4: that was scored on wd-tagger tags
and this is on human caption content words (TODO entry 12). Both numbers here
are on the same set, which is the point of validating at step 0.

**The image tower is unchanged, and this was verified rather than assumed:**
448 vision tensors, max absolute difference **0.000e+00**; `logit_scale` and
`logit_bias` also untouched. So the 694k stored `emb_image` vectors stay valid,
`dupes`, `outliers` and `groups.sheetness` cannot move, and no re-embed is
owed. Only the text side changes.

**Which is the catch, and it is not small.** Every threshold calibrated against
a base-tower cosine sits on the text side: `align.GATE` (0.068),
`attrs.ARTIST_GATE` (0.10), `notpix`'s cutoff, and whatever `pad search`
returns. Adopting `emb_pixel` for `align` means recalibrating them on the new
tower, on the same bands § 1 used. Until that is done this is a measured model,
not a deployed one.

**The run crashed after training, at the merge.** `out` held the output
directory and the training loop reassigned it to the forward result, so
`save_pretrained(out)` got a `SiglipOutput` four hours in. The adapter
checkpoints are written every 250 steps for exactly this reason and cost
nothing to merge afterwards, so no training was lost. Fixed; the loop variable
is `fwd`.

## 4c. `emb_pixel` is a better verifier, and it moves every gate (2026-09-02)

The vision tower is bit-identical (§ 4b), so `emb_pixel`'s text vectors can be
dotted straight against the 694k stored `emb_image` vectors. That makes the
comparison like-for-like and costs no re-embed.

**Separating a caption that names the subject from one that does not**, on the
809 hand-labelled subjects (AUC of the cosine against `bench.subject_hit`):

| captioner scored | base siglip2 | `emb_pixel` |
|---|---|---|
| florence2 | 0.6469 | **0.7054** |
| qwen3-vl | 0.6525 | **0.6828** |

That is the fine-grained job `align`, `notpix` and `verify-tags` all do, and it
is the number § 1 measured at 0.68-0.76 and entry 1 exists to raise. It rose.

**Every cosine also moves, which is why nothing can be swapped in casually.**
Balanced-accuracy optimum of the same right-vs-wrong split:

| gate | base siglip2 | `emb_pixel` | balanced acc |
|---|---|---|---|
| `ARTIST_GATE` (artist words vs the subject) | **0.0968** | 0.1484 | 0.578 → 0.659 |
| captioner phrase, via florence2 | 0.1200 | 0.1393 | 0.632 → 0.671 |
| captioner phrase, via qwen3-vl | 0.1697 | 0.1508 | 0.637 → 0.655 |

**0.0968 is an independent confirmation of `ARTIST_GATE` = 0.10**, which was
set from the align-score bands in § 2f by a completely different route. On
`emb_pixel` it becomes ~0.148, and the gate gets much sharper (0.578 → 0.659).

**`align.GATE` recalibrated, on its own question.** § 1's split is right-vs-wrong
— the image's own ground-truth caption against another image's from the same
source — not "does it name the subject", and the two optima are not
interchangeable. Re-running that split reproduces § 1 on the base tower, which
is the check that the method is the same one:

| eval set | tower | AUC | balanced-accuracy optimum |
|---|---|---|---|
| pixelgpt | siglip2 | 0.9732 (§ 1: 0.978) | 0.0583 (§ 1: 0.068) |
| pixelgpt | `emb_pixel` | **0.9950** | 0.1183 |
| knownworld | siglip2 | 0.9014 (§ 1: 0.925) | 0.0732 (§ 1: 0.077) |
| knownworld | `emb_pixel` | **0.9238** | 0.1089 |
| hf:lpc-4view | siglip2 | 0.9023 | 0.1849 |
| hf:lpc-4view | `emb_pixel` | **0.9236** | 0.1493 |

Taking the lower of the two original sets, as `GATE` already does, **`GATE` on
`emb_pixel` is 0.109** against 0.068 before. Note which table this comes from:
the subject-naming optima above (0.12-0.17) are a *different* question and were
never a proposal to move `GATE` — that constant answers "is this caption about
this image at all", and only § 1's own right-vs-wrong split can recalibrate it.
That is the split re-run here.

The migration was executed as one commit — `align.MODEL`, `GATE`,
`ARTIST_GATE`, `neighbors.PENDING`'s inlined copy of `GATE`, and a corpus-wide
`pad align --redo` — because half of it is worse than none: a table holding two
towers' cosines cannot be read against one threshold. `notpix` is excluded and
stays on base SigLIP2 (§ 4d).

**Verified after the fact on the cosines actually in the table**, which is what
every consumer reads, rather than on ones recomputed in memory. 694,338 images
rescored at ~360/s (32 min, 2048-phrase batches). The bands reproduce the
prediction to within a rounding step:

| | below gate | | | top band | null |
|---|---|---|---|---|---|
| predicted, recomputed in memory | 0.077 | 0.132 | 0.223 | 0.385 | 0.029 |
| measured, from `align.cos` | 0.077 | 0.133 | 0.223 | 0.385 | 0.029 |

Stored cosines now sit at p5 0.093, median 0.147, p95 0.205. The side effect
worth knowing: **the ungrounded review queue fell from ~127k images to 24,769**
— 0.109 sits lower in the new distribution than 0.068 did in the old one, so
the gate is *looser* in rank terms, at the fifth percentile rather than around
the eighteenth. That is what the calibration asked for on both towers
independently, not a number chosen to shrink the queue, but it means the queue
is now small enough to be read rather than sampled. Nothing has been retired on
this; it changes only what `/?ungrounded=1` shows a human.

## 4d. `emb_pixel` must not touch `notpix`: it is worse than chance there (2026-09-02)

`notpix` scores `max(cos to a not-pixel-art phrase) − max(cos to a pixel-art
phrase)` over the same stored vectors, so it is a candidate for the same
migration. It must not be.

| tower | screenshot-vs-sprite AUC | pixelgpt span (`FLOOR`) | mean |
|---|---|---|---|
| siglip2 | **0.6519** | −0.0811 … +0.0492 | −0.0435 |
| `emb_pixel` | **0.4820** | −0.0413 … +0.0916 | +0.0078 |

The base tower reproduces the recorded calibration (−0.092 … +0.049, mean
−0.043, `FLOOR` 0.049), which is the check that this is the same measurement.
On `emb_pixel` the ranking is **below chance**, and the whole
certainly-pixel-art slice drifts positive — i.e. towards "this is a
photograph".

The reason is the training set, and it is not a bug to fix: every pair the
fine-tune saw was pixel art, so the text tower had no reason to keep "a
photograph" apart from "a pixel art sprite" and did not. It bought in-domain
discrimination and spent out-of-domain discrimination to get it.

**The bands hold, which was entry 1b's stated yardstick.** § 1's
overlap-vs-null curve, recomputed on 3,394 rows that carry both a florence2
caption and human text:

| tower | below gate | | | top band | null |
|---|---|---|---|---|---|
| siglip2, gate 0.068 | 0.042 | 0.090 | 0.161 | 0.230 | 0.029 |
| `emb_pixel`, gate 0.109 | 0.077 | 0.132 | 0.223 | 0.385 | 0.029 |

Monotone on both, and 0.109 is where the `emb_pixel` curve leaves the floor —
the same shape that put `GATE` at 0.068. (These absolute overlaps are higher
than § 1's because the population is every row with human text rather than
align's own scored slice; the shape is what transfers.)

**So the rule for adopting `emb_pixel` is per question, not per stage:** use it
where the question is *which pixel art is this* (`align`, `search`, entry 5's
tag scores, `neighbours`) and keep base SigLIP2 where the question is *is this
pixel art at all* (`notpix`). The labels here are a proxy — the hand-labelled
subjects that read as `photo`, `screenshot`, `render`, `scene`, `ui` — so
0.6519 is not a headline number; the comparison between towers is. § 4e
takes that further: those negatives are largely pixel art, so 0.6519 is not a
measurement of the stage at all. Against negatives that really are negatives
the same zero-shot score reaches 0.92-0.95 per class.

## 4e. `notpix` measured against real negatives: the ranking is fine, the cutoff is not (2026-09-02)

§ 4d's 0.6519 is not a measurement of how well `notpix` works. Its negatives are
the `gt-opus` subjects whose text matches a photo/screenshot/render/ui word — 40
rows out of 873, reading `gameboy screenshot`, `tileset screenshot`, `character
preview ui`, `ui bar`. **Those are pixel art.** § 4d's tower comparison still
stands (the same wrong labels applied to both towers still rank them), but the
absolute number says nothing about the stage.

**So negatives were scraped, three subreddits, one per class that actually
contaminates a pixel-art corpus:** `reddit:itookapicture` (photograph, 120),
`reddit:DigitalArt` (smooth digital painting, 120 — the hard class, because it
is art), `reddit:blender` (3D render, 111). Plus `reddit:gamedevscreens`, which
was already in the store. `pad scrape reddit --sub <x> --limit 120`, no new code.

**The positives must come from the same pipe.** Scored against the clean
dataset slices (pixelgpt, lpc, knownworld) every method returns AUC ~1.0000,
including `pixel_scale` + `n_colors` with no embedding at all. That is not
pixel-art-ness, it is pristine 16x16 PNG versus large reddit JPEG. Against
`reddit:PixelArt` — same subreddit pipe, same clean path, at the cost of a few
percent label noise because r/PixelArt is itself contaminated:

| negative class | zero-shot `notpix` | probe on `emb_image`, 5-fold | `pixel_scale`+`n_colors` |
|---|---|---|---|
| photograph | 0.9485 | 0.9998 | 0.9657 |
| digital painting | 0.9195 | 0.9711 | 0.9195 |
| 3D render | 0.9198 | 0.9943 | 0.9184 |
| game screenshot | 0.9480 | 0.9750 | 0.8828 |

**The prompt list stays.** 5-fold cross-validation flatters the probe, because
each negative class is one subreddit and it can learn the subreddit. Holding a
whole class out — train on three, test on the fourth, which is the real question
since the next contaminant is a class nobody scraped:

| held-out class | probe | zero-shot |
|---|---|---|
| photograph | 0.9793 | 0.9485 |
| 3D render | 0.9623 | 0.9198 |
| digital painting | **0.8585** | **0.9195** |
| game screenshot | **0.8554** | **0.9447** |

The probe loses on half the classes once the class is genuinely unseen. That is
the expected shape: `NOT_PIXEL` enumerates fifteen kinds of negative out of
language priors and stays open-set, a probe trained on three subreddits knows
three kinds. **A learned direction is the wrong upgrade here** — extending the
prompt list is the cheap one, and these sources are a yardstick, not a train set.

**What is actually wrong is `FLOOR`.** Against real negatives:

| cutoff | catches, of real negatives | flags, of r/PixelArt |
|---|---|---|
| `FLOOR` +0.049 | **0.17** | 0.0005 |
| +0.000 | 0.77 | 0.0595 (≈15,000 images) |
| −0.005 (Youden) | 0.80 | 0.0823 |
| −0.030 | 0.94 | 0.3157 (≈80,000 images) |

`FLOOR` is doing its documented job — it is the top of the certainly-pixel-art
span, a floor under any rule, never a cutoff — but the 4,621 images above it are
**17% of what is there**, not most of it. The review queue is built an order of
magnitude too high. r/PixelArt's own scores sit at p50 −0.045, p95 +0.002, so
the useful queue starts around 0.000 and is ~15k images from that source.

Nothing is retired on this, and the bar for doing so is higher than it looks:
`rejects` stores `path`, `sha256`, `source`, `reason`, `meta`, `at` — **no
`id`** — so retiring an image drops its row in `emb_image` and a reversal costs
a re-ingest and a re-embed, not a row move.

## 4f. A learned head over the prompt cosines beats the prompt formula with sources held out (2026-09-14)

§ 4e's probe had three subreddits of negatives. By 2026-09-14 a person had
labelled not-pixel-art across every source: 424 `p` answers in the suspects
decks, whose cards were drawn on the outlier axes and never on `notpix`, so
they are the non-circular set. Against the 4,482 keeps in the same decks
(`probes/medium_gate.py`):

| held out whole | cards (not pixel art) | zero-shot `notpix` | logistic, vector | LightGBM, 24 prompt cosines + vector |
|---|---|---|---|---|
| r/PixelArt | 1,874 (63) | 0.828 | 0.914 | **0.948** |
| r/IndieDev | 381 (211) | 0.704 | 0.837 | **0.890** |
| r/gamedevscreens | 182 (105) | 0.711 | 0.826 | **0.881** |
| hf:opengameart | 611 (25) | 0.978 | 0.968 | 0.976 |

Family folds pooled: 0.953 zero-shot, 0.984 LightGBM (bootstrap 95%
0.981-0.988) - flattered by lpc's 1,542 all-positive cards, which is why the
source rows are the result. Adding 14 file scalars (`pixel_scale`, colours,
`aa`, `dither`, ...) moved r/PixelArt 0.948 -> 0.952, inside the seed spread,
so the head does without them and without § 4e's format shortcut.

§ 4e's objection does not reach this: the features are still the prompt list's
cosines, and a logistic over those 24 alone reaches 0.934 on r/PixelArt. What
was wrong was the fixed max-minus-max, not the prompts.

Which kind, on `human_medium` (`probes/medium_kinds.py`): the nearest MEDIA name
zero-shot is 0.53 balanced accuracy; a multinomial logistic on the vector, 5-fold
over the five kinds with 30+ labels, 0.877. Those labels came mostly from the
notpix queue, so it says a few dozen answers per kind suffice, not what the rate
is. With all seven kinds and family folds (`pad medium --fit`, 2026-09-14):
0.632, and the gap is exactly the starved kinds - digital painting 3/10,
screenshot 0/5, vector 4/7, against 3d render 112/118 and UI/text 107/114.
Hence the medium deck deals a stratum per kind under 100 answers.

## 4g. More prompts help the kind head a little; the file scalars help neither (2026-09-14)

After the v1 deck: 5,645 labelled, 937 not pixel art, 497 with a kind
(`probes/medium_features.py`). 122 prompts = notpix's 24, every kind name,
one-liner and example in `attrs.MEDIA_MEANS`, and 36 hard cases. The 35
scalars are `outliers.AXES` plus `pixel_scale`, native size, `true_colors`,
`was_lossy`, `aa`, `dither`, `sheet`, format and aspect. Paired bootstrap 95%
against v1's features:

| features | P(pixel art) AUC, family folds | kind balanced acc., logistic |
|---|---|---|
| 24 cosines + vector (v1) | 0.9870 | 0.708 |
| 122 cosines + vector | 0.9871 [-0.0004, +0.0011] | 0.721 [-0.002, +0.034] |
| 24 cosines + vector + scalars | 0.9875 [-0.0000, +0.0014] | 0.706 [-0.019, +0.029] |
| 122 cosines + vector + scalars | 0.9869 [-0.0003, +0.0013] | 0.727 [+0.000, +0.040] |

The binary head is equivalent within +-0.0024 AUC on every set, a tenth of
what a held-out source costs it (r/IndieDev 0.919 vs 0.987 pooled). Per held
out source the scalars moved r/gamedevscreens 0.886 -> 0.904 in one set and
not in the other, so one fit each is noise. On the kind head the scalars'
share over 122 prompts is +0.006, inside the seed spread (0.707-0.729): they
stay out, since they would put a join over two tables on every scored chunk.
The prompts stay in - free once frozen. A logistic over the vector could
already form any cosine, so what they add is a prior through the scaler, not
information. LightGBM as the kind head: 0.712 on 122 + vector, no better.

What moved the kind head was labels: 0.632 -> 0.708 on identical features,
from the v1 deck. Weakest still: vector/flat 7/19, screenshot 22/38, digital
painting 21/36.

## 14l. `emb_image` is two encoders, not one (2026-09-05)

Found while collecting entry 11's per-source breakdown, by the § 5 habit of
asking where an input came from: a fresh CPU embedding of an image does not
reproduce that image's *stored* vector. On a 200-image hash sample, **75 of 200
(37.5%) disagree**, median cosine over the sample 1.0000 and minimum **0.7955**
- a bimodal split, not drift.

**The cause is `embed._open`.** It upscales a sprite nearest-neighbour before
the processor sees it, because handing a 16x16 sprite to a 384px encoder is a
24x bicubic upsample that turns every hard edge into a gradient. Rows embedded
*before* that existed hold vectors from the blurred path, and `embed.run_images`
is pending-by-`id NOT IN (SELECT image_id FROM emb_image)`, so a row with a
vector is done forever however it was made. Confirmed exactly rather than
inferred: re-embedding six disagreeing rows through the raw processor with no
upscale reproduces the stored vector at **1.0000** on all six.

**What it costs, measured on the store with no card at all.** Take pairs with
equal `pix_sha` - provably the same pixels - and read their stored cosine, which
must be 1.0 for any two vectors made the same way:

| stored cos | identical-pixel pairs |
|---|---|
| >= 0.999 | 3,600 (90.0%) |
| 0.99 - 0.999 | 0 |
| 0.90 - 0.99 | 71 (1.8%) |
| < 0.90 | 329 (8.2%) |

p05 **0.8874**, min **0.7349**, and nothing in between - the gap between the
modes is the two preprocessings. So **10% of exact copies are not recognisable
as copies in this space**, and they sit *below* § 13's duplicate p50 of 0.98980
and below the recolours: a cross-era copy looks less like itself than a
palette swap does. Every stage that judges by a dot product against
`emb_image` - `dupes`, `notpix`, `outliers`, `groups.sheetness`, `align`,
`neighbours`, `pad search`, and the fine-tune's own pairs - has been reading a
mixture, and the affected third is not a random third: it is whatever was
cleaned first.

**Which vectors are wrong is not readable from the database.** There is no
embed timestamp, and the only test for a row is to embed it again, so the fix
is a corpus re-embed rather than a repair of the affected set. The clean-file
mtimes bound it - every disagreeing row in the sample was cleaned before
2026-08-28 11:20 and every agreeing one after 2026-08-26 11:02 - which is a
diagnosis, not a predicate to run a pass on.

**What is *not* affected, checked the same way.** `emb_naflex` holds 845,414
vectors and **4,000 of 4,000** identical-pixel pairs sit at cos 1.0000 in it -
one encoder, no mixture, because that table was built after the upscale
existed. So the re-embed is `emb_image` alone. `emb_pixel` is not a table:
its image tower is frozen and reproduces `emb_image` exactly (checked here at
cos 1.0000 on three rows), which is why `align` reads the fine-tuned *text*
tower against `emb_image` and works at all. And the
entry-1 fine-tune trained the text tower against these image vectors, so its
measured gains are gains *against a mixture* - the AUCs in § 14m are floors.

## 14m. Entry 11's per-source breakdown: `emb_pixel` wins everywhere (2026-09-05)

Entry 11 asked for a per-source reading of entry 1's caption AUC before
`emb_pixel` replaces `emb_image` anywhere - the worry being that a fine-tune
whose pairs are 52% `reddit:PixelArt` titles helps least on the 38% of the
corpus that is `hf:opengameart`. It does not: the fine-tuned text tower wins on
**all 14 sources** of the hand-labelled set, and wins *largest* on the two
slices that contributed fewest pairs.

AUC is right-caption-versus-wrong-caption with the negatives drawn **within the
same source**, which is the harder question and the one a per-source table is
for. The image vectors are the stored `emb_image` ones for both arms, because
the image tower is frozen - so this ran on the E-cores while the card
captioned, and cost no GPU (CLAUDE.md, "A CPU bench does not need the card").

| source | n | siglip2 | pixel | delta |
|---|---|---|---|---|
| `hf:lpc-4view` | 40 | 0.5715 | 0.6769 | **+0.1054** |
| `hf:opengameart` | 35 | 0.7702 | 0.8248 | **+0.0546** |
| `itch` | 78 | 0.9155 | 0.9515 | +0.0360 |
| `reddit:PixelArtNSFW` | 55 | 0.8529 | 0.8875 | +0.0347 |
| `searx:things` | 56 | 0.7394 | 0.7729 | +0.0334 |
| `reddit:gamedevscreens` | 51 | 0.9153 | 0.9443 | +0.0290 |
| `reddit:IndieDev` | 78 | 0.9064 | 0.9334 | +0.0270 |
| `reddit:PixelArt` | 79 | 0.9218 | 0.9484 | +0.0266 |
| `searx:pixel art` | 53 | 0.9122 | 0.9347 | +0.0225 |
| `pxart` | 41 | 0.8476 | 0.8671 | +0.0195 |
| `reddit:AnimatedPixelArt` | 58 | 0.9059 | 0.9195 | +0.0136 |
| `pixelgpt` | 78 | 0.9732 | 0.9855 | +0.0123 |
| `freepixel` | 80 | 0.9497 | 0.9590 | +0.0093 |
| `sprites-5class` | 78 | 0.9430 | 0.9502 | +0.0072 |
| mean over sources | 860 | 0.8660 | 0.8968 | +0.0308 |

**The leakage question, asked before the table is used.** The fine-tune's pairs
are `dataset` captions and `artist_text`, and `HELD_OUT` excludes only
`knownworld` and pixelgpt's own test split - so 303 of these 860 images were
themselves training pairs, under a different caption than the one scored here.
Split on it:

| | n | siglip2 | pixel | delta |
|---|---|---|---|---|
| image was a training pair | 303 | 0.9371 | 0.9647 | +0.0276 |
| image was not | 557 | 0.9325 | 0.9528 | +0.0203 |

The unseen half keeps three quarters of the gain, and pixelgpt's held-out rows
(+0.0123) are the leak-free floor. So the answer to entry 11 is yes with a
number: the cutover is safe per source, and the slice it helps most is the one
this file has been calling text-poor.

## 14v. `embed-image` is 61.5 img/s, so entry 22 is 3.8 hours (2026-09-05)

Nothing in `docs/` recorded an `embed-image` rate, which made "re-embed
`emb_image`" an unbounded commitment on 845,414 rows. Measured on rows that
already have vectors, so the number arrives before the irreversible half
(`probes/embedrate.py`): **61.5 img/s at 93% utilisation and 187W of a 200W
cap**, warm, over 5,488 images after discarding the first 512 to model load and
warmup. All 6,000 paths decoded, so there is no hidden loss rate.

The card is saturated, so this is a ceiling rather than a config left on the
floor - unlike § 14f and § 14g, where a stable rate next to 45% and 30%
utilisation was the whole finding. **845,414 rows is 3.82 h**, and `align`
behind it is ~55 min (§ 14i), so entry 22 is **~4.8 h of card** end to end.

**The first reading of this said 3.4 img/s and 69.75 hours.** `image_batches`
yields `(paths, vecs)` per batch and the probe counted `len()` of the tuple -
2 an batch instead of 32 - so it timed 94 batches and reported 188 images.
What caught it was the rule this file exists to enforce: `nvidia-smi` said 88%
and 177W throughout, and a saturated card doing 3.4 img/s of ViT-L is not a
result, it is a broken instrument. The utilisation reading is worth as much
when it *refutes* the rate as when it explains it.

## 14w. Entry 22 needs no delete, and `INSERT OR REPLACE` never worked on vec0 (2026-09-05)

Entry 22 said "`DELETE FROM emb_image` in batches, then the `embed-image` stage
the pipeline already runs", and that "no new code is wanted: the delete *is*
the whole change". Both halves are wrong, and the second is why the first
looked necessary.

`embed.run_images` pends on `id NOT IN (SELECT image_id FROM emb_image)`, so
**the delete was only ever a way to make rows pend** - not a requirement of the
write. Its price was the whole corpus blind for the 3.82 h of the pass (§ 14v):
`dupes`, `notpix`, `outliers`, `groups.sheetness`, `align`, `neighbours` and
`pad search` all read that table, and it violated this repo's oldest rule for
nothing.

**The replacement is an id watermark**, the same idiom `caption.run` already
uses for its `redo` epoch and for the same reason - during a re-run "already
done" cannot be "has a row", so a 3.8h pass needs some other way to resume.
Rows go in `id` order and `store` commits per batch, so the last id yielded is
an exact resume point, and `pad embed siglip2 --redo <id>` restarts there.

### The bug the unit test found before the pass did

`store()` wrote `INSERT OR REPLACE INTO emb_image`, and **sqlite-vec v0.1.9
does not implement REPLACE on a vec0 primary key** - it raises `UNIQUE
constraint failed on emb_image primary key`. So the clause had been a plain
INSERT for as long as it had been written that way, and nothing noticed,
because the only caller selected rows that had no vector. Pointing a re-embed
at it would have failed on the first batch of a 3.8h job.

`UPDATE emb_image SET embedding = ? WHERE image_id = ?` **does** work, and is
what `store(..., replace=True)` now does, falling back to INSERT for the rows
in an id range that genuinely have no vector yet. Checked directly against the
extension rather than assumed:

| statement | vec0 v0.1.9 |
|---|---|
| `INSERT OR REPLACE INTO t (image_id, embedding)` | **UNIQUE constraint failed** |
| `UPDATE t SET embedding = ? WHERE image_id = ?` | OK |

The test that caught it is the one that asserts the stored vectors **changed**.
An earlier version asserted only that the row count never dipped or grew, and
that passes against a table nothing is written to at all.

### Two more things the dry run found

**`ingest.unusable` must not fire during a redo.** A row being re-embedded
already has a vector, so it is in nobody's pending set and cannot starve the
stages below it - which is the entire justification for that call. Left in, one
transient decode failure would delete the clean file of a perfectly good row,
or retire it, with 845,414 chances to do so.

**The CLI path had no `clean_path IS NOT NULL`.** The pipeline's stage passes
`CLEANED`; `cmd_embed` defaulted to `where="1"`. On the normal path that is
harmless - an uncleaned row has no vector and is pending `clean` anyway - but a
redo would have re-encoded those rows *from the JPEG-damaged original*, which
is the exact dependency CLAUDE.md says every GPU stage carries.

### It works, measured on the store

`probes/reembedcheck.py`, run against the live corpus with the pipeline stopped:

* 4,000 identical-pixel pairs, **400 below cos 0.99 - 10.0%**, reproducing
  § 14l's headline figure exactly.
* Re-embedding 27 rows through `run_images(redo=...)`: `emb_image` **845,414 ->
  845,414**. Nothing deleted, nothing added.
* **20 of 20 repaired pairs now >= 0.999**, minimum 0.9998, from 0.7352-0.7610
  before. That is entry 22's stated yardstick, collected on a sample before
  the pass rather than after it.

The probe's first query also ran past ten minutes with no output: two
`IN (SELECT image_id FROM emb_image)` clauses beside a self-join each build a
transient index over 845,414 vec0 rows. The join alone is `SCAN a` + `SEARCH b
USING idx_pix_sha`; the vector lookup belongs in Python, one primary-key hit
per candidate. § 13c's lesson, on the virtual table this time.

## 14y. Entry 22 landed: `emb_image` is one encoder now (2026-09-05)

The re-embed ran `./gpu-job.sh reembed` from 14:37 to 18:29 - **3h52m against
the 3h49m § 14v predicted** - and `align --redo` behind it rescored all
845,414 rows by 19:12, leaving 5,663 below `GATE` 0.109. `emb_image` held its
row count throughout: `store(replace=True)` overwrites in place, so no stage
that reads the table was ever blind (§ 14w).

**The yardstick is § 14l's identical-pixel table, re-read on the same query:**

| stored cos | before | after |
|---|---|---|
| >= 0.999 | 3,600 (90.0%) | **4,000 (100.0%)** |
| 0.99 - 0.999 | 0 | 0 |
| 0.90 - 0.99 | 71 (1.8%) | 0 |
| < 0.90 | 329 (8.2%) | 0 |

p05 **1.0000**, p50 1.0000, min **1.0000**, against p05 0.8874 and min 0.7349
before. That is what `emb_naflex` already measured (4,000 of 4,000) and what a
single-encoder table has to give. The 10% of exact copies that could not
recognise themselves are gone, and `dupes`, `notpix`, `outliers`,
`groups.sheetness`, `align`, `neighbours` and `pad search` are reading one
encoder for the first time.

**What this unblocks and what it invalidates.** Entry 26 (the neighbour vote)
was blocked on exactly this and is now the cheapest unbuilt feature on the
list. Anything read off a k-NN over `emb_image` *before* today was read off the
mixture - § 14m's per-source AUCs and the entry-1 fine-tune's gains are floors,
as § 14l already said, and the duplicate distributions in § 13 were measured
across it. That includes this file's own tag-verification column: § 14p and
§ 14x's `cosine` scorer reads the stored vectors, so the 0.6120 there and the
0.7266 ensemble fitted over it are both pre-re-embed. Re-running
`pad verify --ensemble --set tags -n 1000 --seed 0` is minutes on the E-cores
and is owed before entry 26 is scored against it.

**One operational note, because it cost half an hour.** `reembed-pass.sh`'s
`align --redo` died on `db.StaleSchema` - the DDL had moved while the pass ran
- and the message it printed named a command argparse rejects (`pad migrate
--db ...`, fixed in 7ddbe90 to `pad --db ... migrate`). A long detached pass
should be started from the same commit it will finish on.

## 14ax. Entry 1's second run finished a day ago, is 0.001 *below* the first, and the bench its own entry prescribes cannot see it (2026-09-07)

The run TODO called "entry 1's second epoch" started 2026-09-06 00:5x and
finished at **04:09 the same night**, and nothing collected it. Three things
came out of collecting it a day late, and the smallest of them is the number.

**It was not a second epoch.** `finetune.train` loads `embed.IMAGE_MODEL` -
base SigLIP2 - every time, so this was a *retrain on a bigger pair set*, not a
continuation. The evidence is in its own log: `baseline capAUC 0.9612 tagAUC
0.8761`, identical to four places to run 1's baseline, which is base SigLIP2
and not `emb_pixel`. Calling it an epoch is what made `capAUC 0.9916` read as
progress.

**The extra pairs bought nothing measurable.** 1,081,267 candidates scored,
**405,918 survive** `rank >= 0.9` and the cap of 8, against run 1's 194,937 -
2.08x, which is `hf:lpc-4view`'s per-image captions arriving (entry 11 was
right that they were the missing text, § 14m). Early-stopped at step 5500/8456
on patience 4, so it converged by its own rule rather than being cut off:

| run | pairs | capAUC | tagAUC |
|---|---|---|---|
| base SigLIP2 | — | 0.9612 | 0.8761 |
| 1 (§ 4b) | 194,937 | **0.9926** | **0.9156** |
| 2 (2026-09-06) | 405,918 | 0.9916 | 0.9128 |

**-0.0010 caption AUC and -0.0028 tag AUC**, on the same 800 held-out
`knownworld` images with the same seed. That is not "no difference" until it
has a bound: the run's own last six validations wobble by ±0.0006 on both
metrics, and an AUC over 800 pairs carries a standard error near 0.003, so the
two runs are **equivalent within ±0.003 caption AUC** - a tenth of the +0.0304
the fine-tune itself is worth, and a thirteenth of its +0.0367 on tags. Doubling
the pairs from the same source distribution moved this model by at most a tenth
of what training it at all did.

**The yardstick in entry 1 was the wrong instrument, and § 14ae had already
said so in one line.** The entry reads "`pad bench embed siglip2,pixel` first,
because it embeds its own 500 images". Run with `--freeze-image` the image
tower does not move, so that bench is scoring the same vectors twice. Measured
both ways, on the E-cores beside a live pipeline:

| model | cat@1 | cat-mAP | fam@1 | fam-mAP |
|---|---|---|---|---|
| siglip2 | 0.186 | 0.250 | 0.310 | 0.397 |
| pixel | 0.190 | 0.249 | 0.316 | 0.400 |

...and the weights say where even that 0.004 comes from. Against the base
checkpoint, **all 448 vision tensors differ and none by more than 0.0039
relative** - which is exactly bf16's 2^-8, the dtype the merged model is saved
in - while **108 of 438 text tensors** are adapted, some by orders of
magnitude. So the image tower is unchanged as promised, the bench delta is two
images of 500 changing rank under save-dtype rounding, and **the only honest
verdict on a `--freeze-image` run is `finetune.validate`'s two AUCs**, which
the training log already prints for free. 20 minutes of E-core to learn what
one `torch.equal` over the safetensors answers in seconds.

**And `align` has been running on it since 04:09.** `align.MODEL` is `"pixel"`,
and `align` computes its text vectors live rather than reading `emb_text`, so
every score written since that night came from run 2's text tower against a
`GATE` (0.109) calibrated on run 1's. On the bound above, nothing is owed a
re-score - the towers are equivalent within the metric's resolution - but the
gate is a threshold on a cosine whose text side was replaced without anyone
deciding to replace it. Re-reading it is § 4c's two AUC curves, which is CPU.

Repro (no card at any point):

```bash
grep -E 'baseline|capAUC|pairs survive' logs/pad-job-entry1.log
taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python -m pad bench embed siglip2,pixel
```

## 14ba. The image tower has gradient available, and it is free: 42% of proved variant families lose to a random negative (2026-09-08)

Entry 1's remaining half is the image tower, and the reason it sat unstarted is
that it "needs per-image supervision" nobody has: wd-tagger's tags are a
frequency prior (§ 14u), the answer key is 1,097 images, and `attrs` facets are
thin. That framing missed the supervision the store already proves. `variants`
groups **55,285 families over 393,127 images** by exact `copy` and `recolour` -
no human, no model, no threshold - and every family is a positive pair.

The kill-gate for a contrastive run is not "do positives score high", it is
**does the positive already outrank every negative**, because that is where the
loss is zero. `probes/emb_margin.py` reads stored `emb_image` vectors only - no
card, no forward pass, 500 families against a 20,000-image background:

| | |
|---|---|
| positive cos (family's weakest link) | p10 0.9372, p50 **1.0000** |
| hardest negative (best of 20,000) | p50 **0.9877**, p90 1.0000 |
| margin | p10 **-0.0439**, p50 +0.0034 |
| **families whose margin is <= 0** | **210 of 500 (42%)** |
| families within 0.05 of violating | 480 of 500 |

So for two families in five there is an unrelated image closer to a member than
the family's own weakest link, and the loss on those is large. Three checks
before that is believed:

**The space is not simply compressed.** Background cosine is p50 0.7053 and p99
0.8990, and the median query has **2 of 20,000** images above 0.95. The top end
is crowded; the space is not.

**The negatives are not near-duplicates `variants` failed to prove.** That would
make them false negatives and training on them would push apart two crops of one
drawing. Over the 210 violations the phash Hamming distance between the query
and its winning negative is **p50 30 of 64** - indistinguishable from random -
and only 2 are within 8.

**They are not hubs.** 198 distinct negatives for 210 violations, top count 3.
It is a property of the population, not of a handful of degenerate vectors.

**It is not explained by image size, and that is not the same as being flat.**
Split by area the violation rate is 42% / 40% / 42% across `<=64x64`,
`64k..256px` and `>256x256`. That reading was quoted as "not the sprite tiles"
and it was over-claimed: pixel dimensions do not measure how much of a tile is
*drawn on*, and a 64x64 cell that is 95% transparent is a different population
from a 64x64 dense sprite. Split by ink (`1 - alpha_ratio`, the opaque fraction,
taken over the family's most-inked member) the effect is strongly structured and
stable over three draws of 600 families:

| ink | n | margin p50 | violating |
|---|---|---|---|
| <= 5% (near-empty cells) | ~270 | +0.0060 | **26 - 31%** |
| 5 - 20% | ~250 | +0.0036 | 44 - 47% |
| **20 - 50%** | ~65 | **-0.0188** | **70 - 80%** |
| > 50% | ~14 | +0.0740 | 0 - 28% (n too small) |

So the violations concentrate on tiles that carry *real content*, not on blank
canvases - the opposite of what the contact sheet's worst-30 suggested, because
sorting by worst margin selects a tail that is mostly near-empty cells. For
training this is the good direction: the gradient is on drawings. It also names
the one filter the sampler needs, which is a predicate and not an architecture -
drop the `ink <= 5%` families, where "separate these two" means separating two
almost-empty canvases and the loss is a licence to overfit background.

What is *not* established: nothing here has looked at the images. phash says the
winning negatives are unrelated and the captions that exist agree, but most of
these rows have no `merged` caption yet, so "the negative is a true negative" is
carried by phash alone. That is the one thing to check by eye before booking a
training run - a contact sheet of 30 violations, not a pass.

**The cost this reprices is the cutover, not the training.** An image tower that
moves invalidates every stored `emb_image` vector: a re-embed is ~4.7h at the
measured 61.5 img/s (§ 14v), and `notpix`, `dupes`, `outliers`,
`groups.sheetness` and `align`'s `GATE` are all thresholds calibrated on
siglip2 cosines. That recalibration, not the LoRA, is the entry's real hours.

## 14bb. `emb_image` is nowhere near isotropic, and making it isotropic fixes nothing we have (2026-09-08)

LeJEPA's claim is that the optimal embedding distribution is isotropic Gaussian
and that every other SSL recipe's heuristics - stop-gradient, EMA teacher,
whitening - exist only to approximate it; SIGReg enforces it directly. That
makes the question askable off stored vectors, before any training, and in two
halves. `probes/aniso.py`, 40,000 random `emb_image` rows, 1152 dims:

| | measured | isotropic would be |
|---|---|---|
| \|\|mean vector\|\| | **0.8264** | 0.0050 |
| pairwise cosine | p50 **+0.6827**, p99 +0.9191 | 0 ± 0.0295 |
| effective rank | **113.6** of 1152 | 1152 |
| top eigenvalue | 16.6% of variance (top 10: 41.8%) | 0.09% |

The vectors are a narrow cone: nearly parallel on average, using a tenth of the
directions available. On the paper's own terms this corpus is close to the
worst case, which is the encouraging half. The other half kills it.

**Subtracting the mean makes it isotropic for free, and changes nothing that
matters.** Centred pairwise cosine is p50 **-0.0280**, so the cone is a rigid
offset rather than a curved manifold. Re-running § 14ba's margin on centred
vectors:

| | raw | centred |
|---|---|---|
| background cosine p50 | 0.6839 | **-0.0437** |
| images above 0.95 per query | 2 of 20,000 | **0** |
| margin p50 | +0.0031 | +0.0104 |
| within 0.05 of violating | 486 of 500 | 353 of 500 |
| **families violating** | **211 of 500 (42%)** | **206 of 500 (41%)** |

Typical separation improves and the *errors do not move*. So the property LeJEPA
is built to install is one we violate spectacularly and one whose absence is not
causing our failures: 41% of proved variant families still lose to a random
negative in a perfectly isotropic space. Isotropy is not the binding constraint
here; knowing what a sprite is, is.

**Feasibility is better than it looks, and is not the reason to decline.** 53%
of the corpus (552,007 of 1,037,304 cleaned) is natively **<=64x64** and 60% is
<=128. At 64x64 the whole corpus is a **12 GB** uint8 memmap against 78 GB free,
so the decode that dominates every SSL epoch disappears; a ViT-S at 64 tokens is
~2 days of 4070 for a 100-epoch run. That is a bookable pass by this repo's
standards. The reasons to decline are the two above it and one more: a
JEPA-family model is **image-only**, and `align`, `notpix`, `pad search` and
entry 5 are all cross-modal, so it cannot replace `emb_image` for its actual
consumers without a text tower bolted on - which is an unpublished architecture,
not a documented dependency.

**What would revive it.** Entry 1's image-tower LoRA on `variants` pairs is the
same question asked at 1/20th the cost, and its result is the gate: if adapting
SigLIP2 closes § 14ba's 42%, the domain gap is adaptable and a from-scratch
model is redundant; if it does not budge, the ceiling is in the pretrained
features and this becomes the entry.

## 14bc. The image tower's training path, and the two things the sampler had to be told (2026-09-08)

`finetune.train_image` is entry 1's other half: LoRA over the vision tower,
supervised by `variants` families rather than by (image, text) pairs. It reuses
`train()`'s LoRA, its gradient-checkpointing incantation (both halves of which
are load-bearing on a 12GB card) and its two-AUC validator; what is new is the
sampler, the loss and the selection rule. Three of those four were decided by a
measurement rather than by taste.

**The pairs.** 66,741 from families above the ink floor, over 96,476 distinct
images - against 194,937 for the text run, and free. `variants` proves `copy`
and `recolour` exactly, so unlike the text pairs there is no `RANK_MIN` to
separate supervision from phrasing.

**The ink floor is the one filter, and § 14ba is why.** Split by opaque
fraction, the share of families whose weakest link loses to a random negative
runs 26-31% below 5% ink, 44-47% at 5-20% and **70-80% at 20-50%**. Below the
floor "tell these two apart" means telling apart two near-empty canvases, where
the only separable thing is the background - and those families are ~45% of the
population, so uncapped they *are* the gradient, in the same way asset-pack
blurbs were before `TEXT_CAP`. `FAM_CAP = 4` is that same lesson: one family has
557 members and 154k available pairs.

**The drift anchor is free, and it is the whole reason this is attemptable.**
Adapting the image tower is what took fine grain 0.6247 -> 0.6110 (§ 4), so it
has to be trained on a leash to the frozen base. The obvious implementation
keeps a second 1.14B-param tower resident, which a 12GB card does not have room
for beside the trainable one. It is not needed: **every training image's base
embedding is already in `emb_image`** (5,000 of 5,000 sampled), so the anchor is
a table read.

**Selection reads the margin, not the tag AUC.** § 14ba's violation rate is what
the run exists to move; tag AUC is the guard. Picking the checkpoint with the
best tag AUC picks the tower that moved *least*, which is this run's null result
wearing the yardstick's clothes - so the rule is lowest violation rate subject to
tag AUC within 0.01 of the best seen.

**And the metric needed its own held-out families.** The natural move is to
score on `HELD_OUT`, the split the text run uses. Between them `knownworld` and
`pixelgpt`'s test split hold **6** variant families, which is a coin toss and
not a metric. `MARGIN_MOD` reserves ~2% of families by a deterministic slice of
`variant_id` instead: `families()` drops them, `marginset()` keeps them, 150 are
scored against a fixed 1,200-image background, and the leak check is 0 of 2,004.

**One caveat the sampler cannot fix, and it is a sampling question not a bug.**
The pairs are **86% `hf:opengameart`** (57,043 of 66,739, then `hf:lpc-4view`
6,927 and `reddit:PixelArt` 1,221), because that is what `variants` finds
families in. Anything measured off this run is source-weighted toward one
collection unless it is split, which is § 14af/§ 14ah's lesson arriving in a new
place. The reserved margin families carry the same skew, so the violation rate
should be read per source before it is read pooled.

**And `--limit` had to be made representative.** It slices the front of
`families()`, and `variant_id` runs with ingest, so the unshuffled prefix was
one source: the first 2,000 pairs were 1,726 `hf:opengameart` before a
deterministic shuffle and are now in the corpus's own proportion. The kill-gate
run *is* a limited run by definition, so the bug would have landed exactly where
it is least visible - the smoke test passes either way, and the number that came
back would have been about one collection.

Written and tested on the E-cores while the pipeline held the card
(`tests/test_finetune_image.py`, plus a CPU smoke run - `train_image` honours
`PAD_DEVICE` for exactly that reason, since finding a shape bug inside the
window booked to measure the run is the way that window gets spent).

**The smoke run needs `--batch 2`, and gradient checkpointing is not the knob.**
12 steps of batch 8 did not finish in 15 minutes on the E-cores, so the obvious
move was to drop checkpointing on CPU - it buys memory by recomputing every
forward, and the box has 78GB free. That replaced the timeout with **14.5GB of
resident activations and a kill**: 27 layers x 729 tokens x batch 8 in float32
is exactly what it had been buying back. Checkpointing stays on everywhere and
the batch is what shrinks. (The pipeline was untouched throughout - `oom (24h)`
0, up 12:06 - because it runs in its own scope, which is what `run-all.sh` is
for.)

**The smoke's loss is ~71 at batch 2, and that number is the § 14ba finding
again.** SigLIP's own `logit_scale` is ~118 and its bias ~-12.7, so a positive
at cosine 0.99 scores ~104 and costs nothing; the loss is almost entirely the
*off-diagonal*, where an unrelated pair at cosine ~0.98 scores ~103 and pays all
of it. A loss dominated by the negatives is what "two different families look
identical to this tower" reads as from inside the training loop, which is the
encouraging direction - but it also means the gradient arrives at a scale
`train()` never saw (its text pairs sit near the null), so the first real run
should be watched for the LR being too high rather than assumed stable at the
2e-5 chosen for it.

Nothing is trained yet, and `emb_pixel_img` is a separate name from `emb_pixel`
on purpose:
that model is deployed, `align` scores the corpus with it, and its image tower
being bit-identical to base is what keeps 1.03M stored vectors valid.

## 14bi. The image tower's kill-gate: the margin moves 40.0% -> 26.7%, and the leash is what makes it affordable (2026-09-08)

Entry 1's image half, run twice on the card. Both runs adapt the vision tower
of `emb_pixel` on `variants` pairs; they differ only in `DRIFT`, the weight of
the anchor to the frozen base embedding.

| | tagAUC | capAUC | violating (1.2k bg) |
|---|---|---|---|
| baseline (`emb_pixel`) | 0.9197 | 0.9922 | 28-29% |
| `drift=1` step 250 | 0.9085 | 0.9901 | 11.3% |
| `drift=1` step 500 | **0.8807** | 0.9838 | 10.0% |
| `drift=1` step 750 | 0.8829 | 0.9844 | 11.3% |
| `drift=4` step 180 | 0.9123 | 0.9912 | 12.0% |
| **`drift=4` step 420** | **0.9094** | 0.9908 | **10.7%** |
| `drift=4` step 600 | 0.9103 | 0.9909 | 12.7% |

**The leash is the whole difference.** Both runs reach the same floor - nothing
below ~11% is available at either setting - but `drift=1` pays 0.039 of fine
grain for it and `drift=4` pays 0.010. That is § 4's regression reproducing
exactly where § 4 said it would, and being bought off rather than avoided. The
caption gain the text run bought is intact throughout (0.9922 -> 0.9908).

**The in-loop number is not the entry's number.** `finetune.margin` scores
against a 1,200-image background because that is what fits between two chunks
of gradient, and a violation rate falls as the background shrinks. Re-measured
live under both models at corpus scale (`probes/imgmargin.py`, 150 reserved
families, 11,001 background):

| | violating | margin p10 | margin p50 |
|---|---|---|---|
| `siglip2` | **40.0%** | -0.0380 | +0.0100 |
| `emb_pixel_img` | **26.7%** | -0.0225 | +0.0189 |

40.0% against § 14ba's 42% is the two probes agreeing, which is the check that
the setup is the same one. So the real gain is **a third of the violations, not
the two-thirds the training loop reports** - and that gap is the metric's
background size, not the model.

**Three silent bugs, one shape.** Each returned a plausible number rather than
an error, and each was a wrong *population*:

* SigLIP's `logit_scale` 118 / bias -12.7 are image-text numbers. Image-image
  cosines here sit at 0.79, so **97% of the loss fell on ordinary unrelated
  pairs and exactly 0.000 on the positives** - a gradient that collapses the
  space. `PAIR_SCALE/PAIR_BIAS = 40/-38` puts the boundary at cos 0.95.
* `marginset`'s background was `ORDER BY random()`, which sqlite cannot seed:
  the same untrained model read **29.3% and 28.0%**. Seeding a permutation was
  not enough either, because `clean_path` is still being filled and the list
  being indexed grows underneath it. A fixed slice of the id space is stable
  against both.
* `probes/imgmargin` first drew its background with `ORDER BY id LIMIT n`, which
  is the oldest ingest and one source. It read **2.7% violating on stock
  siglip2** - a verification that makes the untrained model look already fixed.

**What is not measured, and it is the entry's actual claim.** The margin is a
proxy. "One model improved is eleven stages improved" needs a *stage* to move,
and none has been asked: `dupes`, `neighbours`, `notpix` and `align` all still
run on `emb_image`. The cheap next question is `pad bench embed
siglip2,pixel_img` - 500 images, and unlike § 14ax's attempt it can actually see
this run, because this one moves the vision tower. Nothing should be re-embedded
before a stage-level number exists: the cutover is ~4.7h plus five thresholds
(`notpix`, `dupes`, `outliers`, `groups.sheetness`, `align.GATE`) re-read.

**The run, exactly.** `emb_pixel_img` is `drift=4`, best checkpoint **step
420** of 600:

    ./gpu-job.sh imgdrift .venv/bin/python -m pad finetune --image \
        --limit 14400 --batch 24 --val-every 60 --drift 4.0

66,741 available pairs, 4,018,176 trainable params (0.35% of 1.14B), lr 2e-5 on
OneCycle, **4.0 s/step** with the card at 100% and 197W of a 200W cap - so the
whole gate, both runs plus two verifications, was under three hours of card.
`--limit` is not optional there: it is what bounded the window. It is also what
sends the merged model to **`emb_pixel_img-smoke`**, because `outdir` treats any
limit as a smoke run (deliberately - a 50-step smoke once landed on the real
4,061-step model). The model was moved into place afterwards; a full-epoch run
would not need that, and nothing else in the repo reads the `-smoke` name.
`embed.IMAGE_MODELS` carries `pixel_img` so `pad bench` and `pad embed` can
address it, and it is a separate entry from `pixel` on purpose: `pixel` is
`--freeze-image` and its vision weights are bit-identical to siglip2, which is
what keeps 1.03M stored vectors valid.

Two smaller things the runs left behind. Both runs wrote checkpoints into one
`CKPT` directory as `img<step>`, and only avoided overwriting each other because
250/500/750 and multiples of 60 do not collide. And the selection rule's flat
0.01 tolerance let step 420 displace step 180 by taking 1.3 points of margin for
0.0029 of tag AUC, which is not a trade anyone would make deliberately.

**The CPU half of the refill is done too, in one detached job on cores 8-19
while the card trained.** `pad variants` re-signed the 222,804 rows whose
signatures the pass dropped, `pad variants --group` rebuilt both relations from
them - **copy 25,206 groups / 70,637 images, variant 29,616 / 333,894**,
against 55,285 families over 393,127 images before the repair, so the family
structure survived a fifth of the corpus changing pixels - and `pad outliers`
re-measured every dropped `stats` row. All three pending sets are back to 0.
What is left is the card's: **216,887 images to re-embed** and the captioners
behind them.

`probes/repair_changed.py` is the join, and the id list it writes is what the
caption retirement was given.

And the view that started this reads correctly now. The top of `/outliers` on
`dom_share` is 24 images of a small dark sprite on a large flat field - which
is what that axis says it means - instead of 24 blank derived PNGs.

## 14bg. Entry 36: retrieval cannot see the image tower at all, and the duplicate cosine goes 0.4505 -> 0.8393 (2026-09-08)

Entry 36 asked for a number about `emb_pixel_img` that is not the objective it
was trained on. Two instruments, both on the E-cores with the pipeline up
(`PAD_DEVICE=cpu`, cores 8-19, § 14b).

**The bench the entry prescribed sees nothing.** `pad bench embed
siglip2,pixel_img`, 500 pixelgpt sprites:

| model | cat@1 | cat-mAP | fam@1 | fam-mAP |
|---|---|---|---|---|
| siglip2 | 0.186 | 0.250 | 0.310 | 0.397 |
| **pixel_img** | 0.194 | 0.246 | 0.312 | 0.383 |
| siglip2+pixel_img | 0.200 | 0.257 | 0.316 | 0.395 |

The entry's yardstick was "cat@1 and fam@1 no worse than siglip2" and it is met
- so the -0.0103 of fine grain (§ 14bi) does not show up as a
retrieval loss and the cutover is not dead on this. But the entry also expected
the margin's 40.0% -> 26.7% to *appear* here, and it does not: +0.008 and
+0.002, with both mAPs slightly down. **The bound:** one arm's 95% interval at
n=500, p~0.19 is +-0.034, and that is conservative because both models are
scored on the same 500 images. The scale it is a fraction of is this same
instrument's own: the **text** tower moved cat@1 0.188 -> 0.230, **+0.042**
(§ 14ax's table). So a text-run-sized gain would have been visible and is not
there; anything under ~0.03 this probe cannot see. That is now twice `pad bench
embed` has failed to resolve a fine-tune - § 14ax for a reason specific to
`--freeze-image`, and this one for plain lack of power - and the honest reading
is that 500 sprites is not the instrument for an embedder change of this size.

**The other instrument does see it, at 0.34 of AUC.** `probes/dupes_sep.py`
re-asks § 13 on § 13's own population - dhash pairs whose stored cosine is
above 0.98 - classified by `variants.relation()`, which proves `copy` and
`recolour` from the files. 1,171 pairs / 2,166 images, held out (below):

| | AUC exact-relation vs not | recolour p50 | moved p50 |
|---|---|---|---|
| `emb_image` (SigLIP2) | **0.4505** [0.4142, 0.4877] | 0.98402 | 0.98474 |
| `emb_pixel_img` | **0.8393** [0.8145, 0.8640] | 0.99188 | 0.98210 |

**§ 13 is not merely reproduced, it is sharpened.** That section said the four
classes are identical to five decimal places and quoted no bound; with one, the
old vectors are **significantly below chance** - a proved recolour sits very
slightly *further* apart than a pair that merely moved. The new tower clears
0.81 at the bottom of its interval, and it does it from both directions:
recolours pull together (+0.0079 p50) and moved pairs push apart (-0.0026).
This is a stage-level result and not the training objective - `dupes` is the
first of the seven judgements entry 36 named to give an answer.

**Three corrections the number needed before it could be quoted, each worth
more than a decimal place.**

* **Held-out is not optional here.** `pixel_img` trains on `variants`
  positives, which are proved copies and recolours - the same class this probe
  scores. Drawn from the corpus at large the AUC is **0.9094**; restricted to
  pairs the run cannot have seen (`variant_id % finetune.MARGIN_MOD = 0`, or no
  `variant_id` at all) it is 0.8393. **0.07 of that headline was the training
  set**, and the first draw's baseline moved too (0.6095 vs 0.4505), because
  contaminated positives are also *easy* positives.
* **`relation()` has three outcomes, not two.** `"different canvas"` is what it
  says when it could not compare the files at all - shapes differ and
  `_unscale` found no integer factor - and scoring that as a proved relation
  put 27 of 63 "positives" in the arm on the first held-out draw. It is now in
  neither arm and the probe prints how many it dropped.
* **A proved relation is only ~9% of the held-out band**, so an unstratified
  400 pairs is 36 positives and a CI spanning chance ([0.336, 0.548]). The draw
  is stratified on equal `shape_sha`; the labels still come from `relation()`
  on the files and an AUC does not move with the class ratio, so only the
  sampling changed - 342 positives for 2,166 images instead of 36 for 782.

**`pair_verdicts` can never be an instrument of this kind, and that is
structural.** 108 hand-typed pairs, **3 with both sides live**. *(Both counts
are wrong - the join missed every cleaned image. § 14bj has 82 of 166, and
this paragraph's conclusion does not survive it.)* /pairs is the
view where a person names a pair *and retires one side of it*, so a labelled
pair has a retired member by construction and `ingest.retire` drops its
vectors. `frame` is written down nowhere else - a GIF is one `images` row - so
the animation-frame class of § 13's table cannot be scored against any stored
vector at all. Anything that wants it has to embed the retired files, the way
`pad reject-like` does.

**A control, for what the probe is worth.** Off the band, on pairs proved from
the signature columns corpus-wide (400 each), SigLIP2 already separates
cleanly: copy p50 1.00000, recolour 0.94830, different 0.66822, AUC 0.9997. The
band is hard *because* it was selected by cosine, which is the whole reason
§ 13's table reads the way it does. The copy class there is byte-identical
after cleaning, so its 1.00000 is a wiring check and not a measurement.

## 14df. Entry 51: one model for every per-image judgement gains nothing from the other tasks' labels (2026-09-14)

Seven tasks a person answered per image, each scored on its own head's
protocol and paired against that head (`probes/multitask.py`, three seeds, a
paired bootstrap per seed averaged; `probes/multitask_compare.py --within` for
the arm-against-arm rows). A test image leaves *every* task's training side
with its shape and variant families and anything at cosine >= 0.97 to it,
because `medium.labels` reads the suspects keeps and an image's pixel label is
its reject answer by another name. Features are the stored ones: the card's
scalar snapshot (today's corpus z where there is no card), medium v2's 122
prompt cosines, and the SigLIP2 vector.

Labels: reject 17,130, pixel 6,662, kind 1,019, dither 811, edges 523,
viewpoint 263, outline 204. Of 19,424 labelled images **1,868 carry two tasks
or more**, and those pairs are almost all SEEN with SEEN - which is where a
correlation could have paid and where the labels are thinnest.

| task (metric) | today's head | per-task LightGBM | + other tasks' OOF (stack) | shared MLP |
|---|---|---|---|---|
| reject (AUC) | 0.9863 | +0.0000 [-0.0013, +0.0014] | +0.0002 [-0.0012, +0.0017] | **-0.0055 [-0.0090, -0.0023]** |
| pixel art (AUC) | 0.9904 | +0.0007 [+0.0002, +0.0012] | +0.0009 [+0.0003, +0.0015] | -0.0001 [-0.0013, +0.0010] |
| kind (balanced acc.) | 0.7250 | -0.0171 [-0.0524, +0.0172] | -0.0155 [-0.0515, +0.0195] | -0.0117 [-0.0393, +0.0155] |
| outline (acc.) | 0.7337 | +0.0065 [-0.0441, +0.0556] | +0.0082 [-0.0425, +0.0572] | -0.0049 [-0.0507, +0.0425] |
| viewpoint (acc.) | 0.6578 | -0.0025 [-0.0431, +0.0380] | +0.0063 [-0.0317, +0.0456] | -0.0165 [-0.0532, +0.0190] |
| dither (acc.) | 0.8126 | +0.0275 [+0.0029, +0.0526] | +0.0296 [+0.0045, +0.0555] | +0.0206 [-0.0008, +0.0411] |
| edges (acc.) | 0.6660 | +0.0210 [-0.0064, +0.0510] | +0.0268 [+0.0006, +0.0542] | +0.0000 [-0.0268, +0.0255] |

**What the other tasks' labels are worth** is the pair that holds features and
learner fixed:

| task | stack - LightGBM | MLP - single-task MLP |
|---|---|---|
| reject | +0.0002 [-0.0012, +0.0015] | +0.0017 [-0.0005, +0.0042] |
| pixel art | +0.0002 [-0.0003, +0.0007] | +0.0023 [+0.0009, +0.0039] |
| kind | +0.0016 [-0.0203, +0.0241] | +0.0127 [-0.0172, +0.0429] |
| outline | +0.0016 [-0.0327, +0.0359] | -0.0082 [-0.0425, +0.0294] |
| viewpoint | +0.0089 [-0.0228, +0.0406] | -0.0139 [-0.0507, +0.0215] |
| dither | +0.0021 [-0.0132, +0.0169] | +0.0099 [-0.0103, +0.0284] |
| edges | +0.0057 [-0.0153, +0.0262] | +0.0006 [-0.0249, +0.0249] |

Read with its bounds, and they split in two:

* **On the two big tasks it is an equivalence.** Stacking is within
  +-0.0015 AUC on reject and +-0.0007 on pixel art - a fiftieth and a
  hundredth of what a held-out source costs the pixel head (r/IndieDev 0.919
  against 0.987 pooled, § 4g). The MLP's one interval clear of zero (+0.0023 on
  pixel art) is it recovering from reject's labels what it loses by being an
  MLP: the shared net still sits at base, and the single-task one below it.
* **On the four SEEN tasks the probe is blind, not negative.** At 204-811
  labels the intervals are +-0.02 to +-0.04 of accuracy - as wide as every
  difference argued about on those attributes - so "no gain" there is "no gain
  this big", and 1,868 overlapping images are not enough to say more.

**The shared MLP loses reject** by -0.0055 [-0.0090, -0.0023] AUC at log loss
0.213 against 0.153, and the single-task MLP by more (-0.0072). That is § 14cu's
finding again with six more tasks attached: a net over a 1,300-wide stored
vector does not match a booster on 17k cards.

**Against what dither and edges ship, not the probe.** The `base` column for
the SEEN four is `facets`' logistic probe, which neither of these uses. The
shipped `stats.dither` cut at 0.0562 scores 0.8446 on the same test rows, and
the stack is **-0.0025 [-0.0304, +0.0259]** against it: a learned head over
1,300 features is not better than one number. Edges' source-majority rule is
0.5768, which the stack beats by +0.116 [+0.073, +0.160] pooled - and **inside
`reddit:PixelArt`, where the bar is, the stack reads 0.557 on 235 answers
against a 0.570 majority**; today's probe 0.535. § 14bn's reading stands: the
pooled gain is provenance.

**Throughput** is not a constraint on any arm. Head-only on 100k rows: one
booster 1.45M img/s on CPU, the stack's eight boosters 187k, the MLP
1.3-2.8M on the card; the cost of scoring the corpus is reading the vectors,
which every arm shares.

**The near-copy rule is expensive.** Cosine >= 0.97 to a test image removes
**5,792 rows beyond the test families per fifth of the set** (9,718 of 19,640
excluded for 3,926 held out): the labelled set is dense in near-copies, which
is the reason the rule exists (§ 14cq) and also why every cross-task arm here
trained on half the rows the deployed one would see.

Adoption is the owner's call per task; nothing here is wired. The candidates
are small: per-task LightGBM over the wider features on pixel art (+0.0007
AUC) and dither's probe (which the shipped cut already matches). This run is
the baseline entry 52 reads against (`multitask.json` in the store).

## 14dh. Entry 52: DINOv3-S on unscaled pixels, frozen or LoRA'd, is not worth a second tower (2026-09-15)

`probes/pixels_dino.py`. `dinov3-vits16` (21M) on a fixed 384x384 of the
cleaned file - a side over 384 centre-cropped, never downscaled; a smaller image
upscaled nearest-neighbour by an integer and padded - feature CLS beside mean
patch, 768 wide. Two arms on entry 51's labelled set and harness (§ 14df):

* **frozen**: the vector appended to entry 51's features, three seeds,
  `probes/multitask_compare.py multitask_dino_s16.json`;
* **LoRA**: peft all-linear with one output per task, *nested* so § 14cv's flaw
  cannot recur - outer GroupKFold(5) by shape, and inside each outer training
  side an inner GroupKFold(5) whose towers embed the rows they never saw. The
  stacked LightGBM trains on inner out-of-fold vectors and is scored on the
  outer tower's. 30 towers, one seed (the owner's call), `--score` pairing
  LightGBM over entry 51's features alone (`lgbm`), with the frozen vector
  (`frozen`), with the LoRA vector (`lora`), and the outer tower's own heads
  (`head`), against today's head (`base`).

**The frozen arm against the SigLIP2-only run** (three seeds): nothing clears
zero. reject +0.0007 [-0.0005, +0.0019] AUC; kind +0.0242 [-0.0051, +0.0533];
outline +0.0294 [-0.018, +0.078]; dither's single-task MLP +0.0201
[-0.0000, +0.0403]. Edges inside `reddit:PixelArt` 0.582 on 235 against a 0.570
majority.

**The nested LoRA run** (one seed, outer test rows):

| task | base | lgbm | frozen - base | lora - base | lora - frozen | head - base |
|---|---|---|---|---|---|---|
| reject (AUC) | 0.9857 | 0.9845 | +0.0009 [-0.0009, +0.0027] | -0.0003 [-0.0018, +0.0012] | -0.0012 [-0.0030, +0.0006] | **-0.0114 [-0.0155, -0.0072]** |
| pixel art (AUC) | 0.9903 | 0.9905 | **+0.0009 [+0.0003, +0.0015]** | +0.0005 [-0.0002, +0.0012] | -0.0004 [-0.0009, +0.0001] | **-0.0282 [-0.0319, -0.0247]** |
| kind (bal. acc.) | 0.7313 | 0.7001 | -0.0225 [-0.0583, +0.0158] | -0.0232 [-0.0616, +0.0138] | -0.0007 [-0.0312, +0.0290] | **-0.1573 [-0.2011, -0.1123]** |
| outline (acc.) | 0.7206 | 0.7500 | +0.0441 [-0.0098, +0.1029] | +0.0245 [-0.0343, +0.0833] | -0.0196 [-0.0686, +0.0343] | +0.0245 [-0.0344, +0.0931] |
| viewpoint (acc.) | 0.6388 | 0.6388 | -0.0038 [-0.0570, +0.0418] | +0.0000 [-0.0495, +0.0456] | +0.0038 [-0.0380, +0.0457] | **-0.0684 [-0.1293, -0.0114]** |
| dither (acc.) | 0.8261 | 0.8434 | **+0.0308 [+0.0061, +0.0568]** | +0.0271 [-0.0000, +0.0518] | -0.0037 [-0.0247, +0.0148] | **-0.0395 [-0.0715, -0.0062]** |
| edges (acc.) | 0.6864 | 0.6692 | -0.0038 [-0.0306, +0.0268] | +0.0038 [-0.0249, +0.0344] | +0.0076 [-0.0172, +0.0344] | -0.0363 [-0.0765, +0.0058] |

Edges inside `reddit:PixelArt` (235, majority 0.570): base 0.574, lgbm 0.528,
frozen 0.562, lora 0.579, head 0.579 - all within 2.6 cards of the majority.

Read with the bounds:

* **The LoRA buys nothing over the frozen tower on any task**: every
  `lora - frozen` interval straddles zero, within +-0.003 AUC on reject and pixel
  art (a twentieth of § 4g's held-out-source cost), +-0.02 to +-0.05 on the SEEN
  four. A fine-tuned tower also means re-embedding the corpus per retrain,
  where both round loops refit a head in ~24s. It is not adopted.
* **The tower's own heads lose everywhere it can be seen**, as § 14cv's did:
  a 21M net fine-tuned on 17k cards is not a booster over 1,300 stored features.
* **The frozen vector's two intervals clear of zero are small or not the
  bar.** Pixel art +0.0009 AUC is the size § 14df already offered from a wider
  LightGBM (+0.0007). Dither +0.031 is against the logistic probe, not what
  ships: on entry 51's rows the shipped `stats.dither` cut scored 0.8446 and
  was matched by a learned head within +-0.03 (§ 14df), and this run's 0.857
  is on different rows with no rule arm, so the gain over the cut is unread.
* **On the SEEN four the probe is blind, not negative**: +-0.03 to +-0.05 is as
  wide as every difference on those attributes, at 204-811 labels.

**Throughput**: the frozen embed is 477 img/s over 19,640 files (decode on
`util.tmap`), i.e. ~24 min corpus-wide; one LoRA epoch 101 img/s at 99% of the
card and 154W, the nested run ~118 img/s at 100%/176W, 2.1h for 30 towers.
Scoring is CPU (LightGBM on all cores, the card at 2-3%), 5.4 min.

Nothing wired. Not tried: `dinov3-convnext-tiny` (the entry's fallback if
ViT-S lost - it did not lose so much as tie, and a second backbone at the same
bounds would need a reason to expect more), and more LoRA seeds.

## 14dl. Entry 37's kill-gate: `emb_pixel_img` moves one threshold, pushes recolours toward the veto, and changes no per-image head (2026-09-15)

Every cut calibrated on SigLIP2 cosines, re-read on both towers by the method
that set it; the siglip2 column is the check that the method reproduces the
shipped number. Nothing written to the store's tables. Embeds are fresh
`pixel_img` forwards on the sets below (27.7-55.4 img/s including model load;
not a throughput figure - § 14v's 61.5 img/s is).

**`align.GATE` (0.109)** - own caption against another image's from the same
set, balanced-accuracy optimum, the lower of the two sets
(`probes/pixel_img_gate.py`):

| set | tower | n | AUC | optimum (bal. acc.) |
|---|---|---|---|---|
| pixelgpt | siglip2 | 500 | 0.9993 | 0.1275 (0.992) |
| pixelgpt | pixel_img | 500 | 0.9994 | 0.1292 (0.988) |
| gt:knownworld | siglip2 | 143 | 0.9371 | **0.1151** (0.872) |
| gt:knownworld | pixel_img | 143 | 0.9384 | **0.1051** (0.872) |

The method gives 0.1151 on siglip2 against the shipped 0.109 - the same
neighbourhood, set on 143 images - and 0.1051 on pixel_img: a cutover moves
`GATE` down by about 0.01 at unchanged separation.

**`attrs.ARTIST_GATE` (0.148)** - does the artist's text name the hand-written
subject: 123 images, 46 that do. siglip2 AUC 0.7397, optimum 0.1993 (0.718);
pixel_img AUC 0.7425, optimum 0.1708 (0.709). Precision at the shipped cut
0.471 / 0.463 against 0.158 / 0.195 below it. **The method does not reproduce
0.148 on this set** (0.199), so at n=123 the optimum is noise and neither
tower's number is a recalibration; the AUCs are equal.

**`neighbors.FLOOR` (0.15)** - no labels left, carried as a quantile: the share
of labelled images whose 16th neighbour is below 0.15 is **0.0000 on both
towers**, so the carry is degenerate (the 0.3538 it printed is just the minimum)
and the cut binds nowhere on the labelled set with either tower.
**`groups.SHEETNESS_MIN` (0.02)** - share below 0.4165 on siglip2, carried to
**0.0181** on pixel_img: a stand-in, not a calibration (the 118 hand-checked
sheets were never stored).

**`dupes.VETO` (0.99)** - `probes/dupes_sep.py --pop proved --heldout`, 600
proved pairs on 998 images:

| tower | copy p50 | recolour p25 / p50 / p75 | different p50 | AUC copy vs recolour |
|---|---|---|---|---|
| siglip2 | 1.00000 | 0.93772 / 0.96094 / 0.97927 | 0.66979 | 0.9897 [0.9793, 0.9976] |
| pixel_img | 1.00000 | 0.97128 / **0.98295** / 0.98967 | 0.63968 | 0.9882 [0.9745, 0.9995] |

Exact relation against not is 1.0000 on both. Copy-against-recolour separation
is unchanged within +-0.012. What moves is placement: **pixel_img pulls the
median recolour to 0.983 and its upper quartile to 0.9897, a hair under the
veto**, where siglip2's upper quartile is 0.979. The share of recolours at or
above 0.99 on either tower is not printed by the probe, only that it is under a
quarter on pixel_img. `VETO` would need re-reading before a cutover, not
carrying.

*Corrected by § 14dn: `--pop proved` ignored `--heldout`, so these recolours
were mostly families pixel_img trained on. Held out (230) the median is
0.98293 and the placement stands; 25.7% sit at >= 0.99 against siglip2's 12.6%.*

**The per-image heads** - entry 51's harness with the vectors *replaced*
(`probes/multitask.py --extra pixel_img_labelled.npz --replace`; folds and the
near-copy exclusion still on SigLIP2, so the rows are identical), paired
against the SigLIP2 run by `probes/multitask_compare.py`, three seeds:

| task | lgbm | stack | solo MLP | shared MLP |
|---|---|---|---|---|
| reject (AUC) | +0.0001 [-0.0017, +0.0017] | +0.0001 [-0.0015, +0.0016] | -0.0011 [-0.0037, +0.0016] | -0.0015 [-0.0037, +0.0006] |
| pixel art (AUC) | -0.0001 [-0.0006, +0.0004] | -0.0002 [-0.0007, +0.0004] | -0.0001 [-0.0017, +0.0014] | +0.0003 [-0.0004, +0.0010] |
| kind | +0.0055 [-0.0131, +0.0264] | +0.0064 [-0.0154, +0.0293] | +0.0111 [-0.0140, +0.0364] | +0.0112 [-0.0131, +0.0374] |
| outline | -0.0098 [-0.0539, +0.0344] | -0.0163 [-0.0572, +0.0262] | -0.0098 [-0.0425, +0.0229] | -0.0033 [-0.0458, +0.0392] |
| viewpoint | +0.0152 [-0.0203, +0.0520] | +0.0152 [-0.0215, +0.0520] | +0.0089 [-0.0241, +0.0406] | +0.0279 [-0.0089, +0.0672] |
| dither | -0.0012 [-0.0169, +0.0156] | +0.0000 [-0.0152, +0.0152] | -0.0070 [-0.0259, +0.0115] | -0.0111 [-0.0304, +0.0070] |
| edges | +0.0108 [-0.0153, +0.0370] | +0.0013 [-0.0223, +0.0255] | -0.0025 [-0.0293, +0.0236] | +0.0045 [-0.0217, +0.0319] |

On reject and pixel art this is **an equivalence**: within +-0.0017 and
+-0.0007 AUC, a fortieth and a hundredth of § 4g's held-out-source cost. On the
SEEN four it is blind at +-0.02 to +-0.05. Edges inside `reddit:PixelArt`: the
lgbm reads 0.573 on 235 against 0.557 on siglip2 and a 0.570 majority - three
cards.

**What a cutover buys and costs, on this gate:** no head, no retrieval
(§ 14bg) and no text gate gets better; the one win stays § 14bg's duplicate
cosine, and it arrives with a `VETO` that now sits on the recolour
distribution. The cost is ~6.1h of card for the image table plus re-reading
`GATE` (~0.105), `VETO` and `SHEETNESS_MIN`. Not wired; the owner's call.

## 14dn. Entry 37: `VETO` re-read held out - 0.995 to 0.997 on pixel_img, and at today's recolour share a tenth of the false suspects (2026-09-15)

`probes/dupes_sep.py`, both populations with `--heldout`, pixel_img fresh on the
card against stored siglip2. **This corrects § 14dl**: `_pairs` accepted
`--heldout` and ignored it, so § 14dl's proved recolours came from all 11,691
signatures, 98% of them families pixel_img trained on; 230 are held out. The new
`matched` step reads the pixel_img cut that keeps siglip2's share of recolours
at >= 0.99, with a paired bootstrap interval.

**Proved pairs** (`--pop proved --heldout -n 230`: 189 copies, 230 recolours,
230 different; no cosine in the selection):

| tower | recolour p25 / p50 / p75 | recolours >= 0.99 | different p50 |
|---|---|---|---|
| siglip2 | 0.93999 / 0.95787 / 0.97553 | 0.126 | 0.69098 |
| pixel_img | 0.97296 / 0.98293 / 0.99012 | 0.257 | 0.66836 |

The held-out median recolour is § 14dl's to four places, so the training leak
did not move the placement. Carried unchanged, 0.99 vetoes twice today's share
of recolours; the matched cut is **0.99466 [0.99341, 0.99658]**. Copies are 1.0
and different pairs never clear either cut, on both towers (a wiring check).

**Band pairs** (`--pop band --heldout -n 1500`: dhash pairs with a stored cosine
above 0.98, the population `dupes.propose` reads; 1,723 pairs on 2,930 images):

| class | n | >= 0.99 siglip2 | >= 0.99 pixel_img | >= 0.99691 pixel_img |
|---|---|---|---|---|
| recolour | 261 | 0.080 | 0.904 | 0.096 |
| recolour-merged | 16 | 0.438 | 0.625 | 0.188 |
| moved (frame, pose, other sprite) | 1,325 | 0.121 | 0.153 | **0.011** |
| different canvas (unknown) | 117 | 0.282 | 0.333 | 0.060 |
| copy | 4 | 1.000 | 1.000 | 0.750 |

* Exact relation against moved: AUC 0.4932 [0.4570, 0.5301] on siglip2, 0.9240
  [0.9070, 0.9393] on pixel_img - § 14bg's gain again, on a larger held-out draw.
* Carried unchanged, 0.99 makes 90% of the band's recolours suspects where it
  makes 8% today. The matched cut is **0.99691 [0.99655, 0.99722]**, and at it
  **moved pairs clearing the veto fall from 12.1% to 1.1%**: at the same
  recolour share, a tenth of the frames and other sprites become suspects.
* Copies are 4 pairs and one misses the cut: blind. `dedupe --apply` proves
  copies from bytes, so no retirement depends on it, but a copy under the veto
  is not worked last - the one cost to read on more pairs before a cutover.

The two cuts do not overlap because the band is selected by siglip2's cosine:
its recolours are the close ones (10.1% at >= 0.99 against 12.6% unselected).
`VETO` acts on the band, so 0.997 is the cut a cutover would ship, re-read on
the re-scored `dupes` table after it, since pixel_img selects a different band.
Nothing is wired.

## 14eb. The medium head re-read on 7,623 answers: accurate, and labelled where the corpus no longer is (2026-09-20)

`pad medium --fit`, before arming the gate to retire (TODO 76). 7,623 answers,
2,021 of them not pixel art - up from the 6,663 of § 4f.

**P(pixel art): AUC 0.9846** under family folds, and held out by whole source it
beats the zero-shot notpix score everywhere it can be read:

| source held out | n | not pixel art | head | zero-shot |
|---|---|---|---|---|
| hf:opengameart | 846 | 113 | 0.9782 | 0.9770 |
| reddit:PixelArt | 2,453 | 225 | 0.9611 | 0.9211 |
| itch | 72 | 25 | 0.9191 | 0.8000 |
| reddit:IndieDev | 1,105 | 892 | 0.9026 | 0.8240 |
| reddit:gamedevscreens | 533 | 435 | 0.8935 | 0.8417 |

The kind head is the weak half, unchanged in shape: balanced accuracy 0.713 over
seven kinds, carried by 3d render 403/479 and UI/text 298/351 against screenshot
52/112, vector 37/61 and digital painting 86/152 (TODO 13's cards).

**What the table cannot show is the point.** Every source in it is a source that
had 20 labelled images on each side. The corpus is now 55% `spriters` (4.42M
live, **210 labels**) and 26% `pixilart` (2.10M live, **none**) - 81% of the
corpus, and neither is in the held-out report at all. So "AUC 0.9846" is read on
the reddit/OGA corpus this project started as, not on the one it is. The gate
deck fixes the larger half for free rather than by a new deck: it draws
uniformly over what the gate holds back, and 17,012 of those 36,471 rows are
`spriters`. This is § 14af's rule arriving from the other side - split by source
before quoting a number, and notice when a source has no rows to split.
