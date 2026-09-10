# Measured on this corpus

Numbers from the store itself. [model-research.md](model-research.md) is
outside reading; where the two disagree, this file wins. Everything here was
measured with the pipeline stopped so the card was free (CLAUDE.md, "Taking the
GPU"), and every date is when the measurement was taken, not when it was
written up. The file is a log - append at the end, correct an old section with
a new one rather than editing it - so the **Index** below, not the order of the
sections, is how to find things.

## Index

Section numbers are stable identifiers - TODO.md, CLAUDE.md and the code cite
them - so a section is never renumbered and never deleted, only corrected by a
later one. Corrections are marked here; **read the marker before quoting the
number**.

**`14bd` was issued twice on 2026-09-08 and the second one has been
renumbered to `14bi`** — the image tower's kill-gate (40.0% -> 26.7%). The
cleaner section keeps `14bd`, because it was written first and is the one the
`probes/clean_grid.py` docstring names. This is the only renumbering in the
file and it is the lesser of the two evils: a number that resolves to two
sections is not an identifier at all, and § 14bg had already had to write "the
second § 14bd" to say which it meant. `14bi` therefore sits out of sequence,
between § 14bf and § 14bg, which is harmless - the Index, not the section
order, is how to find things. Nothing else has ever been renumbered and
nothing else should be.

**How to measure** — § 5 the rules that each cost a wrong conclusion · § 6
running experiments, detaching jobs, growing the labelled set.

**Captioners, and the ruler they are scored on**

| § | Claim |
|---|---|
| 1 | Where the pipeline loses information |
| 2 | The captioners, blind-tested — the fixed order still stands |
| 2b | The caption bench cannot resolve the differences it is used for (its judge is Qwen3-Embedding, not SigLIP2) |
| 2c | A ruler with the right units, and it reverses the ranking |
| 2d | The size-conditional order survives, at one end |
| 2e | Agreement between captioners is the trust signal, and it is free |
| 2f | "The artist is right" is false on average, and `align` knows which ones |
| 2g | kNN label propagation has the material; the extraction is the problem |
| 2h | Neither `align` nor agreement can arbitrate; the fixed order wins |
| 2i | What the finished `reddit:PixelArt` pass bought: +0.091, not +0.131 |
| 9 | The merge model cannot be demoted — **accuracy stands, rate column superseded by § 14g** (58.6/41.0 calls/min were ollama at batch 1) |
| 12 / 12b / 12c / 12d | The tier rule; the merge earns its call on tier 0 and nowhere else; the split on the rows `attrs` still owes; and the three facets that were the case for keeping it - one of which varies |
| 14d / 14e | wd-tagger was fed RGB where the model wants BGR, and what that reached |
| 14j | The tags are right after the re-tag and wd-tagger is still not a labeller |
| 14t | Entry 0 is collected, and it predicted its own result to three places |

**The embedder, the fine-tune, and `emb_image` itself**

| § | Claim |
|---|---|
| 3 | How much of the corpus is training data |
| 4 / 4b / 4c | The fine-tune moved the wrong number; `--freeze-image` fixes it; `emb_pixel` is a better verifier and moves every gate |
| 4d / 4e | `emb_pixel` must not touch `notpix`; `notpix` against real negatives — the ranking is fine, the cutoff is not |
| 14m | Per-source: `emb_pixel` wins on all 14 |
| 14l | **`emb_image` is two encoders, not one** — 37.5% predates the upscale, and every cosine in this file was read off the mixture |
| 14v / 14w | The re-embed is 61.5 img/s / 3.8h, and needs no delete (`INSERT OR REPLACE` never worked on vec0) |
| 14y | **The re-embed landed** — 4,000 of 4,000 identical-pixel pairs at cos 1.0000, against 90.0% before |
| 14ax | **Entry 1's second run is 0.001 *below* the first** — 2.08x the pairs bought nothing measurable, it was a retrain and not an epoch, and `pad bench embed` cannot see a `--freeze-image` run at all |
| 14bi | **Entry 1's image half is trained**: the family violation rate 40.0% -> 26.7% for -0.0103 tag AUC, and the drift anchor is what makes it affordable (issued as a second `14bd`; renumbered) |
| 14bg | **`pad bench embed` cannot see the image tower either** (+-0.034 against a text run's +0.042), but the duplicate cosine goes 0.4505 -> 0.8393 on held-out pairs | (its `pair_verdicts` count is **corrected by § 14bj**)
| 14aa | The conditional unload (entry 20) is 3.5s a chunk — 1.50% of the stage, ~2h over `attrs`' backlog, half the estimate |

**Duplicates, recolours and families** — § 13 the cosine cannot tell a recolour
from a copy · § 13b what a recolour is worth · § 13c `pad variants` spent 4h47m
electing representatives · § 13d entry 17 has five rows · § 14k the restore cost
a quarter of what it looked like · **§ 14bg § 13's cosine is *below* chance with
a bound on it, and `emb_pixel_img` takes the same pairs to 0.8393** · **§ 14bj
§ 14bg's "3 of 108 hand-labelled pairs are scoreable" was a join bug: 82 of
166, and 23 of them are the `frame`/`different` classes nothing else has** ·
§ 14bh
`variants.relation()` is 55 for 55 by hand, which is a bound of 0.891 and not a
result yet · **§ 14bk neither tower separates an animation
frame from a different sprite (0.429 [0.188, 0.679] on the fine-tuned one), and
12% of the retirements sampled near the cut-off were not duplicates at all**.

**Tag verification** — § 14n SAM3 fails its gate and its localisation carries
nothing · § 14o the verdict set is 25 images · § 14p the negative control as a
harness (**its `tags` column is superseded by § 14x**; its "SAM3 is inside the
incumbent's band" reading corrects § 14n) · § 14r entry 5's ensemble per
condition · § 14u entry 23 is dead, and the `tags` draw was never seedable ·
§ 14x § 14p's `tags` column re-collected on a draw that reproduces · **§ 14z the
neighbour vote, and the re-embed's effect on all of it: +0.078 and 0.000**.

**Throughput, serving and the card**

| § | Claim |
|---|---|
| 7 | A repeated line in the prompt crashed the LLM, and the lane hid it |
| 8 | The vision captioner was running at 44% of its rate (concurrency) |
| 14 | Why `attrs` was 7.1 calls/min — **superseded by § 14g** |
| 14b | The E-cores are free, and a bench can run on them |
| 14c | The `attrs` call is prefill-bound — **framing corrected by § 14g**: it was 59% decode. The token counts (1110 in, 131 out) stand |
| 14f | The captioner was running a third of its layers on the CPU: 85 → 200 img/min |
| 14g | `attrs` was asking a 35B on the CPU what an 8B on the card could answer: **9.2x, and no accuracy paid** |
| 14h / 14i | The re-tag pass, and the two ceilings the chain behind it found |
| 14ai | `attrs` is **127 calls/min**, not § 14g's 62.25 — the caption-only prompt is 2.04x |
| 14q / 14s | The caption server aborts every 16 minutes — **not our bug**: fixed upstream, and the rebuild is worth 1.26x |

**What is recorded per image: MEASURED / SEEN / SAID, and the instruments
for the SEEN half**

| § | Claim |
|---|---|
| 12d | The ten free-form `attrs` fields, compared to a human for the first time: three are constants |
| 14ab | The answer key, blind-scored — the bar is 0.86 inter-annotator agreement, and a model that never says `unclear` fails it |
| 14ac / 14aw | **qwen3-vl cannot answer these questions**: ruled out at n=96, and again at n=60 on a deliberately balanced stratum where it answered the majority class 58 times in 60 |
| 14ad / 14ae | The probe ladder: `outline` is real; all four frozen backbones ceiling at ~0.75, so the lever is not the vectors |
| 14af | **Accuracy was the wrong yardstick** — a SEEN column ships as precision at a coverage, never as accuracy at full coverage |
| 14aj / 14ak | `outline` is settled (0.791, and tags *cost* 2.5 points); `viewpoint` is resolved and weak — the n=68 reading was 7 points of small-sample optimism |
| 14al / 14am | `dither`'s 2x2 detector, priced by its own deck; `aa` is its exact complement and both are CPU stages now |
| 14an / 14ap / 14ar | The `dither` deck exhausted; the `edges` deck ran, bought the negative tail, and forced a third value |
| 14aq / 14at | **A score-ordered deck labels the wrong end** — log-bin draws moved `dither`'s usable threshold 34x in coverage for 0.10 of precision |
| 14as | The two strata do not overlap, so the reweighting cannot be validated yet |
| 14au | A group's clean sweep certifies almost nothing; the group's *instrument* certifies a lot |
| 14av | Five decks became one: need is `spend / entitlement` over five axes, smallest first |
| 14az | The v3 `edges` key: **rewriting the question beat every model** - 0.681 where v2 was below chance - but it is 0.03 short of shipping, and it killed the `iso`/`ramp` split that motivated it |
| 14ao | `/label?q=tags` exists |
| 14bm | **The first group that clears § 14au's bar**: `hf:lpc-4view` is 44/44 `soft shading only` on `edges` - lb **0.93** against a 0.440 corpus rate, over 248,798 images - and was a third of the deck |
| 14bn | **241 more `edges` answers, and the probe turns out to be provenance**: 0.634 pooled against 0.574 for `source` alone, and **0.440 against a 0.568 within-source majority inside r/PixelArt**. The corpus is 0.549 `soft shading only` source-weighted, not the 0.390 the deck reads |
| 14bh | **Both labelling queues were reporting point estimates as results** — `/pairs` read 1.000 on `copy` without saying the bound was 0.891, `bench.verdicts` printed a Wald ±0.000 for a model that went 0 for 3, and `agreement()` could not score a class `relation()` emits |
| 14ag / 14ah | Entry 31 was two unrelated bugs, neither a threshold; the 45-hour qwen3-vl backfill, killed on a 6-minute ablation |

**Pipeline bookkeeping** — § 10 four ways a row could never leave a pending set
· § 10b the scheduler paid 7.8s a step to be told nothing changed · § 10c the
half of that fix that only cached zeros, and the 1.62x it left on the floor
· § 11 the audit's three leftovers, closed.

### One caveat that crosses most of this file — now checked, and it was nothing

Every AUC here computed from a SigLIP2 cosine — § 4c's gates, § 14n, § 14p,
§ 14r, § 14x — was measured against the two-encoder `emb_image` of § 14l, and
the single-encoder re-embed (§ 14v, § 14w, § 14y) landed on 2026-09-05. **§ 14z
re-ran the one that everything else in that cluster is built on and it moved by
0.0004.** The caveat stands as a caveat — a number fitted on the old table is
still a number fitted on the old table — but it is no longer a reason to
distrust one, and the ordering did not move either.


## 5. How to measure this stuff

Rules that cost a wrong conclusion each.

**Draw negatives from the same kind.** Scoring a style tag against a random
*object* tag measures genericness, not style: stock SigLIP2 "scores" 0.9647 on
style tags whose whole vocabulary is `pixel art`, `pixel art sprite`,
`24x24 pixel art sprite`. Same-kind negatives put both models near chance.

**Negatives must come from the same pipe as the positives.** Scoring `notpix`
against the clean dataset slices returns AUC 1.0000 — and so does
`pixel_scale` + `n_colors` with no embedding at all, because those are pristine
16x16 PNGs and the negatives are large reddit JPEGs. That measures the ingest
path. Rescored against `reddit:PixelArt`, the same prompt list scores 0.92–0.95
and the number means something (§ 4e).

**Hold out the axis you will generalise over, not a random fold.** A logistic
probe over `emb_image` beat the zero-shot prompt list on every 5-fold split and
lost on half the classes when the whole class was held out (§ 4e). Each
negative class was one subreddit, so a random fold let it learn the subreddit.
The question was never "another image from these three sources"; it is "the
next contaminant nobody scraped".

**A label set assembled by keyword is not a label set.** § 4d's screenshot-vs-
sprite AUC took the 40 `gt-opus` subjects matching photo/screenshot/render/ui
words as negatives; they read `gameboy screenshot`, `tileset screenshot`,
`character preview ui` — all pixel art. Read the labels, all of them if there
are only 40. The tower-vs-tower comparison survived; the absolute number did
not.

**Band tags by document frequency (0.5–20%).** `general` is on 2,140 of 2,142
held-out images and `solo` on 2,111 — a negative drawn from the head is usually
true of the image too.

**Cluster-bootstrap by image.** An image's twelve tags are not twelve
independent trials, and the entire read of run 1 turned on whether a delta's CI
crossed zero.

**Label noise attenuates, it does not flip.** Two evals of the same quantity
gave −0.018 and −0.070; the direction was the finding, the magnitude was the
label quality. Prefer the clean small set for size, the noisy large one for
direction, and never quote one alone.

**pixelgpt's GT is a generation prompt, not a description.** `meta` carries
`caption_normalized` plus a taxonomy family/category, so a mismatch may be the
generator failing to render the prompt: `7569` is `"juice box home"`, family
`05_food_and_drink`, and reads as a carrot to two independent captioners.
knownworld's 144 known-subject sprites are the cleaner anchor.

**Composite transparency onto mid-grey, never white.** Four of 20 knownworld
sprites are pure white on alpha; composited onto white they are invisible, and
three models independently reported "blank image". Check anywhere the pipeline
flattens alpha.

**`bench.embedders` embeds its own images**, so `pad bench embed` and a
held-out AUC cost minutes and need no `emb_*` table. The corpus-wide `pad embed
<model>` pass (~5h) is only worth paying once a verdict is good.

## 6. Running experiments

**Detach every long job** with `./gpu-job.sh <name> <cmd>` — a plain background
child dies with the session's process group and `nohup` does not help. See
CLAUDE.md.

**Validate in-loop, checkpoint, early-stop.** `finetune.train` now scores
held-out caption AUC and single-word AUC every `--val-every` steps, saves the
adapter (32MB, not the 2.2GB merge), early-stops on patience and merges the
best step *by fine grain* — selection on loss or on caption AUC would have
picked the worst model in run 1, since both agreed with each other and with
nothing that mattered. Run 1 had none of this and cannot say at which step it
went wrong.

Fine grain in validation uses content words from the human `dataset` captions,
not wd-tagger: 800 held-out images, ~119 words after banding and a stopword
list, ~692 pairs. Fewer pairs, trustworthy labels.

**A `--limit` run writes to `emb_pixel-smoke`** (`finetune.outdir`). One did
not, and merged 50 smoke steps over the 4,061-step model — with no copy,
because checkpointing was the feature being smoke-tested.

**Local VLMs already on this machine.** `qwen-daily`
(Qwen3.6-35B-A3B-UD-Q5_K_M) and `qwen-heavy` (Qwen3.8-27B-UD-Q4_K_M) both load
an `--mmproj`, so the endpoint `attrs` already calls is multimodal. It was
tested first for that reason and lost on both axes (§2). `qwen3-vl`
(Qwen3-VL-8B-Instruct, Q8_0 + F16 mmproj, ~10GB in
`/home/juli/models/Qwen3-VL-8B-Instruct`) is the one that won, and is now a
third entry in `/home/juli/Projects/locag/config/llama-swap.yaml` — with
`-ngl 99 -c 8192 --cache-ram 0`, which is § 14f and worth 2.35x; it ran on
auto-fit for its first two weeks and that left a third of the layers on the
CPU. Restart that service with `systemctl --user restart llama-swap.service`,
never `pkill`.
`hf download <repo> <fileA> <fileB>` fetches only the last filename — one file
per invocation, and the skipped one fails silently.

Public VLM leaderboards do not settle this: MMMU is college-level reasoning
over charts, and nothing public covers low-resolution pixel art. The blind
protocol in §2 is the benchmark, and the scores there are what a challenger has
to beat.

**Growing the hand-labelled set (§ 2c).** The sample is deterministic, so
extending it is a matter of taking more per source:

```sql
SELECT id, COALESCE(clean_path,path), source FROM images
 WHERE source=? AND clean_path IS NOT NULL
 ORDER BY (id * 2654435761) % 1000003 LIMIT ?
```

Upscale nearest-neighbour into 128px cells on mid-grey, montage 25 per sheet
with the index drawn under each cell, label subject-only, and write the labels
as `captions.model='gt-opus'`. Labelling from the montage rather than one image
at a time is what makes it affordable — 560 images is 23 sheets — and the cell
size is the honest limit: 40% of `hf:opengameart` is unlabelable at 128px, and
some of that would be readable at 512px. Images with no determinable subject
get no row, so the abstention rate is recoverable by comparing against the
sample query.

## 1. Where the pipeline loses information (2026-09-01)

**`align` works and `GATE` is in the right place.** Content-word overlap
between Florence-2's subject phrase and what a human said about the same image
(its `dataset` caption, or an `artist_text` that itself cleared the gate), 200
images per band, null = the same measure against another image's caption:

| `align.cos` | overlap | null |
|---|---|---|
| ≥ 0.15 | 0.224 | 0.008 |
| 0.10–0.15 | 0.116 | 0.002 |
| 0.068–0.10 | 0.019 | 0.000 |
| below `GATE` | 0.008 | 0.000 |

Monotone across four bands, and 0.068 sits where the curve leaves the floor.

**Where the ensemble fails it fails for lack of information, not hypotheses.**
150 images below `GATE` with a known reference; asking Florence-2 for more
candidates recovers about a tenth of the gap. Lift is over a per-set null,
which is what exposes `<OD>` as short labels matching short references:

| candidates | ms/img | lift over null | word overlap |
|---|---|---|---|
| greedy `<MORE_DETAILED_CAPTION>` (stored) | 145 | 0.014 | 0.011 |
| beams ×5 | 259 | 0.009 | 0.011 |
| sampled ×5 | 217 | 0.037 | 0.024 |
| `<CAPTION>` | 74 | 0.026 | 0.024 |
| `<DETAILED_CAPTION>` | 93 | 0.039 | 0.020 |
| `<OD>` labels | 91 | 0.016 | 0.002 |

Beams are one hypothesis in five costumes — they lift *less* than the single
greedy caption. On the same population wd-tagger scores 0.013 against
Florence-2's 0.011, with only 6.2% of images sharing any content word with the
truth from either. Independent models do not fail identically unless the answer
is not in the pixels. So: no retry loops, no exclusion lists, no fourth
captioner, and `<OD>` is not a proposer. What works on this population is the
artist's own words and the neighbours' artists' words.

**A single tag is a much weaker query than a sentence.** SigLIP2 scoring one
noun against an image: AUC 0.756 over 1,146 attrs facet tags, 0.676 over 31,890
wd-tagger tags, against 0.978 for a whole caption. Per-tag calibration against
a random corpus sample beats the raw cosine only on the long tail (0.767 vs
0.743 for tags on ≤2 images; 0.681 vs 0.676 overall).

**The proposers are not the binding constraint. The verifier is**, and it is
the one model here never adapted to the domain. That is TODO entry 1.

## 2. The captioners, blind-tested (2026-09-02)

Protocol: select images by id and path only, never touching the caption
column; upscale nearest-neighbour onto mid-grey; each model sees only the PNGs
and commits captions *and* a confidence before any ground truth is read.
Subagents were given the files and forbidden from opening the store.

20 knownworld sprites, whose GT is a single known subject word. ✓ = names the
subject, ~ = right class wrong subject, ✗ = wrong:

| model | ✓ | ~ | ✗ | img/min | calibrated? |
|---|---|---|---|---|---|
| Claude Opus 5 | 14 | 4 | 2 | — | yes |
| Claude Sonnet | 11 | 4 | 5 | — | — |
| **Qwen3-VL-8B-Instruct Q8_0** | **11** | **5** | **4** | **97** | **yes** |
| Qwen3.6-35B-A3B (`qwen-daily`) | 8 | 7 | 5 | 56 | no |
| joycaption (8B NF4) | 7 | 5 | 8 | 39 | narrow |
| florence2 (stored) | 7 | 1 | 12 | ~410 | n/a |
| Claude Haiku | 4 | 2 | 14 | — | no |

img/min is wall-clock over the 20, including model load, for a ~15-token
caption — *not* the full `attrs` facet schema, so it is an upper bound on what
that stage would see. `attrs` today runs at 32-38 calls/min. 694k images at 97
img/min is 5 days; at 56 it is 8.6.

**Qwen3-VL-8B matches Sonnet at 97 img/min on our own card.** It is the first
local model in this table that could plausibly label the corpus. Confidence
varied (11 high / 5 medium / 4 low) and only one of the four outright errors
was marked high, which is the property that makes a labeller filterable.

**`qwen-daily` is not the model for this**, despite already being configured
and already being a VLM: 8/20, and it returned `high` on all 20. Uncalibrated
confidence is Haiku's failure mode, and a 35B MoE is the wrong shape for it —
Qwen3-VL is smaller, twice as fast and better. Its errors are also the fluent
kind: `paintbrush` for a greatsword, `donut with chocolate glaze` for a book,
`lime` for a slime.

**joycaption's failure mode is the opposite of florence2's**: where florence2
invents a specific wrong thing, joycaption retreats to `abstract geometric
pattern` (three times, for a face, a book and a stone) or reads an
anthropomorphic character into an object — `anthropomorphic figure with a
yellow torso` for a greatsword, `two characters embracing` for a priest. Eight
outright errors against florence2's twelve, but only seven right at 10x the
cost, and its confidence is compressed into `medium` on 16 of 20. The three it
marked `high` were all correct, which is honest but too rare to filter on.
This is the retreat the `attrs` merge prompt was written to stop, appearing one
stage earlier.

Both Qwen models were asked with `chat_template_kwargs: {enable_thinking:
False}`, as `attrs.ask` does. Without it `qwen-daily` spends the whole token budget
thinking and returns an empty string with no error — 20 blank captions at 4s
each, which looks exactly like a working run.

An earlier round on 20 pixelgpt sprites put Opus at 9/17 scorable against
florence2's 5/17. Read the Opus numbers as an upper bound: by then it had seen
this corpus all session, and it built the preprocessing the others consumed.

**Calibration is the axis that matters, not accuracy.** Opus's 12
high-confidence answers contained no outright error and both its wrong answers
were marked low. Haiku was confidently wrong — "emerald gem", "NPCs in robes",
"pink heart icon", all at high confidence. A labeller whose confidence tracks
its accuracy can be filtered; one whose doesn't cannot, and that single
property decides whether a model can supply supervision at all.

**Haiku also misattributed captions across ids** — the right set of shapes
bound to the wrong files. For a stage that writes rows keyed by `image_id` this
is the worst failure available: plausible text silently attached to the wrong
image, invisible to any check that only reads the text.

**florence2's failure mode is fluent invention**, unchanged from what prompted
`align`: "a long, pointed blade with a sharp point and a curved handle" for an
obsidian shard, "a person wearing a red dress" for a potion bottle, in the same
register as the flame it got right.

**wd-tagger is not usable as labels.** `caption.tagger` runs
`wd-eva02-large-tagger-v3` at `thresh=0.35` over 694,338 images and stores the
tag *names* only — confidences are dropped, so nothing downstream can filter by
them. It is a booru/anime tagger out of domain: one sprite is labelled `frog,
lizard, bulbasaur, lapras, elephant`, and roughly half of a hand-checked sample
carries at least one wrong tag. joycaption invents too and has only 350 rows,
so it was not in this test.

**Consequence.** No trustworthy fine-grained per-image text exists at corpus
scale *today*: `dataset` captions are 21,835, attrs facets cover 319 images,
florence2 and wd-tagger are model output, opengameart tags are pack-level. But
Qwen3-VL-8B changes the arithmetic — Sonnet-level accuracy at 5 days for the
whole corpus makes generated per-image text a real option rather than an open
problem, which is what TODO entries 11 and 12 were waiting on. Next step is to
score it against `align` on a random sample rather than the 20 hardest, and to
measure it emitting the actual `attrs` facet schema instead of a short caption.

## 2b. The captioner bench cannot resolve the differences it is used for (2026-09-02)

`bench.score_captions` embeds each caption with `embed.texts` and counts a hit
when the nearest ground-truth string is the right one.

*Corrected 2026-09-02:* this section first said that judge was SigLIP2's text
tower, and it is not — `embed.texts` is **Qwen3-Embedding-0.6B**, a general
text embedder with no exposure to this domain. `align` is the stage that uses
SigLIP2's text tower (`embed.query_text`), and the AUC 0.68-0.76 in § 1 is
about that one. Everything measured below stands; only the explanation was
wrong, and it was the tidier story rather than the checked one.

144 knownworld sprites, bootstrapped over images, 4000 resamples:

| captioner | R@1 | 95% CI | fam |
|---|---|---|---|
| florence2 | 0.229 | [0.167, 0.299] | 0.472 |
| qwen3-vl (pipeline PROMPT) | 0.222 | [0.160, 0.292] | 0.375 |
| qwen3-vl (bare-noun prompt) | 0.201 | [0.139, 0.271] | 0.479 |
| joycaption | 0.188 | [0.125, 0.250] | 0.472 |

qwen3-vl − florence2 = **−0.007, CI [−0.062, +0.049]**. The smallest difference
this eval set can call at 2σ is **0.057**.

**Two live decisions rest on margins below that floor.** `attrs.rank()` is
size-conditional because florence2 beat joycaption 0.435 to 0.442 family at
16-32px and lost 0.287 to 0.313 at 128px — margins of 0.007 and 0.026. And
`pipeline.py` records that `pad bench caption` "picked joycaption over
qwen3-vl:8b, which scored worse on every eval set". Neither is established.
Nothing needs ripping out, but neither should be cited as measured.

**The metric disagrees with a human read on 5 of 20**, in both directions:
`Pixel sword` for a *greatsword* and `knight in armor` for a *darkknight*
scored as misses, while `Green apple` for a *tree* and `humanoid figure` for a
*face* scored as hits. A 25% disagreement rate cannot adjudicate a 0.007 gap.

**And the blind read orders the models opposite to the bench.** florence2 wins
the bench by 0.007 and loses the blind test 7-right/12-wrong against
qwen3-vl's 11/4. Both cannot describe caption quality; § 2's protocol is the
one with a human in it.

**A cautionary result from this same session.** On the 20 blind sprites the
prompt looked like the dominant variable — the short blind prompt scored 0.600
against the pipeline `PROMPT`'s 0.350, larger than any model swap in the table.
Repeated at n=144 the effect is *zero*: 0.201 vs 0.222, CI overlapping. Twenty
images has a standard error near 0.11. Nothing measured on 20 is a result;
§ 2's blind scores are a signal to follow, not a number to optimise.

Scoring only the caption's first sentence lifts *family* (qwen3-vl 0.375 →
0.507, florence2 0.472 → 0.500) and leaves R@1 untouched: the style-and-colour
sentence `PROMPT` asks for does dilute the embedding, but only at the coarse
grain that was already fine.

**Consequence: fix the ruler before believing any captioner decision.** 144
images is the whole fine-grained yardstick, and it cannot see a 0.03 change.
Score subject correctness against a ground-truth noun directly rather than
through a text-embedding cosine, and grow the set until 0.03 is 2σ (n ≈ 1000).

## 2c. A ruler with the right units, and it reverses the ranking (2026-09-02)

§ 2b said the eval set could not resolve the differences it was used for. Both
of its faults are now fixed, and the answer changed sign.

**The labels.** 560 images, 40 from each of the 14 sources with more than 200,
drawn by a deterministic hash so the sample is reproducible, upscaled
nearest-neighbour onto mid-grey and montaged 25 to a sheet. Each subject was
written by *looking at the image*, in the vocabulary a captioner would use, and
stored as `captions.model='gt-opus'`. **31 of the 560 had no determinable
subject** and carry no row: abstention is a label too.

The set later grew to **826** with a second, targeted draw of small sprites
(§ 2d). The totals in this section are the uniform draw alone, because they are
a per-source measurement and the second draw is deliberately not uniform.

**It keeps growing, so every section here names the n it was scored on rather
than referring to "the opus set" as a fixed thing** - 529, 809, 826, 860 and
866 all appear in this file and all are the same ruler at different lengths.
The current length is one query: `SELECT count(*) FROM captions WHERE
model='gt-opus' AND text<>''` (866 on 2026-09-05). Two arms are comparable only
when scored on the same draw.

This is the first eval set here whose labels are what a captioner is asked to
produce. `gt:knownworld` labels with the filename — `stall`, `crop`, `hide`,
`quest` — which are correct names for game assets and things no captioner will
ever say; pixelgpt labels with the prompt the sprite was *generated from*.

**The judge.** `bench.subject_hit`: does the caption contain a content word of
the label, plurals tolerated, colour and meta nouns (`icon`, `scene`, `game`)
stripped from both. No model, no cosine, and inspectable one row at a time.
What it replaces is a nearest-neighbour match in Qwen3-Embedding-0.6B's space
(`embed.texts`) — not, as § 2b first said, SigLIP2's text tower.

**The length control matters more than the judge.** Unbudgeted, florence2 and
qwen3-vl tie at 0.480 and 0.478 — but florence2 spends 89 words per caption and
qwen3-vl 22, and a long enough caption names the subject by accident. Scoring
only the first 12 words of each (`bench.BUDGET`) is what separates them.

513 labels with a subject, bootstrapped over images, 4000 resamples:

| captioner | subj@12 | 95% CI | words |
|---|---|---|---|
| **qwen3-vl** | **0.452** | [0.411, 0.495] | 22 |
| joycaption | 0.370 | [0.329, 0.413] | 24 |
| florence2 (96% of the corpus) | 0.322 | [0.281, 0.363] | 89 |
| wd-tagger | 0.166 | [0.135, 0.197] | 30 |

Every gap clears the floor: 2σ is **0.041**, against 0.057 on the old set, and
qwen3-vl − florence2 is **+0.131, CI [+0.086, +0.177]**. The old bench had this
as −0.007. It is the same direction as the blind human read (11/20 against
7/20), which is the point: the ruler and the human now agree.

**Per source, and this is where it stops being a captioner story:**

| source | n | qwen3-vl | florence2 | I could not label |
|---|---|---|---|---|
| freepixel | 40 | 0.75 | 0.65 | 0% |
| searx:things | 39 | 0.72 | 0.64 | 2% |
| reddit:PixelArt | 36 | 0.61 | 0.39 | 5% |
| hf:lpc-4view | 40 | **0.80** | 0.38 | 0% |
| pxart | 40 | **0.45** | 0.17 | 0% |
| searx:pixel art | 35 | 0.40 | 0.23 | 2% |
| reddit:PixelArtNSFW | 38 | 0.39 | 0.42 | 2% |
| reddit:gamedevscreens | 39 | 0.36 | 0.18 | 0% |
| reddit:AnimatedPixelArt | 38 | 0.34 | 0.26 | 5% |
| itch | 31 | 0.29 | 0.23 | 15% |
| pixelgpt | 40 | 0.28 | 0.30 | 0% |
| sprites-5class | 40 | 0.25 | 0.23 | 0% |
| **hf:opengameart** | **24** | **0.08** | **0.04** | **40%** |

`hf:opengameart` is 38% of the corpus and **nothing can caption it**. Two in
five of the sampled images have no subject a strong vision model can see at
128px — they are fragments, near-empty tiles and sheets of 240 tiny things —
and on the three in five that do, every captioner scores under 0.10. TODO
entry 11 blamed the *text* on that slice; the images are the problem, and
generating captions for them (entry 7) would generate 264k wrong ones.

The other end of the table is the argument for switching: `hf:lpc-4view`
(56,581 images, absent from the fine-tune pairs entirely) goes 0.38 → 0.80, and
`pxart` 0.17 → 0.45.

**Honest limits.** Spot-checking 20 verdicts against a human read gives 17/20,
not the ≥19/20 the TODO entry set. All three disagreements are label wording or
the budget, not judge logic — `weapon icons` scored a miss against "four
pixel-art swords", and a caption that named `anime` at word 16 was cut off by
the 12-word budget — and they cost every model the same, so the ranking holds
where the absolute level should not be quoted to three digits. The labels are
one person's reading, taken from a 128px montage cell, and the abstention rate
is that person's threshold rather than an objective one.

## 2d. The size-conditional captioner order survives, at one end (2026-09-02)

§ 2b flagged `attrs.rank()` as resting on margins of 0.007 and 0.026 that the
old eval set could not resolve. Re-asked on the hand-labelled set, split by
drawn size (native pixels, `max(width,height) / pixel_scale`):

| | <32px, n=86 | ≥32px, n=427 |
|---|---|---|
| qwen3-vl | 0.279 | **0.487** |
| florence2 | 0.279 | 0.330 |
| joycaption | 0.233 | 0.398 |
| wd-tagger | 0.070 | 0.185 |

joycaption − florence2 is **−0.118, CI [−0.165, −0.071]** below 32px and
**+0.068, CI [+0.023, +0.115]** above it. **The flip is real at both ends, and
this is the first measurement that says so** — it was set on margins of 0.007
and 0.026 against a set that could only resolve 0.057, and it turns out to have
been right for reasons nobody had.

Getting the small end required aiming at it. The uniform draw left only 86
labels below 32px and a CI spanning zero, so a second draw took 313 more
*small sprites only*, stratified by source and skipping `hf:opengameart`
(§ 2c). That is the lesson worth keeping: the eval set to grow is the band the
open question lives in, not the set as a whole. 826 labels, 809 with a subject,
2σ = 0.034.

qwen3-vl leads both bands and goes to the top of both lists — 0.280 to
florence2's 0.264 below 32px, where nothing works well, and 0.487 to 0.330
above it.

Overall on all 809 (the mix is now deliberately small-heavy, so these totals
are lower than § 2c's and not comparable to them): qwen3-vl 0.389, florence2
0.299, joycaption 0.279, wd-tagger 0.129. qwen3-vl − florence2 = +0.090,
CI [+0.057, +0.126].

## 2e. Agreement between captioners is the trust signal, and it is free (2026-09-02)

809 hand-labelled subjects, asking how often qwen3-vl names the subject given
what the *other* captioners said. Agreement = the two share a content word.

| condition | n | qwen3-vl right | 95% CI |
|---|---|---|---|
| agrees with florence2 **and** joycaption | 298 | **0.544** | [0.487, 0.601] |
| agrees with wd-tagger | 302 | 0.520 | [0.464, 0.576] |
| agrees with florence2 | 455 | 0.516 | [0.470, 0.565] |
| agrees with joycaption | 557 | 0.443 | [0.402, 0.485] |
| *everything* | 809 | 0.389 | [0.355, 0.424] |
| disagrees with joycaption | 252 | 0.270 | [0.218, 0.325] |
| disagrees with florence2 | 354 | 0.226 | [0.184, 0.271] |

**Independence is worth more than quality.** wd-tagger scores 0.129 on its own
— the worst labeller in the table, an anime tagger out of domain — and its
agreement is worth as much as florence2's, which scores 0.299. It is wrong in
different ways, which is the only property an agreement signal needs.

This is entry 8's yardstick met: keeping the third of images where two
independent captioners corroborate the subject gives **0.544 against 0.389 on
everything**, and it costs no GPU at all — the captions are already stored,
and the test is a set intersection.

It is a **ranking, not a gate**, for the same reason § 1 gave for tag scores: a
0.544 ceiling is not a filter you can export from unconditionally. What it does
give is a defensible tier boundary, and a reason to drop the subject rather
than invent one on the 44% where nothing corroborates it.

**Not yet applicable corpus-wide.** Only 3% of images carry a qwen3-vl caption
today, so the rule waits on entry 0's recaption pass; `bench.agreement` is
written and tested, and the stage that stores it is not.

## 2f. "The artist is right" is false on average, and align knows which ones (2026-09-02)

`attrs` ranks the artist's own words above all four models unconditionally, on
the grounds that a human who made the picture knows what it is. On the
hand-labelled subjects that is not what happens:

| source, on the 658 labelled rows that carry artist words | names the subject |
|---|---|
| qwen3-vl | 0.368 |
| florence2 | 0.302 |
| **the artist** | **0.233** |

The artist is the *worst* of the three overall. What rescues the rule is that
`align` already scores those words against the image, on all 67,907 rows that
have any, and the score separates them:

| `align.cos`, source `artist` | n | artist names the subject |
|---|---|---|
| below 0.068 (`GATE`) | 15 | 0.133 |
| 0.068 – 0.10 | 38 | 0.132 |
| 0.10 – 0.15 | 70 | 0.357 |
| ≥ 0.15 | 17 | 0.471 |

At or above 0.10 the artist is right 0.379 [0.276, 0.483]; below it, 0.132
[0.057, 0.226]. The difference is **+0.247, CI [+0.107, +0.377]**.

**The break is at 0.10, not at `GATE`.** 0.068 was calibrated for a different
question (content overlap against a null) and does not separate this one at all
— 0.132 against 0.133 across it. `attrs.ARTIST_GATE` is therefore its own
constant, and above 0.15 the artist beats every model, which is the half of the
original rule that was right.

Demotion, not removal: the artist keeps its slot in the prompt and loses its
priority. A 64-token text tower cannot tell a terse-but-correct title from a
misleading one, and *Candle in the Clouds* fails in both directions.

## 2g. kNN label propagation has the material; the extraction is the problem (2026-09-02)

Entry 4 wants `neighbours` promoted from a 1.7% last resort. What is actually
available, measured on the 809 hand-labelled subjects with the stored
`emb_image` vectors (k nearest, self excluded, `FLOOR` 0.15):

| | k=1 | k=4 | k=16 |
|---|---|---|---|
| has any neighbour with human text | 0.89 | 0.89 | 0.89 |
| **has one whose text names the subject** | 0.200 | 0.324 | **0.449** |
| has `QUORUM`=3 of them naming it | 0.000 | 0.069 | 0.222 |

**0.449 is above every captioner** (qwen3-vl 0.389 on the same rows). The
material is there, and 89% of images have a neighbour who wrote something.

**But a naive vote does not get it out.** Taking the content words that ≥q
neighbour texts share, with no model at all:

| quorum | fires on | right when it fires | recall |
|---|---|---|---|
| 2 | 0.768 | 0.306 [0.269, 0.341] | 0.235 |
| 3 | 0.600 | 0.315 [0.276, 0.355] | 0.189 |
| 4 | 0.434 | 0.348 [0.296, 0.396] | 0.151 |
| 5 | 0.315 | 0.412 [0.349, 0.475] | 0.130 |

Precision climbs with the quorum and recall falls, and nowhere does the product
beat just captioning the image. So the LLM call in `neighbours.keywords` is not
the overhead — it is the part doing the work, and any cheaper extraction has to
be measured against 0.449, not against zero.

The vote also surfaced a bug: its top words included `title`, `alt` and
`description`, because `focus()` returns short text verbatim and `raw_text()`
had labelled it. 5,782 rows read `title: Pixel Art - Sky TV`. Same bug as
entry 10, every other source; `attrs.unlabel` fixes it and the rows are healed.

Caveat: this is `emb_image`, the base SigLIP2 tower, and a `--freeze-image`
fine-tune does not move it. The ceiling is measured against the neighbours we
have, not the ones a better image tower would find.

## 2h. Neither align nor agreement can arbitrate; the fixed order wins (2026-09-02)

Entry 3 wanted `align` to pick the winning source and the LLM to do nothing but
phrase it — "trust becomes evidence rather than a hunch". Tested on the 809
hand-labelled subjects, that is backwards.

| how the caption is chosen | subject named |
|---|---|
| **`attrs.rank()`'s fixed order** | **0.397** |
| the caption the others most corroborate | 0.320 |
| the source with the highest `align.cos` | 0.290 |

`align` scores only florence2 and wd-tagger on every row, so the head-to-head is
between those two, and it is decisive: picking the higher `align.cos` of the
pair scores 0.273 against 0.299 for always taking florence2 — **−0.026, CI
[−0.042, −0.009]**. It prefers wd-tagger on 24% of images and loses by it.

Not a contradiction of § 1, which found `align.cos` monotone across bands: it is
a good *absolute* filter and a poor *comparator*. Ranking two captions of the
same image is the fine-grained question, and that is where SigLIP2 reads
AUC 0.68–0.76.

Agreement (§ 2e) fails as a selector for a different reason: it picks the
caption that echoes the majority, and the majority here is three weak
captioners against one good one. It says whether to trust a caption, not which
to take — those are different questions and the same number answers only the
first.

**What survives:** the fixed order, which is now itself measured per size band
(§ 2d). Entry 3's second half — that the merge does not need a 35B model to
phrase a decision already made — is untouched by this and still open.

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

## 7. A repeated line in the prompt crashed the LLM, and the lane hid it (2026-09-02)

The pipeline was restarted at 11:31 and its GPU lane logged **nothing at all**
for the next 90 minutes — no `[gpu]` line, not even `waiting-for-gpu` — while
`embed-naflex`, `caption-florence2` and `caption-wd-tagger` each sat on 351
pending rows and the card was 94% free. Stopping and restarting it drained all
three in 70 seconds.

**Where the time went.** `qwen-daily` was crashing on the first request after
every load (`upstream process exited unexpectedly`, ~3.7s in, then a 2-minute
llama-swap reload — cause below), and the two halves of our own error handling
multiply:

* `attrs.ask` treats 502 as llama-swap's model-load window, sleeps **120s** and
  retries once before raising — correct for a load, ruinous for an outage;
* `focus`/`attrs.run`/`neighbors.run` report a failed row as data and carry on,
  which is right for one bad row;
* so a chunk of 256 rows against a down endpoint costs **~8.8 hours**, and the
  `errs and not done` guard that exists to hand the lane back is only asked
  once the chunk is over.

The guard was not missing. Reaching it was the problem. `pipeline._drain` now
raises after **8 consecutive failures**, which `step()`
already handles by moving down the stage list — the lane gives up in ~16
minutes instead of nine hours, and a single bad row still costs nothing because
one success resets the count. The three runners collapsed into it, so there is
one copy of the rule rather than three.

Consecutive failures *alone* — the first version of the guard also required
that nothing had been written yet, copying the end-of-chunk test, and it never
fired once: `focus` answers a text shorter than `FOCUS_MIN` without calling the
model at all, so one short row early in the chunk set `done > 0` and disabled
the escape. Watched live, it sat through eleven consecutive 2-minute failures
still holding the lane.

**The crash is a repeated line in the prompt.** Two near-identical long lines
in one prompt abort llama.cpp during prompt processing:

```
ggml-cuda.cu:106: CUDA error: an illegal memory access was encountered
  current device: 0, in function ggml_backend_cuda_synchronize at ggml-cuda.cu:2530
  cudaStreamSynchronize(cuda_ctx->stream())
```

Isolated on a hand-run `llama-server` with the same `cmd` llama-swap uses,
because llama-swap forwards upstream stderr neither to the journal nor to
`/logs`, which is why this entry went so long without an error message:

| prompt | |
|---|---|
| `title: <68 chars>` + `description: <same 68 chars>` | **abort** |
| either line alone | ok |
| `title` + `title`, or `description` + `description` | **abort** |
| the pair with one word cut from the second copy | ok |
| the pair swapped, or with a blank line between | **abort** |
| the pair differing by one digit (`095` / `096`) | **abort** |
| the pair with one character appended to the second | ok |
| the pair with one word replaced in the second | ok |

Not the length: filler grown to exactly 445 tokens — the crashing prompt's own
length — answers fine, and so does 475. Not the config either: it aborts
identically with flash-attn on and off, `-c 8192` and `-c 131072`, with and
without the mmproj, at `--n-cpu-moe` 36 and 44, and at `-np 1`. So the config
comment blaming `-np` and `-c 8192` was reading a coincidence; those runs will
have carried a duplicated prompt too.

So exact de-duplication is not sufficient and the margin is erratic — a
single digit still aborts while an appended character does not, which is what
an out-of-bounds keyed on token ids rather than on a clean rule looks like.
That makes `pipeline._drain` load-bearing rather than belt-and-braces, and it
is why `neighbours` collapses texts above a 0.9 `SequenceMatcher` ratio instead
of exact-matching: its neighbours are near-duplicate images, so a sprite sheet
titled `... animal 095`, `... animal 096` produced the crashing shape directly.
That collapse is right on its own terms too — `QUORUM` counts sources that
agree *independently*, and one pack was voting once per sprite. Expect the
stage to fire on somewhat fewer images and to mean more when it does.

**Which is 68% of the focus queue.** Most scrapers stamp `description` with the
`title` verbatim, so `raw_text` was building exactly the crashing shape for two
rows in three — the stall was not a flaky endpoint, it was the stage feeding
the endpoint a poisoned prompt on most of its rows. `raw_text` now keeps each
value once. Measured immediately after: **60 rows written, 0 failed, 14s, no
crash**, against 0 rows in the preceding 90 minutes.

**The earlier CUDA-context reading here was wrong**, and wrong in the way § 5
warns about: the arm that "passed with the pipeline stopped" was probed with a
synthetic text I wrote, while every failing arm used real corpus text. The
variable I thought I was testing was not the one that differed. Re-run with
real text and the card completely free, it fails 3 for 3.

**Still upstream, and still worth reporting.** De-duplicating is right on its
own terms and it is what unblocked the lane, but a repeated line is a legal
prompt and aborting on it is a llama.cpp bug. `pipeline._drain` is the
belt-and-braces half: an outage now costs the lane ~16 minutes, not nine hours.

**Yardstick, met:** crashes per hour with `focus` running and nothing else on
the card. 9 in six hours when entry 9 was written, one every ~2 minutes on the
morning of 2026-09-02, and 0 in the verification run.

## 8. The vision captioner was running at 44% of its rate (2026-09-02)

`caption.llamaswap` sent one request at a time, on the assumption that made
`attrs.PARALLEL` 1. That assumption is about a different model: `qwen-daily` is
a 35B MoE with its experts on 8 P-cores, where batching bought 32 -> 38
calls/min. `qwen3-vl` is a dense 8B, fully GPU-resident, and it batches.

Measured over 32 `pxart` images each, same prompt, `max_tokens` 160, warm:

| requests in flight | img/min | vs 1 |
|---|---|---|
| 1 | 46.3 | — |
| 2 | 70.3 | 1.52x |
| 4 | **105.6** | 2.28x |
| 8 | — | HTTP 429 |

Four is a ceiling set by llama-swap's `concurrencyLimit: 4` on that model, not
by the card, and the server runs one slot (`-np` unset) — the gain is
llama.cpp overlapping prompt processing with decode across queued requests, so
it needs no config change outside this repo. Zero empty completions at every
level, so `enable_thinking: false` still holds under concurrency.

Sustained in the real stage — decode, nearest-neighbour upscale, PNG encode and
a commit every 20 rows on top — **106.9 img/min** over the first 260 rows of
the `pxart` pass, i.e. the client-side pipeline is not the constraint.

**Collected, both cheap slices:** `pxart` 5,326 images in 45.4 minutes
(116.3 img/min end to end, decode and commits included), subj@12 on its 40
labelled rows **0.175 -> 0.450**. `sprites-5class` 1,722 images in 15 minutes,
**0.263 -> 0.287** — the marginal slice § 2c predicted, and its full-caption
score goes the other way (0.338 -> 0.287), which is the 12-word budget doing
its job: florence2's longer caption names the subject by accident.

**And the cap matters as much as the concurrency.** The `pxart` pass ran at
116 img/min and the first `reddit:PixelArt` chunk at a third of that: sprites
are upscaled *to* `MIN_PX` 384, while a reddit post is capped *down* to
`MAX_PX` 2048, and this model's vision tokens scale with the image. On the 80
labelled `reddit:PixelArt` rows (a third of them wider than 768, matching the
34.5% of the whole slice):

| cap fed to the model | img/min | subj@12 |
|---|---|---|
| 2048 (`MAX_PX`) | 87.3 | 0.444 |
| 1024 | 123.0 | 0.417 |
| **768** | **132.1** | **0.444** |
| 512 | 133.2 | 0.389 |

768 is the knee: 1.5x for the same accuracy, and 512 buys nothing more and
does lose it. `caption.LLM_MAX_PX` caps inside `llamaswap()` rather than in
`prepare()`, because `MAX_PX` feeds every backend and florence2's 694k captions
were written at the old size.

**What it buys entry 0:** `pxart` 1.9h -> 50m, and the slice that decides the
entry, `reddit:PixelArt` (252,867 images at 0.39 -> 0.61 subj@12), **108h ->
38h measured** (111 img/min sustained, with both fixes in). That is nearly
three days of card time, for one `tmap` and one `thumbnail`.

## 9. The merge model cannot be demoted, and `attrs` is 68 days not 14 (2026-09-02)

Entry 3's remaining question was whether a 0.6-4B model can write two sentences
and fill eleven enum fields as well as `qwen-daily` (Qwen3.6-35B-A3B). Measured
`blind=True` over the **whole 826-subject `opus` set** (809 scorable), each arm
re-running `attrs.run` on the same rows, subject scored at the 12-word budget:

| merge model | calls/min | subj@12 | vs qwen-daily (paired, 5k bootstrap) | parse failures |
|---|---|---|---|---|
| `qwen-daily` 35B-A3B (llama.cpp) | 7.1 | **0.414** | — | 0 |
| `qwen3:1.7b` (ollama) | 58.6 | 0.375 | **-0.040, CI [-0.074, -0.006]** | 17 (2.0%) |
| `qwen3:4b` (ollama, n=200) | 41.0 | 0.374 | -0.043, CI [-0.086, +0.000] | 0 |

**Ruled out.** The 1.7B is 8.2x the rate and loses real accuracy — the CI
excludes zero on the full set, where the n=200 first read could not resolve it.
It also fails to parse 2% of rows (truncated JSON at `max_tokens` 600), and
those rows would stay pending forever, which is the immortal-failure trap the
pipeline rule exists for. `qwen3:4b` is worse *and* slower than `qwen3:1.7b`,
which is § 2d's size condition showing up again in the merge model.

**Routing does not rescue it.** Splitting by how many captioners corroborate
the merged caption (`bench.agreement`, the § 2e signal) leaves the gap flat:
-0.040 CI [-0.074, -0.007] on the 755 images with >=2 corroborators, -0.037 on
the 54 with one. The 35B is not earning its keep only on the hard rows, so
there is no cheap stratum to hand to a small model.

**The number that matters more.** `qwen-daily` answers 7.1 calls/min, measured
over 873 consecutive images with nothing else on the card. 693,498 pending rows
is **68 days**, not the two weeks entry 3 claimed. No model on this shelf closes
that: at 58.6 calls/min the 1.7B is still 8.3 days *and* worse. The only lever
left on `attrs` is fewer rows - entry 8's tiering, which drops
`hf:opengameart`'s 264k (38% of the corpus, 40% of it with no determinable
subject) from the subject question entirely.

**Two small things fixed on the way.** `attrs.ask` now sends
`reasoning_effort: "none"`: ollama ignores both `chat_template_kwargs` and its
own `think: false` over the OpenAI route, so qwen3 spent the whole 600-token
budget reasoning and returned `content=""` with the answer in a `reasoning`
field - the same failure `enable_thinking` was added for, one endpoint over.
llama.cpp ignores the unknown key, so one body serves both. And `pad run`
takes `--lane cpu|gpu`: the GPU lane's LLM stages are deliberately exempt from
`gpu_busy`, so without it they swap a 9GB model in and out underneath an ad-hoc
caption pass.

## 10. The pipeline's own bookkeeping, audited (2026-09-03)

A read of every module against the rules in CLAUDE.md, and then against the
live store rather than against a reading. Four bugs, three ideas killed by the
numbers, one question that can no longer be answered.

**Four rows that could never leave a pending set.** The rule is that a row
which fails permanently must be healed or retired, because the scheduler runs
the cheapest stage with work and one immortal row starves everything below it.
Three places broke it and one made it likely:

* `ingest.retire` cleared `captions`, `stats`, `emb_text`, `dupes` and
  `images`, but not `align`. Every other stage pends on a query over `images`,
  so a retired row leaves those sets by construction - `neighbours` pends on a
  query over `align`, so its orphan is an image that stage can never caption
  and never stops asking about. 22 such rows in the live store.
* `neighbors.run` then dropped exactly those rows again on the other side
  (`ids = [i for i in want if i in per]`), so an image with no vector - which
  `clean` also produces whenever it rewrites a file and calls `embed.forget` -
  was flagged, skipped, and flagged again forever. `""` is already this
  stage's answer for "the neighbours did not agree"; it is now also the answer
  for "there was nothing to ask about".
* `neighbors.topk` raised `selected index k out of range` on any store holding
  fewer than K=16 vectors. `dupes.semantic` had the `min(k, ...)` cap already.
* `db.connect()` ran `DROP VIEW`/`ALTER`/`CREATE INDEX` in **every process**,
  which is a write on a file four writers share; the test suite reproduced
  `database is locked` raised out of `connect()` itself. The DDL now runs only
  when `PRAGMA user_version` differs from a crc32 of `SCHEMA + VIEWS +
  ADDED_COLUMNS`, so it re-runs exactly when that text changes.

**A stage scheduled on one row set and working another.** `pipeline.STAGES`
states each stage's pending query and the runner then writes its own; two had
drifted. `attrs.focus` selected on `artist_text IS NULL` alone while
`artist-focus` was scheduled on "...and it has a caption and no facets yet"
(532,916 rows against 532,313 - 603 wasted LLM calls today, and unbounded once
the backlog thins), and `groups.run` cut sheets with no embedding while `split`
claimed to wait for one, which is the case `groups.sheetness` exists for. The
predicate is now one string used by both.

**`retire` must not touch `verdicts`, and the reason generalises.** The first
version of the fix above cleared verdicts too, on the same "no orphan
references" logic. That is wrong: `verdicts` is 119 hand-typed rows over 19
images, 6 of which survive **only** because retire left them alone, and the
`/label` flow itself writes `is_pixel_art ok=0` and then retires the image. The
distinction is not "is it an orphan" but **is it derived**: `align` is one dot
product away from being rebuilt, a human's judgement is not. Note the same
argument against `retire` deleting `captions`, which is where `gt-human` lives
- 868 gt captions, and the `/label` flow types a subject and then rejects the
image. TODO entry 16.

**Three optimisations that the numbers killed.** Each looked right on the code
and lost to the pending counts:

* *Fold `stats` into the `clean` worker* - both decode the same PNG, one right
  after the other. But `stats` is 694,682/694,682 with **0 pending**: the saving
  applies only to newly scraped rows, on the CPU lane, which is not the
  constraint (the LLM stages are, at 68 days). Against that, `measure()`'s
  float32 copies would land inside a worker already capped at `RLIMIT_DATA` 4 GB
  - the ceiling that got the parent oom-killed once already.
* *Move `embed-text` behind `attrs`* - `attrs` deletes `emb_text` when it writes
  `merged`, so every image is text-embedded twice. But `emb_text` is
  693,816/694,682, already built from the raw captions, and `attrs` has reached
  1,184 images. The second embed is paid lazily and only by rows `attrs`
  reaches, which entry 8 says will not be most of them; reordering would leave
  text search unbuilt for the majority instead.
* *`notpix` ahead of `embed-naflex`*, so the two base-SigLIP2 stages are
  adjacent - one model load per full drain, a few seconds, against a change to
  a documented stage order.

**`align`'s chunk is worth raising, but not the way it looks.** Measured:
`align.pending(limit=256)` costs 0.37s against ~1.03s of work per chunk, so
26% of the stage is its own pending query; at limit 2048 the same query costs
0.35s over 8.3s, i.e. 4%. The trap is that `align.run`'s inner `batch` also
defaults to 2048 *phrases*, which `cli.py` documents as a 2.6 GiB activation
that OOMs while anything else holds the card - today `limit=256` hides that by
never filling a batch. So the change is `limit=n*8, batch=512`: the fixed cost
is amortised and the activation stays under 1 GiB, below where it is today's
documented hazard. Worth ~15 minutes per corpus pass, and `align` runs the
corpus more than once (every tower change forces a `--redo`, and each of
`artist-focus`'s 532k rows adds an `artist` source to its per-source pending
set).

**Whether `dhash` earns its place can no longer be measured.** phash holds
5,033,834 pairs and dhash 5,589,097, and **neither has a single survivor at or
above the veto**: `dupes --apply` retired those images and `retire` deleted
their pairs, so both methods' `max(cos)` is exactly the cut (0.98999995 and
0.98999989). The comparison needs a fresh `pad dupes` run to exist at all -
which is what § 11 then did, regenerating both candidate sets in memory rather
than reading them off the table. dhash stays.

## 10b. The scheduler pays 7.8s a step to be told nothing changed (2026-09-03)

**Half-fixed - see § 10c.** The memo below keeps only a *true zero*, and a
stage parked below its `BATCH_FLOOR` never says zero, so it kept being probed
every chunk. The numbers here stand; the fix was completed on 2026-09-05.

`step()` walks its lane's stages in cost order and runs the first with work.
The walk is not free, and in the state the pipeline is actually in - the cheap
stages caught up, the whole backlog at the bottom of the list - it is most of
what the cheap stages cost. Timed per stage, on 694k rows, with `pad variants`
running beside it:

| stage | lane | pending | probe at n=64 |
|---|---|---|---|
| clean | cpu | 0 | 0.000s |
| stats | cpu | 0 | 1.128s |
| sign | cpu | 0 | 0.000s |
| embed-image | gpu | 0 | **1.390s** |
| split | cpu | 0 | 1.204s |
| embed-naflex | gpu | 0 | **1.379s** |
| notpix | gpu | 0 | **0.797s** |
| caption-florence2 | gpu | 0 | **1.125s** |
| caption-wd-tagger | gpu | 0 | **1.114s** |
| align | gpu | 444,160 | 1.419s |
| attrs | gpu | 514,661 | 0.000s |

**7.8s on the GPU lane and 2.3s on the CPU lane, per `step()`.** The bold rows
are the five empty stages the GPU lane walks past to reach `align`, whose own
chunk is ~8s of work: the probe was ~45% of that stage.

`LIMIT` is why the stages with work are cheap and is exactly why the empty ones
are not. `_at_least` asks `SELECT 1 FROM (pending) LIMIT 64`, and sqlite stops
at the 64th row - on a stage with a backlog that is the first 64 rows it scans.
An empty stage gives it nothing to stop at, so `id NOT IN (SELECT image_id FROM
emb_image)` materialises 690k ids to return no rows at all. The two zero-cost
zeros in the table are the stages whose predicate is a plain indexed column on
`images`; every 1.1-1.4s is a `NOT IN`/`NOT EXISTS` against a second table.

**No index fixes this, which is why the answer is a memo.** `EXPLAIN QUERY
PLAN` puts the three caption stages and `stats` on `SCAN i` plus a correlated
lookup per row, and the filter they scan on - `clean_path IS NOT NULL` - is
694k of 694k rows, so a partial index on it indexes the whole table and saves
nothing. `embed-image` and `embed-naflex` are the documented `LIST SUBQUERY` +
bloom filter over a vec0 table, which is already the fast form (§ *Things that
look wrong*: 0.57s against 10.0s for the correlated one). The scan is the
cheapest way to ask; asking less often is the saving.

**Fixed by remembering the zero** (`pipeline.EMPTY_TTL`, 60s), the negative
half of the `_has_work` memo that was already there for the positive one.
Measured after: 7.40s on the first sweep, **1.45s on every sweep after it**,
and in the live pipeline even that goes - `align` returns a full chunk, so
`_has_work` answers for it.

Two things the memo has to get right, both of them ways to strand a tail:

* **Only a true zero is remembered.** `step()` probes each stage twice, at
  `min_batch` and then at 1, so a stage holding four rows answers no to the
  first and yes to the second. Memoising the first `no` would mean the last
  rows of every stage never drain, which is the failure this file already has
  a test for (`test_tail_drains_to_idle`).
* **A TTL, not invalidation by dependency.** Exact invalidation needs the
  feeds-what graph, and it is not the stage order: `caption-joycaption` is
  last and writes captions that `embed-text`, `align`, `artist-focus` and
  `attrs` all pend on, so "clear the stages below the one that ran" is wrong
  in the one direction that matters. A minute of staleness cannot starve
  anything - work appears in a stage only when another stage commits a chunk,
  and that stage is doing useful work while the memo ages.

## 10c. § 10b's memo only cached zeros, and a floored stage is not zero (2026-09-05)

§ 10b gave `_at_least` a 60s negative memo and measured the GPU lane's probe
cost from 7.8s a step down to ~1.3s. The memo remembered **only a true zero**,
on the argument that `step()` probes each stage twice - at `MIN_BATCH`, then at
1 - and a stage holding ten rows answers no to the first and yes to the second,
so one remembered "no" would strand the tail.

The argument is right and the fix was half of one. A stage with *some* rows and
fewer than it needs never says zero, so it is re-probed every chunk, forever.
`align` is exactly that stage: `BATCH_FLOOR['align']` is 2048 and it sat at
1,170 pending after the re-embed, four places above `embed-text` in the GPU
lane. Timed against the live store, in the order `step()` walks them:

| stage | want | pending | probe |
|---|---|---|---|
| embed-image | 64 | 0 | 1.223s (memoised) |
| embed-naflex | 64 | 0 | 1.219s (memoised) |
| notpix | 64 | 0 | 0.745s (memoised) |
| caption-florence2 | 64 | 0 | 0.958s (memoised) |
| caption-wd-tagger | 64 | 0 | 0.970s (memoised) |
| **align** | **2048** | **1,170** | **2.748s, every chunk** |
| embed-text | 64 | 845,430 | 0.023s → runs |

So every `embed-text` chunk paid 2.75s to be told the same thing about `align`,
against 1.74s of its own work. The same code standalone, six 256-row chunks in
one process with no scheduler around it, ran at **147 rows/s**; in the pipeline
it ran at **53.8**. That gap is the whole of it - `run_texts` was already
clean: 97% of a standalone pass is inside `texts()`, the pending query is 18ms
(it stops early on an index) and `store` plus its commits are 2%.

**The fix is one character of key.** `_empty` is keyed by `(name, n)` rather
than `name`, and the answer cached when `got < n` rather than `got == 0`. The
two-pass probe is preserved exactly, because the second pass asks with `n=1`
and gets its own entry.

| | before | after |
|---|---|---|
| embed-text | 53.8 rows/s (4.75s per 256) | **87.0 rows/s (2.94s per 256)** |
| GPU duty cycle (`nvidia-smi dmon`, 1s means) | 8 of 25s above 50% sm | 14 of 20s |
| 845,414-row pass | 4.4h | **2.7h** |

1.62x, and it is not specific to `embed-text`: any stage below its floor taxes
every cheaper stage the same way, which is why the number moved on a stage that
has no floor of its own.

**What it costs.** A stage that crosses its threshold is noticed up to
`EMPTY_TTL` late instead of on the next step - the trade § 10b already made for
empty stages, extended to short ones, and safe for the same reason: work
appears in a stage only when another stage commits a chunk, and that stage is
doing useful work while the memo ages. Two tests in
`tests/test_pipeline.py` encoded the old immediacy and now clear the memo
where they meant "and a minute passes"; the one they were written to defend
(`test_tail_drains_to_idle`) passes unchanged in substance.

**Still on the floor: 87 against 147.** The rest is the once-a-minute sweep of
the five memoised probes (~5.1s, visible as an 8s chunk a minute) plus the CPU
lane sharing the process. Not chased - the sweep is what keeps a stage that
gains work from waiting forever, and 60s of staleness for 5.1s a minute is the
same trade again.

## 11. The audit's three leftovers, closed - and one repro that no longer repros (2026-09-03)

§ 10 left four things that were minutes rather than research. All four are
done; two of them produced a number worth keeping.

**The orphan `align` rows are gone.** 22 rows over 7 images pointed at ids that
`retire` had removed before it cleared `align`. Pure derived data, so
`DELETE FROM align WHERE image_id NOT IN (SELECT id FROM images)`. One of the
seven was in `neighbours`' flagged set (pending 9,324 -> 9,323), which is
exactly the row that would have had a caption written against a dead id on the
next pass.

**align's chunk: the pending query is a fixed cost, and the scheduler was
paying it 8x over.** Timed on the live corpus with the lane stopped:

| chunk | pending query | per row |
|---|---|---|
| 256 | 0.38s | 1.47ms |
| 2048 | 0.35s | 0.17ms |

The query does not get cheaper with fewer rows - it is one scan either way - so
the whole of it is amortised over the chunk. Over the 694,682 rows queued for
the current redo that is **15 minutes per corpus pass**, and align runs the
corpus more than once (every tower change forces a `--redo`, and each of
`artist-focus`'s 532k rows puts its image back in the per-source pending set).
`pipeline._align` now passes `limit=n*8, batch=512`, as `_neighbours` already
did. `batch` has to move with `limit`: `align.run`'s 2048 default is the 2.6GiB
activation `cli.add_align` warns about, and `limit=256` was the only reason it
never materialised.

**dhash earns its extra pairs. It was not close.** The question was
whether `dhash`'s candidate set is redundant beside `phash`'s, and it could not
be read off the `dupes` table, because `--apply` retired every survivor above
the veto and `retire` deleted its rows - both methods' `max(cos)` is exactly
0.99, the cut. So both sets were regenerated in memory with the same faiss kNN
`dupes.near` uses (k=32, Hamming <= 8), on today's 694,682 images, and joined
back to the cosines already stored:

| set | pairs | scored | >= 0.95 | >= 0.90 |
|---|---|---|---|---|
| both methods | 1,020,023 | 871,850 | 316,284 | 686,388 |
| dhash only | 8,077,796 | 4,877,908 | 374,391 | 1,586,018 |
| phash only | 6,920,079 | 4,293,943 | 445,921 | 1,726,235 |

The two methods agree on **11% of dhash's pairs and 13% of phash's**, and the
pairs each proposes alone are not junk: dhash-only contributes 374,391 pairs the
embedding scores at 0.95 or better, within 16% of what phash-only contributes.
The decision rule was "if it is near zero, drop the method"; it is
not near zero, so **dhash stays** and the veto keeps its second half.

Two censoring effects, both stated because § 5 exists: the `>= 0.95` counts are
lower bounds over the pairs an *older* `near()` run had already recorded and
scored (56% of today's pairs), and the survivors above 0.99 were retired out of
the table entirely. And the low overlap is partly a k-truncation artifact - on a
corpus this repetitive both neighbour lists saturate at k=32, so they diverge
partly by being truncated, not only by disagreeing. Neither touches the
decision: the operational question is what the extra pass buys, and it buys
374k high-cosine pairs the other method's list did not contain.

**And the § 7 repro does not reproduce.** Entry 9 is an upstream report, so the
first step was to re-take the repro on the same build (`llama-server` 0.1.2-dev
build 1, commit `dc72703`) and the same `qwen-daily` cmd. **65 requests, 0
aborts**, in three arms, every one of them real corpus text rebuilt into the
shape `raw_text` used to build before it de-duplicated:

| arm | prompts | aborts |
|---|---|---|
| a synthetic 66-char line, duplicated | 2 | 0 |
| freepixel/searx rows whose `alt` or `description` repeats the `title` verbatim | 25 | 0 |
| the same over `reddit:*` rows, 46-164 chars | 20 | 0 |
| near-identical pairs differing by one digit (`... 028 v2` / `... 029 v2`) | 20 | 0 |

The first arm is the § 5 mistake again and is only listed because it was run
first; the other 65 are corpus text. So the report cannot be filed as it stands:
a bug report whose repro does not fire is worse than none, and this is now the
second time this crash's conditions have turned out not to be the ones written
down. What changed between 2026-09-02 and today is not known - nothing in the
config or the build moved, and the crashing texts themselves were never
recorded, which is the actual lesson.

**The stderr capture is done, and `logLevel` was not it.** Entry 9 said the
capture was a `logLevel` change in the llama-swap config. It is not: set to
`debug`, restarted, and driven with 65 requests and a model load and unload,
llama-swap (v250, `60226b6`) logged **not one line of the upstream's own
output** - not to the journal, not to its own `/logs`. What `debug` does buy is
the distinction between `process exited cleanly` and a crash, which is worth
keeping.

The capture is a four-line wrapper instead, `scripts/llama-server-logged.sh` in
the locag repo, with the `llama` macro pointing at it rather than at the binary
- `cmd:` is split into argv rather than run through a shell, so the redirect
cannot live in the config. Verified: `logs/llama-server.log` now carries
llama-server's own stderr, timings and all, for all three models. That is entry
9's yardstick met (the next upstream death arrives with an error message);
the report itself waits on a repro that fires.

## 12. The tier rule works on two captioners, so entry 8 was not blocked (2026-09-03)

§ 2e measured agreement between captioners as a trust signal and got 0.544
against 0.226. It measured it on the eval set, which carries four to five
opinions per image. **The corpus carries two.** `florence2` and `wd-tagger` are
on all 694,682 rows; `dataset` on 78,414; `qwen3-vl` on 56,273 and rising with
entry 0; `joycaption` on 1,314. So the boundary § 2e implies - two corroborating
sources - is unreachable on 88.7% of the corpus, and entry 8 read that as
"waits on entry 0".

That was the wrong reading. Re-scored on the 806 scorable hand-labelled
subjects, **restricted to the captions the whole corpus actually has**, the
signal is not merely present, it is stronger per opinion:

| opinions available | tier 0 | tier 1 | tier 2 | tier >=3 |
|---|---|---|---|---|
| today (florence2, wd-tagger, dataset) | 0.244 (n=537) | 0.457 (n=234) | 0.886 (n=35) | — |
| + qwen3-vl (after entry 0) | 0.191 (n=277) | 0.449 (n=263) | 0.530 (n=234) | 0.906 (n=32) |
| everything on the eval set | 0.180 (n=189) | 0.327 (n=159) | 0.442 (n=208) | 0.584 (n=250) |

Read down a column and the tiers are the same measurement getting diluted:
with more opinions in the pool, "one of them agrees" is a weaker claim, so the
boundary moves right. With two captioners the split is at **>=1** and it
separates **0.244 from 0.513** (n=537 / 269). Adding a third moves it to >=2
and buys tier 0 an extra 0.05 of purity. Neither is worth waiting for the
other; the constant moves when the coverage does.

**Both confounds were asked, because § 5 exists.** Agreement could be "small
sprites are hard" or "opengameart is hopeless" wearing a hat, and it is
neither:

* *Within source*, on the twelve sources with >=5 labelled images in both
  cells, uncorroborated loses in ten: `pxart` 0.04 -> 0.43, `sprites-5class`
  0.16 -> 0.44, `reddit:PixelArt` 0.24 -> 0.50, `freepixel` 0.25 -> 0.52. The
  two inversions are `itch` (0.25 -> 0.09, n=11 above the line) and
  `reddit:AnimatedPixelArt` (0.35 -> 0.27, n=22).
* *Within drawn size* it is flat where it would have to vary: uncorroborated
  scores **0.24 / 0.25 / 0.25** below 32px, at 32-63px and at 64px and above.
  Size moves the corroborated cell (0.43 / 0.71 / 0.54) and not the
  uncorroborated one, which is the opposite of what a size confound looks like.

**What it costs corpus-wide.** Every image, top-ranked caption against the
rest, 15 seconds of CPU over 694,682 rows:

| tier | images | share |
|---|---|---|
| 0 | 381,068 | 54.9% |
| 1 | 235,102 | 33.8% |
| 2 | 77,447 | 11.1% |
| >=3 | 1,065 | 0.2% |

`hf:opengameart` is 100.0% uncorroborated and `hf:lpc-4view` is 10.5%, which is
the § 2c ranking arriving from a direction that never saw a label - the two
sources at the ends of that table are at the ends of this one. `reddit:PixelArt`
is 90.7% today and will fall as entry 0's pass lands, which is the visible part
of what that pass buys.

**Changed: nothing, in the end.** The abstention was written (`attrs.COMMIT`
above a `CORROBORATED` threshold, `attrs.ABSTAIN` below it, one
`bench.agreement` call on captions `prompt_for` already held in trust order),
committed, and reverted an hour later on § 12b, which measured the thing this
section had not: what `attrs` writes is not the top-ranked caption, it is the
merged one, and the merge behaves differently on exactly these rows.

## 12b. The merge earns its call on tier 0 and nowhere else (2026-09-03)

§ 12 measured the *best single caption*. `attrs` does not write that; it writes
the merged one. On the 806 scorable hand-labelled subjects, split by tier and
compared to the best single caption on the same rows, paired bootstrap over
images:

| rows | best single | merged | lift |
|---|---|---|---|
| tier 0 (n=541) | 0.242 | **0.353** | **+0.111 [+0.065, +0.155]** |
| tier >=1 (n=265) | 0.521 | 0.543 | +0.023 [-0.034, +0.079] |

**The merge is not paraphrasing the artist.** That was the obvious confound,
and it is the wrong way round: the lift on tier 0 is *largest* where the row has
no artist text at all — +0.202 [+0.101, +0.303] on 99 such rows, against +0.090
[+0.041, +0.140] on the 442 that have some. Reconciling two captioners that
share no word is work, and the 35B is doing it.

**So entry 8's remaining proposal was pointed at the wrong half of the corpus.**
Skipping `attrs` on the 381,068 uncorroborated rows would save 37 of its 68 days
by cutting the only rows where the call is worth anything. The rows where it is
provably a no-op are the other side of the line: **313,614 images (45.1%),
about 30 days**, where the merge adds +0.023 with a CI through zero and the
top-ranked caption could be taken verbatim. That is the cut worth designing, and
it is the opposite of the one this entry proposed for two days.

**And it is why the abstention was reverted.** Its whole case was that
committing on tier 0 states a subject that is wrong three times in four. It is
wrong *twice* in three once the merge has run — 0.353, not 0.244 — and the
abstention destroys that 0.353 by construction, on 55% of the corpus, in
exchange for not asserting the other 65%. That is a real trade and it may still
be the right one, but it is a decision about the training conditioning and not
a number: nothing here measures what a wrong subject costs a generator. The
mechanism is three lines and the numbers to re-add it are in this section.

**Facet degeneracy, measured on the way past** (1,184 faceted images, 823 of
them tier 0). Two of the four enums are escape hatches almost everywhere and
carry no information at either tier: `time_of_day` is "unclear" or "not
applicable" on **96.2%** of tier-0 rows and 95.6% of tier >=1, and `setting`
on 95.6% / 92.8%. `perspective` never escapes (0.0%) and `medium` escapes 26.9%
/ 19.1%. The lists thin out the same way — `scenery` is empty on 84.8% of tier-0
rows, `characters` on 65.9%. So "but the facets are still reliable there", the
argument for keeping the call on tier 0, rests on `medium`, `perspective` and
`style` and on nothing else; the other six fields are mostly the model
correctly declining.

## 12c. The tier split on the rows `attrs` actually still owes (2026-09-03)

§ 12 tiered all 694,682 images. Entry 16 has since taken the inherited family
members out of `attrs`' pending set, and entry 8's cut only ever applied to
what is left, so the number that prices the plan is the tier split *of the
pending set*. 17 seconds of CPU, `variants.not_inherited()` and
`bench.agreement` over the captions the whole corpus has:

| | rows | share | days at 7.1 calls/min |
|---|---|---|---|
| `attrs` pending (style NULL, has captions, not inherited) | 484,593 | | 47.4 |
| tier 0 - the merge is worth +0.111 here (§ 12b) | **203,639** | 42.0% | **19.9** |
| tier 1 | 161,643 | 33.4% | |
| tier 2 | 118,514 | 24.5% | |
| tier >=3 | 797 | 0.2% | |
| tier >=1 - what entry 8 drops | 280,954 | 58.0% | 27.5 |

**Run twice, and the first run is the lesson.** Taken while `pad variants` was
still in `group()`, the same query said 527,151 pending and 231,843 in tier 0.
`variants.not_inherited()` reads "no family" off `variant_id IS NULL`, so the
287,675 rows `fill()` had just signed were all still counted as their own
representative. The grouping then put 238,839 images into 29,938 families and
the pending set fell by 42,558. Anything measured off a pending set while the
stage that defines it is running is an upper bound; this one was 8.8% high.

The same caveat has a second half, in the other direction: the restore of
88,665 recolours started minutes after this count and every restored row
arrives unsigned, so it is pending for `clean`, `stats` and both embedders
again. It should *not* return to this set - `sign` gives it a signature, and
`attach()` puts it in the family whose representative already answers for it -
but that is a claim about the mechanism, and the count is 17 seconds, so re-run
it once the restore and the `sign` stage have drained rather than assuming it.

State as of the end of 2026-09-03: the restore finished (`restored 88665, still
rejected 0`, corpus 783,331), `clean` drained them, and **`sign` is 88,665
pending with the pipeline stopped**. `attrs` pending is 484,595 - unchanged bar
two rows, because `variants.not_inherited()` requires a signature, so an
unsigned row is not offered to `attrs` in the first place. The number to watch
is what it does when `sign` runs: every restored recolour that joins an
existing family as a member should leave it where it is, and every one that
does not adds a row.

**The pending set is less tier-0 than the corpus** - 42.0% against § 12's
54.9%. That difference is entry 0 arriving: a `qwen3-vl` caption is a third
opinion, and a third opinion promotes rows out of tier 0. It is the first
measurement of what that pass buys `attrs` in rows rather than in accuracy, and
it cuts the other way from the § 12 table, which asked what tier 0 is *worth*
rather than how many rows are in it.

So the chain in TODO's header resolves: 68 days as written, 47.4 with entry 16
collected, **19.9 with entry 8**, and entry 15's multiple applies to those - a
3x puts it under a week and a 5x at four days.

## 12d. The three facets entry 8 turns on, on the calls that were paid for (2026-09-05)

§ 12b left entry 8 blocked on one question: the merge adds +0.023 [-0.034,
+0.079] on tier >=1, so the case for keeping the call there rests on `medium`,
`perspective` and `style`. Two things decide whether those are worth 3.1 days -
whether the field varies at all, and whether something cheaper already predicts
it. Both are answerable off stored columns with no card. Features are
wd-tagger's tags plus florence2's caption plus four image stats, out-of-fold
over `GroupKFold(5)` on `variant_id`, 2,454 images with `inherited = 0`.

| field | tier 0 majority | tier >=1 majority | classes | majority | oof acc |
|---|---|---|---|---|---|
| `medium` | 0.995 digital painting | 0.975 | 2 | 0.991 | **0.991** |
| `perspective` | 0.380 front-facing | 0.505 | 6 | 0.430 | **0.588** |
| `style` | 0.291 pixel art sprite | 0.257 | 11 | 0.374 | **0.563** |

**`medium` is a constant with a 0.96s price.** 99.1% of the rows say "digital
painting" and a bag of tags reproduces it exactly - 0.991 against a 0.991
majority, which is the model predicting the mode and being right, not a
recovered signal. Whatever the merge is doing on this field, it is not
distinguishing images. `human_medium` exists for the case where it matters and
is set by a person.

**`style` is half phrasing.** The 11 values are synonyms of each other, and
asked word by word - which is how a consumer would condition on it - every
discriminative one is recoverable from tags alone: `grid` 0.991, `rpg` 0.870,
`8-bit` 0.859, `icon` 0.856, `game` 0.855, `sprite` 0.761, `pixelated` 0.792.
The classifier's 0.563 against 0.374 is what is left after the synonym choice,
and the synonym choice is not information.

**`perspective` is the one field the call actually writes**, and it is the
weakest of the three by information and the strongest by residue: 0.588 against
a 0.430 majority, so a cheap pass recovers 28% of the headroom and the merge
holds the rest. Six real values, H=2.1 at both tiers, no escape hatch (§ 12b).

So the facet half of entry 8's trade is one field, not three. That does not
decide the entry - a cheaper pass still has to be built and scored - but the
thing being protected is much smaller than "but the facets are reliable there".

**The first run of this measured the wrong 6,233 rows, and the fold structure
is what caught it.** Read over `image_facets` whole, the sample is 31% one
variant family: 1,992 recolours of the same abstract grid, all inheriting one
representative's answer. `GroupKFold` put every positive of the commonest
`style` value in a single test fold and the pooled AUC for "abstract" came back
**0.415** while "geometric" - a label differing on 56 of 6,343 rows - came back
0.873. Neither number meant anything. `attrs` runs once per family and the
members inherit (`variants.SHARED`), so the denominator for any question about
what a call is worth is `inherited = 0`; the whole-view read also drags § 12b's
own degeneracy percentages, which were taken the same way. Two labels that
differ on 0.9% of rows cannot differ by 0.46 of AUC, and that impossibility is
cheaper to notice than the contamination behind it.

**Repro** (no card, ~4 minutes on the E-cores):

```bash
taskset -c 8-19 env PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python probes/entry8_rep.py
```

## 13. The duplicate cosine cannot tell a recolour from a copy (2026-09-03)

`dupes.VETO` was set at 0.99 by eye, against the fact that 99.4% of sha256
pairs sit at 0.995 and above. `pad dupes --apply` has retired **508,922
images** against it. The question nobody had asked is what those were.

Classified over the 3,000 strongest surviving dhash pairs (`cos > 0.98`), by
the exact tests in `variants.py`:

| what the pair is | share | cos p50 | cos p10 |
|---|---|---|---|
| copy — the same pixels | 10% | 0.98980 | 0.98964 |
| **recolour** — same drawing, different palette | 39% | 0.98980 | 0.98964 |
| frame / pose — same palette, shape moved | 18% | 0.98980 | 0.98964 |
| a different sprite from the same pack | 32% | 0.98980 | 0.98964 |

**The cosine is identical to five decimal places across all four.** No value of
`VETO` separates them; moving it changes how many pairs are cut, never which
kind. SigLIP2 is answering "is this the same sort of picture", which they all
are. 100% of these pairs share a source and 64-77% share an author: the band is
asset packs, not scrapes colliding.

**Two of the four have an exact test, and it is the definition rather than a
proxy.** A recolour is a map from A's palette to B's carrying every pixel of A
onto B. The injective case needs no pair at all: replace each pixel by the rank
of its colour in *first appearance* order and the bijection cancels, so equal
index-image hashes are the equivalence class and one `GROUP BY` finds every
recolour family in the corpus — including families no perceptual hash ever
proposed. Sorted order does not work; a bijection does not preserve the
ordering of the colour values themselves.

That decides **49%** of the band (45% bijections, another 4% recolours that
merge two shades and so are a function but not a bijection, which only the
pairwise `relation()` can see). An integer upscale is undone exactly by taking
every nth pixel, which matters because "the same sprite at 1x and 4x" is the
commonest reason a pair has two canvases here.

**The other half has no test and no threshold either.** Among pairs that
genuinely moved, the fraction of pixels differing decays smoothly from 0 to 1
with no valley to cut at — p50 0.039, p90 0.141, and a thin tail to 0.95 —
because 2% of pixels is a different hairstyle and 80% is both a walk cycle and
a different character. The silhouette barely moves at all (p50 0.003), so most
of them are interior edits rather than poses. Those go to `/pairs` for a person
to name, and the tally there is a confusion matrix against the exact test
rather than a precision number.

**Cost.** One signature is 1.0 ms an image over 6 workers, so the corpus is
about 90 minutes of CPU and nothing else; the pairwise test is two file reads.
Neither needs the card.

**Changed:** `pad variants` and `pad variants --audit`, `/pairs`,
`pair_verdicts`, and `images.pix_sha` / `shape_sha` / `variant_id`. Not
changed: `VETO`, which stays where it is until the labels say otherwise, and
nothing new is retired. A recolour is a second (image, facets) pair with a
different answer to the colour half of what `attrs` conditions on, and the best
positive pair entry 1's embedder fine-tune will get. Retiring one is one stage
deleting another stage's training data; the over-weighting it causes is a
sampling problem (one member per group per epoch) rather than a storage one.

## 13b. What a recolour is worth, and what it costs to keep (2026-09-03)

§ 13 established that copies and recolours can be decided exactly. This is what
follows from it, measured over the 193,000 rows signed at the time:

| relation | families | images | redundant |
|---|---|---|---|
| identical pixels (`copy`) | 481 | 2,050 | **1,569** — 0.8% |
| same drawing (`copy` or `recolour`) | 5,219 | 56,486 | **51,267** — 26.6% |

**Retiring copies is not worth a mechanism.** 0.8% of the surviving corpus,
because `pad dupes --apply` already took them - along with roughly twice as
many recolours. The 26.6% is the whole prize, and the mechanism that handles
it handles copies for free.

**The saving is per stage, not per image.** A recolour changes exactly one
thing, and the stages divide on whether they depend on it:

| stage | shareable | why |
|---|---|---|
| `attrs` facets in `variants.SHARED` | yes | style, medium, perspective, objects, characters, items, scenery: a palette changes none of them |
| `attrs` time_of_day / mood / setting | no | a palette is exactly what changes them - a blue recolour reads as night |
| `caption-*` | no | "a red flower" / "a blue flower" |
| `embed-*` | never | colour-sensitive, and the pair is entry 1's best positive |
| `clean`, `stats`, `align`, `notpix` | no, and cheap | per-file, milliseconds |

`attrs` is 8.4s a call and 68 days for its 693,498 pending rows, so running it
once per family is the single largest lever on it found so far - larger than
either half of entry 8, and composable with them. At 26.6% that is ~18 days.

**Facets are inherited through a view, never copied into the member's row.**
The alternative writes the rep's answer into every member, which makes "attrs
computed this" and "a sibling did" indistinguishable: a re-run cannot be
targeted, and a family that later splits keeps wrong values with nothing to
find them by. `image_facets` resolves at read time, `images.style` keeps its
old meaning, and `image_tags` - the surface downstream already reads - is
rebuilt on top so an inherited style is findable. `inherited` is a column on
the view, so nothing has to guess.

**Colour is already a first-class column,** which is why dropping the merged
caption for a member costs less than it looks: `palette`, `true_palette` and
`n_colors` are exact and per image, so a generator conditioned on facets plus
palette loses nothing a VLM would have told it about colour.

**A recolour family is a free segmentation.** Colours that change as a set
across the family are a part; the ones that never change are the outline and
background. `variants.parts()` returns that partition - exact, no annotation,
no model - and it is derived on demand rather than stored, being one pass over
files already on disk.

### One thing that had to be guarded

A single flat colour canonicalises to a *constant* index image, so every 64x64
flat tile hashed alike and 79 unrelated ones came out as one recolour family.
True by the definition (a red square is a recolour of a blue one) and useless.
0.58% of the corpus, nearly all opengameart tiles that `clean` reduced to one
colour. Guarded in `signature` for new rows and in `group` on the stored
colour count for rows already signed.

### Checked, and clean

The recolour families do **not** contaminate the embedder benchmark:
`pixelgpt`, which `pad bench embed` scores leave-one-out retrieval over, has
**zero** within-set families, so entry 1's decision stands. The hand-labelled
set has 3 families over 7 of its 362 signed images (~2%) - small, and worth
knowing for entry 14 rather than acting on.

## 13c. `pad variants` spent 5 hours electing representatives (2026-09-03)

The signing half of the pass wrote 287,675 signatures and finished. The
grouping half then ran for **4h47m** without printing anything, and the reason
is one query:

```sql
SELECT id FROM images WHERE variant_id=? ORDER BY ... LIMIT 1   -- 999.3 ms
SELECT id FROM images WHERE shape_sha=? AND variant_id=? ...    --   0.4 ms
```

**Nothing indexes `images.variant_id`.** `group()` runs this once per family to
elect the representative, so each one is a scan of 694k rows - and `REP_ORDER`
opens with `coalesce((SELECT max(cos) FROM align a WHERE a.image_id =
images.id), -2)`, a correlated lookup into `align` for every row scanned. Over
the 18,906 `copy` and `variant` families that is **5.25 hours**; with the
signature in the predicate it is **8 seconds**, a factor of 2,500.

The fix is the predicate, not an index. The rows are the same set either way -
the `UPDATE` immediately above the query has just written this `gid` onto
exactly the rows carrying this signature - and `idx_shape_sha` / `idx_pix_sha`
already exist, so it costs no DDL, no migration and no exclusive lock on 694k
rows. `_attach_one` had the same query for the same reason and is fixed with
it; there it is per *arriving image*, in the `sign` pipeline stage, so a
scraped image that formed a new family paid a second of scan inside a stage
budgeted at 1.0ms.

Two general readings, both of which have bitten this file before:

* **A column added by `ALTER TABLE` gets no index by default.** `variant_id`
  arrived with entry 16 and every query on it was written to be correct, not
  fast. `EXPLAIN QUERY PLAN` on the queries a new column introduces is a
  three-minute check that would have caught this before the pass ran.
* **A phase that prints nothing is a phase nobody measures.** `fill()` reports
  every 2,000 rows and was known to be fine; `group()` reports one dict at the
  end, and five hours of it looked identical to a lock wait from outside.

## 13d. Entry 17 has five rows to work with, and `REP_ORDER` is why (2026-09-03)

Entry 17 asks whether a non-representative family member needs a `merged`
caption of its own, and proposed to answer it by scoring, on the hand-labelled
set, a member's inherited-facet conditioning string against its own merged one.
Counted before building any of it:

| | rows |
|---|---|
| non-representative members with their own `merged` caption, corpus-wide | **5** |
| `opus`-labelled rows in any family at all | 102 |
| ...of which non-representative | 5 |

**This is not a sampling accident, it is `REP_ORDER` working.** Its first term
is `(style IS NOT NULL) DESC` - a member `attrs` has already answered is
elected representative, because electing anyone else discards 8.4s and then
pays it again for the same facets. So a member can only hold a merged caption
when *two* rows of one family were answered before the family existed, which is
the 5. The experiment's own control was designed out by the mechanism it is
testing.

The 102 is the second half of it: the `opus` set was drawn before entry 16, and
before the restore, from a corpus whose recolours `dupes --apply` had already
retired - so 88% of the ruler is on rows with no family. Even manufacturing the
missing arm by spending 8.4s a row, the paired comparison ceilings at ~100 rows
and a CI near +/-0.10, against a difference entry 12b measures at +/-0.045.

So entry 17 is **not "an afternoon, no card"**, which is what it claimed. It is
blocked on the same instrument as everything else (entry 14), and the cheap
thing that unblocks it is a `/label` queue restricted to family members, so
that the labels a person is writing anyway land where this question can read
them. The restore of 88,665 recolours raises the natural rate at which the
existing queue draws a member - 34% of the corpus is now in a family - but it
does nothing for the 866 labels already written.

## 14. Why `attrs` is 7.1 calls/min, and what has never been measured (2026-09-03)

**The rate is explained by where the weights are, not by how big the model is.**
`qwen-daily` (Qwen3.6-35B-A3B, UD-Q5_K_M) is served with `--n-cpu-moe 36`: all
layers are on the GPU (`-ngl 99`) but the expert FFNs are in system RAM. A MoE
with 3B active parameters is cheap only when reading those experts is cheap;
here each decoded token is arithmetic on 8 P-cores. The evidence that this is
compute-bound and not bandwidth-bound is already on record and was misread as a
disappointment rather than a diagnosis:

| configuration | rate | source |
|---|---|---|
| `-np 1` (one slot, what runs) | 7.1 calls/min on `attrs` | § 9, 873 consecutive images |
| `-np 8` (eight slots) | 32 -> 38 calls/min, **+18%** | `attrs.PARALLEL` comment; the build then aborts |
| `--n-cpu-moe` sweep, tg128 | 44 -> 37.9 t/s, 40 -> 34.6, **36 -> 42.2**, 32 -> 38.4, 28 -> 38.4 | llama-swap.yaml |

Eight concurrent requests are eight times the work for the same 8 cores, so
batching only amortises a memory read it is not waiting on. **+18% is the
ceiling for any serving change applied to this model**, and that is a property
of the offload, not of llama.cpp, vLLM or the request shape. A model resident
in the 12GB inverts the constraint - batch-1 decode becomes bandwidth-bound,
weights are read once per batch rather than once per request, and continuous
batching scales close to linearly. **This is why the serving-stack question and
entry 15's "what should the call cost" question are one question.**

**vLLM, checked rather than assumed.** It has no `--n-cpu-moe` equivalent;
MoE-expert-aware CPU offload is llama.cpp's one unique trick, and
vllm-project/vllm#33869 and #38256 are open RFCs, not features. So vLLM cannot
serve `qwen-daily` on a 4070 at all. Where it applies: `response_format:
{"type": "json_schema"}` is the same field over the OpenAI route, so
`attrs.ask` needs no edit; xgrammar compiles the grammar and masks on the GPU
where llama.cpp samples GBNF per token on the CPU, which is the same axis
entry 0 found dominant on the vision side; and sleep mode level 1 (weights to
CPU RAM, ~90% of VRAM released, sub-second wake) is what would let it share a
12GB card with SigLIP2 and Florence-2 the way `attrs.unload()` does today.

**What has never been measured, and should be first.** The prefill / decode /
grammar split of the 8.4s. `logs/llama-server.log` and its rotation were
searched for attrs-sized requests: **zero prompts above 800 tokens**, so the §
9 pass did not go through this server and the split has never been read off
`print_timing`. It is three runs over the same rows - schema on, schema off,
prompt truncated to the fixed blocks - and about 15 minutes of card. Every arm
in entry 15 is priced by its answer.

**One shape worth knowing before anyone reaches for prompt caching.**
`attrs.PROMPT` interpolates `{artist_rule}` and `{sources}` *before* its
largest fixed block, so the common prefix across rows is the opening paragraph
and nothing else. Prefix caching buys approximately zero as the prompt is
written today; making it pay means moving the per-row slots to the end, which
is a prompt change and therefore owes TODO entry 15's yardstick.

## 14b. The E-cores are free, and a bench can run on them (2026-09-03)

The llama-swap models are `taskset -c 0-7` onto the 8 P-cores (llama.cpp syncs
its thread pool every layer, so E-cores hold P-cores up). Cores 8-19 are
therefore idle whenever the card is busy, and a CPU embedding bench fits in
them at no cost to anything running.

Measured with the reddit `qwen3-vl` caption pass holding the GPU:

| model | device | rate |
|---|---|---|
| SigLIP2-so400m-384, fp32 | `taskset -c 8-19`, `OMP_NUM_THREADS=12` | **55.9 img/min** (1.073 s/img, 40 images, load excluded) |

`EVAL_N` is 500, so that is **9 minutes per embedder arm** entirely off the
card. A 2-3B challenger is roughly 5x that, so about an hour - still parallel,
still free. `PAD_DEVICE=cpu` now selects this (`pad/embed.py`), and the dtype
follows the device there because `float16` on CPU is unimplemented for half the
ops involved and glacial for the rest: the per-model dtypes in `IMAGE_MODELS`
are a CUDA choice only.

This is what makes "bench a challenger before believing its card" cheap enough
to be the default answer to a new embedder rather than a scheduling problem.

## 14c. The `attrs` call is prefill-bound, not decode-bound (2026-09-03)

§ 14 said the prefill / decode / grammar split of the 8.4s had never been read
off `print_timing`, and that it needed the card. Two thirds of it did not: the
prompt is reproducible on CPU and **the output is still in the database**, so
both token counts can be measured exactly and only the rate they are divided by
is borrowed.

`attrs.prompt_for` was a closure inside `run()`; it is `attrs.build_prompt(db,
row)` now, for no reason other than that a measurement cannot call a closure.
Counts are with the `Qwen3-Embedding-0.6B` tokenizer - same family and vocab
as the merge model, and this is a ratio, not a billing statement.

**The prompt, on 200 sampled pending rows:**

| | tokens | share |
|---|---|---|
| mean prompt | 1110 | |
| shared with the *previous* prompt (what llama.cpp's slot already reuses) | 363 | 32.7% |
| all literal text in `attrs.PROMPT` | 612 | 55.2% |

min 976, max 1259 - the corpus is remarkably uniform here, because the variable
part is two short captions and a facts block, not an artist's essay.

**The output, on 400 rows `attrs` has already answered**, reconstructed as the
JSON the schema forces: **131 tokens**. That is the number that reframes the
entry. At the `--n-cpu-moe 36` sweep's 42.2 t/s, 131 tokens is **3.1s of the
8.4s (37%)**, which leaves **5.3s for prefill** - and only 747 of the 1110
prompt tokens are actually processed, the other 363 being cached, so prefill is
running at roughly **141 tok/s**.

**A prefill slower than decode is the `--n-cpu-moe` diagnosis, again.** On a
resident model prefill is one big matmul and runs 10-30x decode; here the
expert FFNs are in system RAM for prefill exactly as they are for decode, so
the batch buys nothing and 1110 tokens cost more than the answer does. Three
consequences, and they reorder entry 15's arms:

* **Splitting the JSON schema off the caption (arm 3) attacks 37% of the call.**
  Removing the constrained decode *entirely* is a 1.6x ceiling. It was the
  arm this list expected most from, on entry 0's analogy, and the analogy does
  not hold: the vision stage decoded eleven fields against a one-sentence
  alternative, where this one already decodes only 131 tokens.
* **A VRAM-resident model wins on the half nobody was looking at.** 1110 tokens
  of prefill on a 4070 is fractions of a second against 5.3s, before any
  batching. Entry 15's hoped-for 5x is mostly prefill, which also means it
  does *not* depend on the batching argument being right.
* **Prompt order is worth about 20%, on the model we already have.**
  `attrs.PROMPT` interpolates `{artist_rule}` and `{sources}` before its
  largest fixed block, so the run of tokens common to consecutive rows stops
  early - 363 where 612 is available. Moving every literal into one prefix and
  every interpolation after it takes the processed prefill from 747 tokens to
  498: **1.77s, or 21% of the call**, for a prompt edit and no new stack. Not
  free: it is a different prompt, so § 12b's +0.111 would have to be re-scored
  on the `opus` set before it counts.

**The decode rate is no longer borrowed from the sweep.** `qwen-daily` appears
once in `logs/llama-server.log.1` (2026-09-03 01:51) and its own `print_timing`
reads `eval time = 165.59 ms / 8 tokens (42.27 tokens per second)` - the same
42.2 the `--n-cpu-moe` sweep found, now from the merge model rather than from a
`tg128` bench. Eight tokens is a thin sample and it carries no grammar, so it
corroborates rather than settles.

**What is still missing.** No prompt above 682 tokens has ever reached that
server (the token-count histogram over both log files tops out there, and those
are `qwen3-vl`'s), so prefill at attrs' 747-token working size is still
inferred as "whatever is left of the 8.4s" rather than read. llama.cpp also
masks GBNF tokens on the CPU, so real decode is somewhat slower and real
prefill somewhat faster than 3.1 / 5.3. The split moves; the ordering does not,
and the ordering is what the entry turns on - 1110 in against 131 out is not a
decode-bound call under any sampling overhead. One `print_timing` line from one
live `attrs` call closes it.

**Prefix reuse is real and the server reports it.** llama-server picks a slot by
longest-common-prefix and logs the fraction: `selected slot by LCP similarity,
f_sim_best = 0.331`. That is the caption lane, but it is the same mechanism the
363/1110 = 32.7% above assumes, and it confirms the assumption is about a
feature that is on rather than one that would have to be enabled.

## 14d. wd-tagger was fed RGB and the model wants BGR (2026-09-03)

Noticed from the output: orange flames tagged `blue fire`, over and over, while
the VLM and the merge said orange. `blue fire` is on the corpus at a rate a
Danbooru prior does not explain.

`SmilingWolf/wd-eva02-large-tagger-v3` was trained through cv2 and the timm
port kept the channel order. Nothing in its `config.json` says so - `mean` and
`std` are the plain 0.5 triples, and `resolve_data_config` produces an ordinary
RGB transform - so `caption.tagger` fed it RGB for the whole corpus.

Three solid squares and two corpus tiles, eva02-large on the E-cores, each run
twice with the channels as-is and reversed:

| input | as RGB (what shipped) | channels swapped |
|---|---|---|
| solid (220,40,30) | blue theme 0.99, blue background 0.89 | red theme 0.95, red background 0.92 |
| solid (30,60,220) | red theme 0.90, red background 0.86 | blue theme 1.00, blue background 0.86 |
| solid (40,180,60) | green background 0.94 | green background 0.92 |
| derived/244.png | **blue fire 0.99** | no colour tag above 0.35 |
| derived/106.png | blue fire 0.69 | mushroom 0.88, skull 0.77 |

Red and blue are exchanged; green is the swap's fixed point and does not move,
which is why the error looked like an occasional mistake rather than a
systematic one. It is not only colour tags: 106.png trades `blue fire` for
`mushroom` and `skull`, so the wrong channels cost recognition too.

Fixed in `caption.tagger`'s `prep`, one `Image.merge`. **Every wd-tagger row in
the store was produced with the bug** - 694k rows, ~4.3h of card to redo - and
until they are, any colour word in a `wd-tagger` caption is unreliable, `align`
and the merge included.

## 14e. What the wd-tagger bug reached, and what the re-run costs (2026-09-03)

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

## 14f. The captioner was running a third of it on the CPU (2026-09-04)

`pad caption qwen3-vl` had settled at **85.0 img/min** (340 rows in 240s,
measured against the live pass). `print_timing` said where it went: prompt eval
0.2-0.5s at ~1100 tok/s, then **decode at 12.5-17.2 tok/s per slot**, which is
80-85% of every request. Four slots were busy at every sample, so the client
was not the bottleneck - but the card was at **45% util and 135W of a 200W
cap**, and `llama-server` was burning 230% CPU while it generated. A dense 8B
Q8_0 fully resident on a 4070 (504 GB/s over 8.3GB of weights) should step in
~17ms; 62ms says a third of the layers were being read out of host RAM.

The cause was the `qwen3-vl` entry in `llama-swap.yaml` deliberately omitting
`-ngl`, inherited from `qwen-heavy` - where it is right, because that model
genuinely does not fit. This one does. Three changes, one restart:

* **`-ngl 99`.** llama.cpp's auto-fit was leaving layers on the CPU rather than
  filling the card.
* **`-c 16384` -> `-c 8192`.** The log's own `n_tokens = 281-564` per release
  is the whole request; with `kv_unified` and 4 slots, the other 15.5k of KV
  was VRAM that layers could have had.
* **`--cache-ram 0`.** 12,760 of 17,545 requests logged *"making room for
  prompt cache entry, removing oldest entry"* at 20-36 MiB a time. The cache
  can never hit here: every request carries a different image, and the slot
  selector's own `f_sim_best` was 0.29-0.48 - that is the shared prompt text
  and nothing else.

| | before | after |
|---|---|---|
| decode, per slot | 12.5-17.2 tok/s | **35-38 tok/s** |
| prompt eval | ~1100 tok/s | ~1900 tok/s |
| GPU util / power | 45% / 135W | **95% / 191W** |
| prompt-cache evictions | 73% of requests | 0 |
| **end to end** | **85.0 img/min** | **200.0 img/min** |

800 rows in 240s. **2.35x**, and it took the remaining 67,467 `reddit:PixelArt`
rows from 13.2h to **5.6h**. Nothing in `pad` changed; the whole of it was
three flags in another repo. VRAM after: 10.1GB of 12.28GB, no OOM.

The generalisation is the cheap part: **read `print_timing` against the card's
power draw before believing a rate.** 45% util on a stage that owns the GPU is
not "the model is slow", it is work happening somewhere else. Both the `-ngl`
comment and § 2's copy of it were wrong for this model for as long as it has
been running.

## 2i. What the finished `reddit:PixelArt` pass actually bought (2026-09-04)

The slice is done — 253,260 rows, 0 pending, finished 09:55. Entry 0 predicted
the win from a 529-label ruler; here it is measured on all 868, per source,
which is the yardstick that entry named and is now `pad bench caption
qwen3-vl,florence2 --set opus -n 1000 --by-source`.

| source | n | qwen3-vl | florence2 | delta |
|---|---|---|---|---|
| `hf:lpc-4view` | 40 | 0.800 | 0.375 | **+0.425** |
| `pxart` | 41 | 0.439 | 0.171 | +0.268 |
| `reddit:gamedevscreens` | 51 | 0.340 | 0.180 | +0.160 |
| `reddit:IndieDev` | 78 | 0.380 | 0.225 | +0.155 |
| `searx:pixel art` | 53 | 0.359 | 0.205 | +0.154 |
| `freepixel` | 80 | 0.468 | 0.342 | +0.126 |
| `reddit:PixelArt` | 79 | 0.451 | 0.338 | +0.113 |
| `itch` | 78 | 0.314 | 0.229 | +0.085 |
| `hf:opengameart` | 36 | 0.095 | 0.048 | +0.047 |
| `sprites-5class` | 78 | 0.295 | 0.269 | +0.026 |
| `pixelgpt` | 78 | 0.244 | 0.256 | **-0.012** |
| `reddit:AnimatedPixelArt` | 58 | 0.309 | 0.327 | **-0.018** |
| `reddit:PixelArtNSFW` | 55 | 0.321 | 0.358 | **-0.037** |
| `searx:things` | 56 | 0.691 | 0.745 | **-0.054** |
| **pooled** | **861** | **0.387** | **0.296** | **+0.091** |

Three things this changes.

**The pooled gain is +0.091, not +0.131.** Both are the same measurement on
different rulers - § 2c's set has grown from 529 labels to 868 - and +0.091 is
inside the old CI [+0.086, +0.177], at its bottom. The entry is still the best
buy on the list; it is worth about two thirds of what the list said, and the
number to quote from now on is this one, because it rests on 861 scored rows
rather than 529.

**Four slices go the other way, and averaging hid them.** `searx:things` is a
clear loss (0.691 against 0.745) and NSFW, AnimatedPixelArt and pixelgpt are
small ones. Entry 0's original table called pixelgpt and NSFW "tie" from the
smaller ruler; they are not ties, they are places to leave florence2 alone.
This is the whole argument for scoring per source: the pooled +0.091 is an
instruction to recaption everything, and that instruction is wrong for 7,052
images.

**The best remaining buy is `reddit:IndieDev`, not `hf:opengameart`.**
opengameart is 350,816 images - 41% of the corpus and by far the largest
un-recaptioned slice - and it is still not worth running, because at 0.095
against 0.048 both captioners are failing on it and the *absolute* level is
what a downstream stage consumes. Ranking by rows x delta puts IndieDev
(42,028 x 0.155) first and the five winning slices together at **7.2h of card**
at § 14f's 200 img/min. The whole of entry 0's remaining backlog is now
smaller than the slice that just finished.

**Coverage caveat.** `--by-source` reads stored captions and does not caption
what is missing, unlike `bench.captioners`. Coverage was >= 0.94 on every row
of this table except `hf:opengameart` (0.86), whose 0.095 is therefore ~14% low
and changes no conclusion. Read that column before trusting a row.

## 14g. `attrs` was asking a 35B on the CPU what an 8B on the card could answer (2026-09-04)

Entry 19 said to point § 14f's check at the other endpoint: read `print_timing`
against `nvidia-smi` during an `attrs` call, because nobody ever had. The check
found the same signature and a larger cause, and then the fix had to be sized
by the stage that was *not* under test.

**The baseline, 200 rows of the live pending set, `qwen-daily`, one in flight:**

| | |
|---|---|
| end to end | **6.79 calls/min**, 8.83 s/row |
| prompt eval | 1290 tokens at **345 tok/s** = 3.73s |
| decode | **222** tokens at 40.0 tok/s = 5.50s |
| GPU | **30-36% util, 64-80W of a 200W cap**, 8624 MiB of 12282 |

Two corrections to § 14c, which estimated this split without the card. The
output is **222 tokens, not 131**, so the call is **decode-bound (59%), not
prefill-bound**; and prefill runs at 345 tok/s, not the 141 that was inferred
from it. The direction of § 14c's conclusion survives - a resident model wins
the prefill half outright - but the arm it demoted is the larger half.

That also condemns entry 19's own proposal. Re-sweeping `--n-cpu-moe` at a
smaller context can only move the 40 tok/s decode, which is 5.5s of 8.8s: a
fanciful 2x there is 1.6x end to end. The experiment worth running was never a
better split of a model that does not fit.

### The models

Four merge models, same rows, same prompt, one request in flight. The two
challengers were downloaded for this and are still at `/home/juli/models/`.

| model | resident | calls/min | prefill | decode | util / power | VRAM |
|---|---|---|---|---|---|---|
| `qwen-daily` Qwen3.6-35B-A3B Q5_K_M | no, `--n-cpu-moe 36` | 6.79 | 345 t/s | 40 t/s | 33% / 70W | 8624 MiB |
| `qwen3-vl` Qwen3-VL-8B Q8_0 | yes | **19.61** | **3949 t/s** | 50 t/s | 93% / 177W | 10728 MiB |
| Qwen3.5-9B Q6_K | yes | 17.14 | 2823 t/s | 59 t/s | 88% / 182W | 7582 MiB |
| gemma-4-12B QAT q4_0 | yes | 14.74 | 2392 t/s | 53 t/s | 88% / 176W | 8452 MiB |

**Residency is worth 7-11x on prefill and only 1.25-1.5x on decode**, and that
asymmetry is the whole result. Expert FFNs in system RAM cost a batched matmul
far more than they cost a per-token read, so the half of the call § 14c called
cheap was the half being destroyed. Nothing here is a better model; it is the
same arithmetic run where the weights already are.

Ruled out without downloading, on arithmetic: `Qwen3.8-Flash-Next` is 131B-A6B
and `GLM-5.3-Flash` a ~326B MoE, so neither fits; `Qwen3.8-27B` fits only at
IQ3_XXS (10.93 GB), where 10.9 GB resident against 504 GB/s is ~46 tok/s of
decode - barely past the 40 the MoE already gives, for a Q3 quality risk.

### The concurrency, and the stage that was not under test

llama-swap 429s the surplus in 5ms rather than queueing it, so the client's
parallelism, the entry's `concurrencyLimit` and llama.cpp's `-np` are one
number in three places. On `attrs` alone:

| in flight | slots | calls/min | per-slot decode |
|---|---|---|---|
| 1 | auto (4), `-c 8192` | 19.61 | 50 t/s |
| 4 | auto (4), `-c 8192` | 53.61 | 38 t/s |
| **6** | **`-np 6 --kv-unified -c 12288`** | **62.25** | 33 t/s |
| 8 | `-np 8 --kv-unified -c 16384` | 69.39 | 30 t/s |
| 8 | `-np 8 -c 16384`, private slots | 76.26 | 23 t/s |

The last two rows are the `--kv-unified` price: 9% for every slot being able to
see the whole buffer instead of a private 2048-token slice. Both crash on
images; they are here because they are what the sweep said before the captioner
was ever pointed at the config, which is the point of the next paragraph.

**`-np 8` was measured, chosen, and was wrong.** It ran 480 rows of `attrs`
text with no error - and then **segfaulted the server** (`signal: segmentation
fault (core dumped)`, twice) the first time the captioner sent it an image. The
two stages share one entry on purpose, so a config is only as good as the path
it was *not* benchmarked on. `-np 6` holds a **1500-image soak**, and the
boundary between them is not simply memory: 8 crashed at 11617 MiB and 6 is
stable at 11572.

**`-np` also splits `-c` into private per-slot contexts, which is a separate
trap.** `-c 8192 -np 8` is 1024 tokens a slot: **0 of 120 rows** returned, every
one a 400 reading `request (1176 tokens) exceeds the available context size
(1024 tokens)`. Raising `-c` is not the way out either - `-c 32768` OOMs
allocating the 1105 MiB mmproj. Measured over 20,000 logged releases the
requests run **p50 281, p99 1643, max 1896**, so 2048 a slot is 93% spent by an
observed request, on a stage that must survive 484,753 rows unattended; a row
that 400s never leaves the pending set. `--kv-unified` is the fix rather than a
compromise - one shared buffer instead of six private slices, so a single long
request may use all of it.

### What shipped

`-c 12288 --cache-type-k q8_0 --cache-type-v q8_0 -ngl 99 --cache-ram 0 -np 6
--kv-unified`, `concurrencyLimit: 6`, `attrs.MODEL = qwen3-vl`, and both
`attrs.PARALLEL` and `caption.PARALLEL` at 6.

| | before | after | |
|---|---|---|---|
| `attrs` | 6.79 calls/min | **62.25** | **9.2x** |
| `attrs` backlog, 484,753 rows | 49.6 days | **5.4 days** | |
| captioner, same reddit:IndieDev rows | 155.5 img/min | **184.3** | **+19%** |

The captioner gain is the part nobody asked for: `caption.PARALLEL` was 4
because `concurrencyLimit` was 4, and its comment called that "a hard ceiling,
not a tuning choice". It was a ceiling on the old entry, not on the card.

### And it costs no accuracy

`merged`, blind, 400 rows of the `opus` hand-labelled set, scored the way entry
0 is scored:

| merge model | subj | subj@12 |
|---|---|---|
| `qwen-daily` 35B-A3B | 0.556 | 0.434 |
| **`qwen3-vl` 8B** | 0.523 | **0.463** |
| Qwen3.5-9B | 0.526 | 0.444 |

The split between the columns is the honest part of this table. `qwen-daily`
wins `subj` and loses `subj@12`: it writes longer and gets to the subject
eventually, where the 8B names it inside the 12-word budget. `subj@12` is the
yardstick precisely because it asks a long caption and a short one the same
question (`bench.BUDGET`), so the swap wins the metric this repo scores by.
Read it as **no measurable cost**, not as +0.029: each arm overwrote the last
one's `merged` captions, so these are three point estimates and not a paired
test, and +0.029 on n=400 is inside what an unpaired difference of proportions
produces by chance. The 400 rows were put back with a non-blind `--redo`.

### Two consequences that are in no per-call number

`attrs`, `artist-focus` and `caption` now share one resident model, so the
pipeline stops dropping 26GB and loading 9GB every time it alternates its LLM
lanes. `artist-focus` moved because it reads the same `attrs.MODEL` constant,
and keeping it behind would reinstate exactly that swap; it has 532,398 rows
pending and was **not** benched separately. The argument is that distilling an
artist's title is strictly easier than the merge the 8B just matched the 35B
on - which is an argument, not a measurement, and § 5 says to say so.

And `--cache-ram` is wrong here for the reason § 14f found it wrong there.
`qwen-daily` logs `making room for prompt cache entry, removing oldest entry
(size = 206.839 MiB)` and reprocesses all 1290 prompt tokens every call, though
~600 of them are the invariant head of `attrs.PROMPT`. So 6.79 is not the best
`qwen-daily` could do, and the honest comparison is a config-fixed MoE against a
resident 8B. It does not change the verdict - the gap is on prefill, and prefill
is 7-11x - but the baseline in the first table is a floor, not a ceiling.

## 14h. The re-tag pass: the card was the limit, the commit cadence was not (2026-09-04)

Entry 18's re-tag is 845,423 rows - the 694,666 the R/B swap reached plus the
150,757 the scraper has added since - so it was worth 80 seconds of card to ask
where its time goes before spending four hours of it.

`nvidia-smi dmon` across a 2,000-image run says the forward is genuinely the
cost: **sm 100%, 190-198 W of a 200 W cap** for the whole steady state, which
is the check § 14f and § 14g exist to demand. Two knobs were tried against it
and both are noise, which confirms the comments already in `caption.tagger`:

| change | img/s |
|---|---|
| baseline (`batch_commit=20`, 3 prep workers, 4 decode workers) | 52.5 |
| commit every 500 rows instead of every 20 | **55.0** |
| ...and 6 prep workers | 54.6 |
| ...and 8 decode workers | 54.5 |

So preprocessing really does feed the stage faster than it eats (§ 14e), and
the only waste was **the spool write plus `drain()` running 2.5 times a second
on the thread the GPU waits on** - the same mistake as decode-on-the-wait-thread,
in a stage that had already fixed the decode version of it. Worth 4.8%, which
is ~12 minutes of the re-tag.

The fix is not a bigger number: 20 rows is 0.36s of wd-tagger and 100s of
joycaption, so a row count cannot be right for both. `caption.COMMIT_EVERY` is
10 seconds, and a crash now costs the same ten seconds whatever the backend was.

The 55.0 is below the 58 img/s in `tagger`'s comment because that one was a
bench with no store behind it. 845,423 at 55.0 is **4.3 hours**, not 3.3.

The live pass agrees with the bench, which is the point of quoting both: 30,200
rows in the first 572 seconds, of which ~40 are the model load and the one-off
`torch.compile`, is **56.8 img/s** steady, at 195 W and 100% sm. So the four
hours are the forward pass and nothing else, and there is no second thing to
find here.

### Entry 21's two fixes were one fix, and it is the context

`qwen-daily`'s prompt cache never hits, and `--cache-ram` was the wrong suspect:
it is already at llama.cpp's 8192 MiB default. **A prompt cache entry is sized
by the slot context, not by the prompt.** At `-c 131072` a ~1500-token request
writes a **204 MiB** entry, so 8 GiB holds ~40 of them and every request evicts
the oldest - 155 evictions in one run of the log, and each one reprocesses all
1333 tokens at **341 tok/s** though its first ~600 are invariant.

`-c 16384` is 8.6x the largest prompt ever measured on that endpoint (p50 281,
p99 1643, max 1896 over 20,000 releases) and shrinks the entry ~8x. Config
edited and llama-swap reloaded; the `print_timing` line that scores it needs the
card, which entry 18 has, so the before/after is owed.

The general form is the one § 14f already stated and this is the third instance:
**a context set far above the workload is not free headroom.** It cost the
vision endpoint its cache through eviction size, and it costs this one the same
way for a different mechanism.

## 14i. The re-tag landed, and the chain behind it found two ceilings (2026-09-04)

845,423 rows in 4h30m, `done`, nothing left on the cutoff. The card sat at
100% sm and 185-198W of a 200W cap for the whole pass; the average rate was
**51.0 img/s**, below the 55.0 the bench predicted and below the 56.8 the first
ten minutes ran, because the later id ranges carry physically bigger images to
decode. A rate measured on the low-id prefix is a rate measured on the small
images.

**The fix is visible in the aggregate, which is the cheap yardstick.** The pass
runs in id order, so mid-pass the table holds both populations at once - old
buggy rows for images not yet reached, new rows for those done. Sampled at
278,465 new against 426,994 old, as a percentage of rows carrying the tag:

| tag | old (buggy) | new |
|---|---|---|
| `blue hair` | 4.68 | 2.49 |
| `orange hair` | 0.29 | 2.23 |
| `red hair` | 0.90 | 3.69 |
| `blue eyes` | 5.47 | 12.59 |
| `red eyes` | 1.05 | 3.49 |
| `blue sky` | 0.86 | 3.42 |
| `orange sky` | 1.33 | 0.80 |

Blue hair outnumbered red 5:1 before and is outnumbered 1.5:1 after; `blue
eyes`, the most common Danbooru tag there is, more than doubled. Not a paired
comparison - the two halves are different images - but no id ordering explains
a 5:1 hue inversion. Ten rows checked by eye against their derived PNGs agreed
(9 clean; the tenth called a pink sky `blue sky` over cyan water, a tail
misfire, not a channel error).

**`align --redo` OOM'd on the first attempt, and the cause was the re-tag.**
`--batch` counts *images*, but `embed.query_text` did one forward over every
phrase handed to it. Before the re-tag, tagger output repeated enough that
dedup collapsed a 2048-image chunk to roughly 2048 phrases, which is what
`add_align`'s comment assumes; every image now has a distinct tag list, so a
chunk is ~4.7k phrases and the text tower died at "tried to allocate 2.73 GiB"
with the card otherwise empty. `finetune.py` already carried its own loop
around `query_text` for the same reason - the tell that the ceiling belonged
inside the function. `embed.TEXT_BATCH = 1024` now bounds it there, and
`--batch` is a memory-free choice again. The pass then ran 807,649 images in
~55 minutes (230 img/s), leaving 12,849 below `GATE`.

**`emb_text`: 692,812 rows dropped in 83s**, batched 20k with a commit each.
Only the 312 belonging to images with a `merged` caption were kept, because
`attrs --redo` deletes those itself (`attrs.py:597`).

**`attrs --redo` is not 2,164 rows unless you say so.** `redo=True` drops both
the `style IS NULL` test *and* the variant-inheritance clause, so a bare
`pad attrs --redo` selects every image with a non-merged caption: **845,414
rows**, weeks of card, where the intent was the 2,163 whose facets were
computed from buggy tags. The command is `--redo --where "style IS NOT NULL"`.

**18 of those 2,163 returned HTTP 500, and it is the KV cache, not the data.**
`logs/llama-server.log` says `failed to find a memory slot for batch of size
1025` / `failed to find free space in the KV cache`: with `-c 12288
--kv-unified -np 6`, six concurrent prompts share one 12,288-token pool, and
the releases around each failure show `n_tokens = 3939` and `3986` - two large
images alone are two thirds of it. Re-running the same rows at
`PAD_LLM_PARALLEL=1` produced facets for all of them first try. So `-np 6` is a
ceiling on *concurrent prompt size* as well as on the vision path, and a 500
here means "retry narrower", not "bad row". At 2,145 of 2,163 first-pass it is
cheap to leave as a retry rather than lower the parallelism for everyone.

Rate for the pass: 2,163 rows in ~35 minutes at 93% sm and 196W - about 1
row/s, against the 8.4s/image an older comment still quotes for the pre-§14g
merge endpoint.

## 14j. The tags are right and wd-tagger is still not a labeller (2026-09-05)

Entry 18's yardstick, and it comes back "no change". § 2d and § 2e were scored
on tags produced from R/B-swapped images (§ 14d), so both numbers had to be
re-read on honest input before entry 12's verdict or entry 4's wait meant
anything. Re-scored on the whole hand-labelled set as it stood that day (860 labels,
**801 scorable**; the set grows, so an arm is only ever comparable against
another arm scored on the same draw):

| | before (swapped) | after (§ 14i re-tag) |
|---|---|---|
| wd-tagger subj@12 | 0.129 | **0.140** [0.117, 0.164] |
| P(qwen3-vl right \| agrees with wd-tagger) | 0.520 | **0.509** [0.454, 0.562] |
| P(qwen3-vl right \| agrees with florence2) | 0.516 | 0.496 [0.452, 0.538] |

Both differences are inside the interval and the florence2 control moved the
same way, which is the sign that what moved is the label set, not the tags.
It is not a paired comparison and cannot be one - the re-tag overwrote the rows
it would be paired against - so the honest reading is "no detectable change",
not "+0.011".

**What that settles.** wd-tagger stays out of `image_tags` as subject evidence
and stays in `bench.agreement` as corroboration, exactly as entry 12 already
ruled - and the ruling now rests on tags the model was actually fed correctly.
Entry 4 stops waiting on the question. The colour words are fixed and the
corpus is better for it (§ 14i's hue table); what is *not* true is that fixing
them bought a second opinion on the subject. A booru tagger applied to pixel
art is out of domain for reasons that have nothing to do with channel order.

**The third yardstick is not collectible yet.** `bench.tag_precision` reads
/label's tag chips, and of its 184 verdicts **10** were cast after the image's
tags were rewritten (0.80 on those ten, 0.724 on the 174 stale ones - n=10 says
nothing). Per-tag precision against corrected tags needs new labelling, so it
rides along with entry 14 rather than being a measurement anyone can run today.
`blue theme` scoring 0/4 on the old chips is the channel bug being judged by a
person, which is a pleasing confirmation of § 14d and no use as a precision.

## 14k. The restore cost a quarter of what it looked like (2026-09-05)

Entry 16 left one claim to check when the backlog drained: `variants.attach()`
should put each of the 88,665 restored recolours into the family whose
representative already answers for it, so bringing them back costs the cheap
lane and not `attrs`. Counted over `added_at` now that `sign` is at 0 pending:

| added | rows | inheriting members | reps / singletons | unsigned |
|---|---|---|---|---|
| 2026-09-03 (the restore) | 88,665 | **66,052 (74.5%)** | 22,613 | 0 |
| 2026-09-04 (a scrape pass) | 62,092 | 56,558 (91.1%) | 5,534 | 0 |

So the restore added **22,613** rows to `attrs`, not 88,665: at § 14g's 62.25
calls/min that is 6.1 hours of card rather than 23.7, and `attrs` pending is
**511,752** against the 484,593 entry 16 measured before it - the arithmetic
closes to within a thousand rows on the two days' reps alone. Nothing is
unsigned, which is the incremental half working: `sign` is a stage, so a
restored or scraped row joins its family on the way in rather than waiting for
the next corpus-wide `pad variants`.

The scrape day is the more interesting row. 91% of what the scraper brought in
is a recolour of something already here - higher than the corpus's 26.6%,
because a fresh scrape of the same subreddits re-finds sprite sheets and their
palette swaps - and every one of those is a row `attrs` never has to answer.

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

## 14n. SAM3 sees pixel art only above 128px, and its verifier is one scalar (2026-09-05)

Entry 5's step 1, the kill-gate: 200 images from the `opus` set, each prompted
with its own hand-written subject noun and with a noun stolen from another
image in the same set. The false noun comes from that set on purpose — drawing
it from an unrelated word list would measure the tokenizer rather than the
detector. Nearest-neighbour upscale to >=512 first, so a 32px sprite is not
measured through the processor's bilinear resize. CPU, 12 E-cores, 21.4s/image
while the card ran entry 0's caption pass; `PAD_DEVICE` does not reach this
model, it was run with `taskset` and `dtype=float32`.

### The model separates three signals and `post_process` hides two of them

`Sam3Model` returns `pred_logits` (per-query text match), `presence_logits`
(one scalar per image-text pair, from a dedicated presence token) and
`pred_masks`. `post_process_instance_segmentation` returns
`pred_logits.sigmoid() * presence_logits.sigmoid()` and thresholds it, which is
also what a web demo shows. That product is why SAM3 reads as all-or-nothing:
`presence_logits` is clamped to +-10, so its sigmoid is 0.9999 or 0.00005 and
it gates every box at once. The underlying per-query score is not bimodal.

| signal | AUC | true p50 | false p50 |
|---|---|---|---|
| `presence` | 0.6967 | 0.1418 | 0.0223 |
| `cls` (best query) | 0.6603 | 0.8348 | 0.7399 |
| `score` (= cls x presence) | 0.7012 | 0.1129 | 0.0161 |
| mask area | 0.5565 | 0.2672 | 0.2270 |

`cls` sits at 0.57-0.84 whether the noun is right or wrong: on its own it
barely discriminates. **The verifier is `presence`,** a single scalar — which
is cheaper than the mask pipeline, and directly comparable to the whole-image
cosine this entry already has.

### It fails the gate, and the size split says why

Entry 5's condition was "clearly above the 0.68-0.76 the cosine already has".

| slice | n | AUC | CI95 | true @ .5 | false @ .5 |
|---|---|---|---|---|---|
| pooled | 200 | 0.697 | [0.646, 0.745] | 0.255 | 0.080 |
| < 24px native | 52 | 0.670 | | 0.096 | 0.019 |
| 24-32px | 51 | 0.649 | | 0.059 | 0.020 |
| 64-128px | 20 | 0.610 | | 0.300 | 0.200 |
| >= 128px | 73 | 0.812 | [0.738, 0.882] | 0.493 | 0.123 |
| < 32px | 103 | 0.650 | [0.573, 0.724] | | |

Native size is `max(width,height)/pixel_scale`, so an 8x-stored 32px sprite
counts as 32. The upscale does not rescue the small end: below 32px the true
noun fires 6-10% of the time, which is a verifier that abstains on the slice
`hf:opengameart` is made of.

### And no threshold buys the precision the entry wanted

On the slice where it does work at all, >=128px:

| presence >= | recall | FPR | precision |
|---|---|---|---|
| 0.30 | 0.616 | 0.151 | 0.804 |
| 0.50 | 0.493 | 0.123 | 0.800 |
| 0.70 | 0.411 | 0.096 | 0.811 |
| 0.90 | 0.260 | 0.068 | 0.792 |
| 0.95 | 0.192 | 0.041 | 0.824 |
| 0.99 | 0.027 | 0.014 | 0.667 |

Precision is flat at ~0.80 across two orders of magnitude of threshold while
recall falls 0.62 -> 0.19. The score is not calibrated in the region that
matters, so tuning the cutoff trades recall for nothing, and entry 5's
98-99% target is not reachable by moving it. Precision here is against a 1:1
true:false prior; a real tag stream is not 1:1, so read the AUC and the FPR,
not this column, when comparing against another verifier.

**Mask area at AUC 0.557 is the finding behind the finding.** Localisation is
the property entry 5 wanted SAM3 for — "it either returns pixels or it does
not" — and localisation is the signal that carries nothing. What works is a
scene-level presence scalar, which is the same *kind* of instrument as the
cosine it was meant to beat.

### SAM3.1 was not measured, and the run that looked like it was is void

`facebook/sam3.1` ships `sam3.1_multiplex.pt` and no HF weights.
`convert_sam3_to_hf.py` runs to completion on it and reports 840,376,374
parameters, but it loads with `strict=False` and the mapping is a total miss:
**1468 missing keys, 1867 unexpected**. The result is a randomly initialised
model, and it scores like one — presence 0.502 for every prompt, true and
false alike. Anyone re-trying this needs a key map for the multiplex layout
first; the parameter count agreeing is not evidence of anything.

**Read § 14p before quoting the comparison above.** This section scored SAM3
against "the cosine's 0.68-0.76", which is § 5's fine-grain figure from a
different setup. Measured on these same 200 rows the cosine is 0.9348, so the
gap is 0.24, not a tie.

## 14o. What the tag-verification problem actually consists of (2026-09-05)

Taken before designing anything, because entry 5 was written as though `attrs`
were the thing to verify:

| tags | rows | distinct |
|---|---|---|
| `source` (scrape metadata) | 1,907,570 | 2,397 |
| `object` | 14,584 | 1,496 |
| `style` | 6,124 | 423 |
| `item` | 3,991 | 487 |
| `character` | 2,252 | 221 |
| `scenery` | 415 | 165 |

`attrs` has run on **6,124 images**, so its tags are not the corpus-scale
problem yet. `wd-tagger` is: 845,423 captions, one per image with a clean
derived file.

**wd-tagger's probabilities were never stored.** The row is the thresholded
list — `frog, mushroom, fire, english text, no humans, ...` — so the model's
own per-tag confidence, the strongest prior available for exactly this
question, exists at inference and is discarded. Recovering it is a re-run.

**The 184 tag verdicts are 25 images.** `verdicts` holds 184 rows with
`model LIKE 'tag:%'`, 134 of them `ok=1` (72.8%), over 118 distinct tags — but
only **25 distinct images**. That is enough to sanity-check a verifier and not
enough to calibrate one, and it is the same 184 rows § 14j could not collect.
Their vocabulary is Danbooru, which confirms the paragraph above: the labelled
set verifies wd-tagger, not `attrs`.

## 14p. The negative control, as a harness: the incumbent was under-reported by a quarter (2026-09-05)

Entry 25 built. `pad verify <scorers> -n N [--set opus|tags]` scores the tag an
image carries and a tag stolen from another image, and takes the AUC over the
two populations. No human label enters it, so ranking a verifier costs minutes
instead of a labelling session; `pad/verify.py` holds the draw, the scorers and
the arithmetic, and `probes/sam3probe.py` is now one instrument in it rather than
the whole experiment.

**Yardstick met:** the harness returns **0.6967** for SAM3's presence head on
the `opus` draw at seed 0 — § 14n's number to four places, because it replays
that run's stored scores against the same triples.

| scorer | AUC (opus, n=200) | 95% CI | dec | acc |
|---|---|---|---|---|
| `cosine` (pixel tower) | **0.9348** | [0.909, 0.956] | 1.000 | 0.965 |
| `cosine:siglip2` | 0.9251 | [0.897, 0.947] | 1.000 | 0.950 |
| `agree` (4 instruments) | 0.7108 | [0.675, 0.748] | 0.475 | 0.947 |
| `sam3` (presence) | 0.6967 | [0.651, 0.743] | 1.000 | 0.715 |
| `agree:qwen3-vl` | 0.6625 | [0.627, 0.698] | 0.375 | 0.933 |
| `agree:florence2` | 0.6500 | [0.615, 0.685] | 0.330 | 0.955 |
| `agree:dataset` | 0.5400 | [0.520, 0.562] | 0.100 | 0.900 |
| `agree:source` | 0.5025 | [0.500, 0.507] | 0.005 | 1.000 |

`dec` is the fraction of pairs the scorer separates at all and `acc` its
accuracy on those. Both are needed: a scorer silent on most rows and a scorer
wrong on most rows both land at AUC 0.5, and they are opposite problems.

**§ 14n compared SAM3 against the wrong number.** "The cosine is 0.68-0.76" is
§ 5's fine-grain figure from another setup; measured *on these rows* the
incumbent is **0.9348**, and the fine-tune is not the reason — base SigLIP2 is
0.9251, so this is not the `pixel` tower scoring its own training captions.
SAM3 does not sit inside the incumbent's band, it loses to it by 0.24, and it
is the only instrument here that answers every row and is right on just 0.715
of the ones it separates. The conclusion of § 14n hardens; the comparison it
made was too generous.

**The absolute numbers belong to this control, not to the problem.** A noun
stolen from another image is an easy negative — nothing here says the cosine
rejects a *plausible* wrong tag. The ranking is what transfers.

### The same table on the population a verifier will actually run on

`--set tags` draws one tag per image from wd-tagger's own output: 845,423 rows
rather than 866, and "true" means "the tagger wrote it", not "it is correct".

| scorer | AUC (tags, n=1000) | 95% CI | dec | acc |
|---|---|---|---|---|
| `cosine` | **0.6170** | [0.598, 0.636] | 1.000 | 0.631 |
| `agree` | 0.5587 | [0.540, 0.577] | 0.412 | 0.638 |
| `agree:florence2` | 0.5525 | [0.534, 0.571] | 0.395 | 0.633 |
| `agree:qwen3-vl` | 0.5130 | [0.507, 0.519] | **0.038** | **0.842** |
| `agree:dataset` | 0.5025 | [0.498, 0.507] | 0.021 | 0.619 |
| `agree:source` | 0.4995 | [0.497, 0.501] | 0.003 | 0.333 |

Everything collapses, and two of the three reasons are the control rather than
the verifiers: roughly half of wd-tagger's tags are wrong (entry 12), so the
"true" population is half negatives; a stolen booru tag (`no humans`, `simple
background`, `focus`) is often true of the thief's image too. The third reason
is real and is the ceiling this cluster is arguing about: at cos AUC 0.617 the
incumbent cannot police this tag stream.

**`agree:qwen3-vl` is the number to build on.** It speaks on 3.8% of pairs and
is right on **0.842** of them — the highest accuracy of any instrument
measured, on either draw, and its coverage is low only because qwen3-vl has
captioned 290,698 of 845,414 images and entry 0 is still running. A feature
that is silent 96% of the time and near-certain otherwise is exactly what a
logistic regression wants and exactly what a single-verifier threshold cannot
use, which is entry 5's case restated as a measurement.

**`source` tags are not an instrument.** They separate 0.3% of pairs and lose
the ones they separate. 1,907,570 rows of scrape metadata, and as a vote on
what is *in* the picture they are worth nothing — entry 24 counted four
independent opinions and there are three.

### The family vote is the best single feature on the real tags, and stacking naively loses

Entry 27, measured on the same harness the same afternoon. `verify.family`
asks whether an image's *recolour siblings* carry the tag too — `variants.group`
has already proved which images are the same artwork in another palette, and
each sibling's own wd-tagger row is an opinion nobody consulted. The image
itself is excluded from its family, or the true tag would score 1.0 by
construction.

| scorer | AUC on the 456 pairs `family` can speak for | dec | acc |
|---|---|---|---|
| `family` | **0.7779** | 0.831 | 0.823 |
| `cosine` | 0.6310 | 1.000 | 0.660 |
| `agree` | 0.5647 | 0.340 | 0.690 |

Pooled over all 1,000 it is 0.7624 at 43.8% coverage — the only feature that
clears 0.7 on the population a verifier would actually police, and it costs one
scan of `images` (41s for 1,000 pairs, all of it CPU).

**The caveat is not small.** A recolour is near-identical input, so a tag wrong
on one member is likely wrong on its sibling: this measures the tagger's
consistency as much as the tag's truth, and it is the *least* independent
feature in the cluster. It says a tag is out of family, not that it is false.

**An unweighted rank-sum of the three is worse than `family` alone**: 0.7385
for `family+cosine`, 0.6236 with `agree` added, against 0.7779. Two reasons,
both of which are instructions for entry 5. The features are far from equal and
an equal weight is the wrong prior — that is what the regression is for. And
silence is not a low score: `agree` is a tie on 66% of these pairs, and
substituting a floor for those NaNs actively misranks them. "Did this
instrument speak" has to enter the model as its own term.

## 14q. The caption server aborts every 16 minutes, and has for the whole pass (2026-09-05)

**Superseded by § 14s: it is a fixed upstream bug, not a repro.** The
measurements below stand; the conclusion that entry 9 could now be filed does
not.

**Corrected the same night it was written.** This section first blamed the
offline test suite: `pytest -m 'not store'` OOMed against the card at 03:52:01
and `llama-server` aborted minutes later, which looked causal. It is not. The
journal has the aborts to the second, and they are periodic:

```
01:32:57  01:59:36  02:16:38  02:32:58  02:50:41
03:06:23  03:22:04  03:39:27  03:56:11  04:13:26
```

Ten since entry 0's pass started at 00:43, every 16-17 minutes, with only CPU
jobs running between the last two. Eighteen in the two llama-server logs. The
03:56 one is the one this section blamed on a coincidence four minutes wide.

Every one is the same failure:

```
ggml-cuda.cu:106: CUDA error
CUDA error: an unsupported value or parameter was passed to the function
  current device: 0, in function ggml_cuda_mul_mat_cublas_impl
  cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, ...)
```

The six in-flight requests get a 502, llama-swap logs `process exited: code=-1,
err=signal: aborted (core dumped)`, waits a fixed **2:00** and restarts.
`util.urlopen_retry` rides it out, so from the pipeline's side it is invisible -
which is why it ran for hours unnoticed. **It costs entry 0 about 10.6% of its
wall time**: 10 aborts x ~2:15 of dead card in 212 minutes, and the pass is
running at 154.6 img/min against the 184.3 § 14g measured.

The task id at the abort is not fixed but the recent ones cluster tightly -
19508, 19962, 20900, 21234, 21839, 21928, 22651, 22657 - so it is roughly a
volume, not a particular request. Older entries in the rotated log abort at
33k-56k, from a period with a different mix on this endpoint.

**This is entry 9's repro.** That entry has been waiting for an upstream death
with stderr attached, and there have been eighteen: same build, same model,
`-ngl 99 -np 6 --kv-unified -c 12288`, sustained vision requests, fires within
20 minutes every time. llama-swap logs a `Capture <n> compressed and saved` line
for each request it 502s, which is a lead on the exact payloads and worth
following before filing.

**One real fix came out of the wrong theory anyway.** `dupes.vectors` had a CPU
fallback for a busy card and it guards the *copy* of the vectors; the
`chunk x N` similarity matmul one line below is the larger allocation - 845k x
768 fp16 is 1.2 GB and fits in what a caption job leaves free, one 2048-row
similarity chunk is 3.4 GB and does not. That is why the offline suite OOMed at
all, and CLAUDE.md says it must stay offline. `dupes.chunk_sim` now moves the
matrix to the CPU on the first OOM, and both callers (`dupes.semantic`,
`outliers.isolation`) go through it.

## 14r. Entry 5's ensemble, per condition (2026-09-05)

`pad verify --ensemble` fits a logistic regression over the four features that
exist - `family`, `cosine`, `agree:qwen3-vl`, `freq`, plus a silence term per
instrument - out of fold and grouped by image (`verify.ensemble`, 5-fold
`GroupKFold`). Split by whether `family` can speak at all, because pooling the
two hides the only thing the fit is for:

| rows | ensemble | best single feature | delta |
|---|---|---|---|
| `family` speaks (43.8%) | **0.7802** | `family` 0.7702 | +0.010 |
| `family` silent | **0.6548** | `cosine` 0.6335 | +0.021 |

Real, and small. Worth having because it is ten lines over features that had to
exist anyway, not because stacking rescued anything: an unweighted rank-sum of
the same features scores 0.6236 against `family` alone at 0.7779 (§ 14p), so
the weights are the whole of it, and silence has to enter as its own term
rather than as a floor.

**This section is written up from the run's own report, three days late.** The
number was quoted by TODO.md entry 5 and by § 14x while § 14r did not exist -
two citations pointing at nothing, which is the failure mode this file is meant
to prevent. § 14x is the reproducible version of the same fit on a seeded draw
(0.7266 pooled), and it is the one to re-run.

## 14s. The abort was fixed upstream sixteen days ago, and the rebuild is worth 27% (2026-09-05)

§ 14q found the caption server aborting every 16-17 minutes and called it
entry 9's long-missing repro. It was not a repro, it was an out-of-date build.
`/home/juli/llama.cpp` was at `dc72703f` (2026-08-19), 299 commits behind
`origin/master` `427291b` (2026-09-04), and the fix is `d9b6be0`
("ggml-cuda: provide static workspace for cuBLAS handles", #26574), **authored
2026-08-20 - one day after our build was cut**.

It is the crash, exactly. The old tree declares
`cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES]` - one handle per device,
shared across all 8 streams (`GGML_CUDA_MAX_STREAMS`, with `curr_stream_no`
selecting) - and calls `cublasSetStream(ctx.cublas_handle(), main_stream)` at
`ggml-cuda.cu:1419`, 129 lines above the `cublasGemmEx` that aborts at `:1548`.
The new tree makes it `cublas_handles[DEVICES][STREAMS]`, binds the stream once
at creation, and gives each handle its own `cudaMalloc`'d workspace via
`cublasSetWorkspace`. A shared handle driven from concurrent streams, where one
thread's `SetStream` races another's in-flight `GemmEx` over one implicit
workspace, is precisely how cuBLAS returns "an unsupported value or parameter"
intermittently. It accounts for every observation § 14q recorded: it needs
concurrency (`-np 6`, under the 8-stream ceiling), it is intermittent, and it
fires **1-2ms after a `launch_slot_`** - a new slot starting work on another
stream while the others are mid-gemm.

So **entry 9 is deleted, not filed.** The bug report it was waiting on has been
closed since before the crash was first seen here. Two dead ends it did produce,
recorded so nobody re-walks them: the `selected slot by LCP similarity` line
that precedes every abort is not a clue (8262 of 8280 launches say it), and the
crash never lands mid-generation.

**The rebuild is worth 231-233 img/min against § 14g's 184.3** on the same
`caption.llamaswap` path, 400 images, `-ngl 99 -np 6 --kv-unified -c 12288`
unchanged, with the card at 94% and 187W of a 200W cap while it ran. That is 1.26x raw and 1.50x against the 154.6 img/min the aborts
were actually delivering (§ 14q). The wrapper
(`locag/scripts/llama-server-logged.sh`) points at
`/home/juli/llama.cpp-head/build/bin/llama-server`; `LLAMA_BIN` reverts it.

The abort is gone as far as 42 minutes can say: zero in the journal from the
12:20 swap to 13:02, across the two 400-image probe runs below, against a
13-31 minute mean time to failure on the old build. That is consistent with the
fix and is not yet a soak - the honest claim is "no longer fires in the window
that always used to contain two or three of them".

### The preprocessing change came with it, and it is a wash

`56db501` (#27594) also landed in those 299 commits, and it moves Qwen3VL's
mtmd preprocessing from `RESIZE_ALGO_BILINEAR` to `RESIZE_ALGO_BICUBIC` - the
enum's meaning changed too, since old `BILINEAR` meant "stretch to target
resolution" and every algo is now Pillow-compatible. That is a change to the
captioner's input, on pixel art, under a stage that has already written 348,029
`qwen3-vl` captions. It was swapped in unmeasured, which is the mistake here.

Agreement with the old caption is the wrong yardstick: its best case is
"identical", so it cannot see an improvement. The referee is the image, as
`align.py` argues - `cos(emb_image, text_tower(phrase))`, paired, because both
captions describe the same picture. `caption.llamaswap` sends `temperature: 0`,
so a difference is the build and not sampling, and every stored `qwen3-vl`
caption was written 2026-09-02..09-05 08:10 by `dc72703f`, so the old side
needs no date filter. `probes/resizeprobe.py`, 400 images, seed 0:

| tower | old | new | delta | 95% CI | new wins | old wins | sign test |
|---|---|---|---|---|---|---|---|
| `pixel` | 0.1724 | 0.1710 | -0.0014 | [-0.0028, +0.0000] | 77 | 82 | p=0.75 |
| `siglip2` | 0.1654 | 0.1644 | -0.0010 | [-0.0030, +0.0010] | 75 | 84 | p=0.53 |

**No difference.** Wilcoxon over the changed captions is p=0.34 and p=0.38;
below-`GATE` goes 0.055 -> 0.062 on `pixel` and 0.095 -> 0.092 on `siglip2`,
i.e. in opposite directions. Both towers are reported because `pixel` is
fine-tuned on this corpus and could prefer the phrasing it was trained on;
`siglip2` has never seen either build and says the same thing.

Two traps in reading this, both of which caught me first time round. The raw
`(new > old)` rate is 0.19, which looks catastrophic until you notice it counts
ties: 151 of 400 captions are byte-identical, and `align.phrase` keeps only the
first sentence, so of the 249 that changed textually only 159 changed their
*subject phrase* at all. Those 159 split 77/82 - a coin flip. And the length
confound `align.py` documents (a longer phrase fills more of the 64-token
tower) runs *against* the new build here, which is 128 chars to the old 125,
so it cannot be manufacturing the null.

### The verdict is equivalence, not just a failed test

"No significant difference" on its own would be worthless here - with 159
informative pairs it could mean the effect is absent or merely that the probe
is blind. So the bound, on the `pixel` tower: paired delta sd is 0.01455 over
all 400 (0.02297 over the informative ones), which puts the **minimum
detectable effect at 0.00204 cos** (80% power, alpha 0.05) - 1.2% of the old
mean of 0.1724. Two one-sided tests then give the positive claim rather than
the absence of one:

| equivalence bound | TOST p | verdict |
|---|---|---|
| +-0.0020 cos | 0.174 | inconclusive |
| +-0.0050 cos | <0.0001 | **equivalent** |
| +-0.0100 cos | <0.0001 | **equivalent** |

**The two builds are equivalent within +-0.005 cos.** What makes that a real
answer and not a technicality is the scale it sits on: `align.py`'s own
calibration measures a *wrong* subject against a right one at 0.063-0.136 cos,
so the bound is between a thirteenth and a twenty-seventh of the thing this
score exists to detect, and 0.13 of the 0.0387 sd across images. A change big
enough to matter to any consumer of `align` would have been caught several
times over.

What did change is which captions: 62% of them, re-worded. The worst single
loss is a dragon's eye and snout re-read as a treasure chest (-0.074) and the
best single gain is an elf gaining "with white hair and a tail" (+0.055). The
subject flips both ways in roughly equal number, which is what a p=0.75 sign
test means and is the reason not to read the anecdotes as a direction.

**Keep the new build.** 1.26x on the captioner, the abort gone, and grounding
equivalent within a bound thirteen times smaller than a wrong subject.
The corpus does now straddle two preprocessing regimes, which is a real but
unavoidable cost - the alternative was staying on a build that aborts every
fifteen minutes.

## 14t. Entry 0 is collected, and it predicted its own result (2026-09-05)

All five slices entry 0 named are recaptioned with `qwen3-vl`, at 100%
coverage: `reddit:IndieDev` 42,106, `reddit:gamedevscreens` 22,330, `freepixel`
14,707, `itch` 6,235, `searx:pixel art` 906. Yardstick as the entry specified
it - `pad bench caption qwen3-vl,florence2 --set opus -n 1000 --by-source`, run
on the E-cores (`taskset -c 8-19 PAD_DEVICE=cpu`) against a live pipeline, so
it cost no card at all:

| slice | n | qwen3-vl | florence2 | delta | entry 0 predicted |
|---|---|---|---|---|---|
| `reddit:gamedevscreens` | 51 | 0.340 | 0.180 | **+0.160** | +0.160 |
| `reddit:IndieDev` | 78 | 0.380 | 0.225 | **+0.155** | +0.155 |
| `searx:pixel art` | 53 | 0.359 | 0.205 | **+0.154** | +0.154 |
| `freepixel` | 80 | 0.468 | 0.342 | **+0.126** | +0.126 |
| `itch` | 78 | 0.314 | 0.229 | **+0.085** | +0.085 |

The four slices where qwen3-vl loses were correctly left on florence2 and still
lose by the same margins (`searx:things` 0.691 against 0.745,
`reddit:PixelArtNSFW` 0.321/0.358, `reddit:AnimatedPixelArt` 0.309/0.327,
`pixelgpt` 0.244/0.256), and `hf:opengameart` is still hopeless on both
(0.095/0.048). So the per-slice table entry 0 was ordered by was not a
post-hoc rationalisation of a pass that had already run: the same numbers came
back off the finished corpus.

**What this changes is the schedule, not the score.** Entry 0 was the only
thing queued ahead of entry 22 for the card, and the reason it outranked it was
its size. It is spent, so entry 22 - one encoder for `emb_image` - is now the
top of the card queue, and it unblocks entry 26 and shares its
pipeline-stopped window with entry 23's schema change. (§ 14u then killed
entry 23 before that schema change was made, so entry 22 has the window to
itself.)

**The trap in reading this table** is the `cov` column, which is why
`--by-source` prints it. It reads stored captions only, so a slice that was
never recaptioned shows the *old* model's score at coverage 1.00 and looks like
a fair comparison. The five rows above are trustworthy because their coverage
went 0 -> 1.00 across this pass; `reddit:AnimatedPixelArt` and
`reddit:PixelArtNSFW` sit at 0.98 on the qwen3-vl arm from incidental captions
and are quoted here only to confirm a sign, not a magnitude.

## 14u. Entry 23 is dead: wd-tagger's confidence is a tag prior, not evidence (2026-09-05)

Entry 23 proposed storing the probability the 0.35 threshold throws away, on
the argument that it is "the strongest per-tag prior available" and that "every
ensemble below is uncalibrated without it". It costs a column, a migration and
a 4h30m corpus re-tag, and its own yardstick was a kill-gate: beat § 14p's
0.697 or do not build on it.

Measured first, on `verify.triples`' negative control, with no column and no
corpus pass - `caption.tagger(..., scores=True)` is the same forward pass over
400 images (`probes/wdprobe.py`). A word scores as the highest probability among
the tags that reduce to it, which is the mapping every other scorer in
`verify.py` is ranked through.

| draw | AUC | 95% CI | true>0 | false>0 |
|---|---|---|---|---|
| `opus` | **0.5564** | [0.540, 0.574] | 12.2% | 1.0% |
| `opus`, where either spoke (13.0%) | 0.9430 | [0.865, 0.999] | | |
| `tags` | 0.8546 | [0.824, 0.885] | 100% | 23.2% |
| `tags`, **where both spoke (23.2%)** | **0.3382** | [0.260, 0.423] | | |

**The 0.8546 is circular and must not be quoted.** On the `tags` draw "true"
*means* "the tagger wrote it", so `true>0` holds by construction: a pooled AUC
there scores the threshold decision the label was taken from, not the
probability. The only non-tautological subset is the 23.2% of pairs where the
stolen word also fired, and there the probability is **0.3382 - significantly
worse than a coin flip**, with the CI excluding 0.5.

**And it points the wrong way for a reason.** On that subset the stolen word is
systematically the *more common* one (mean log-frequency 10.14 against the true
word's 8.33), and probability correlates **+0.360** with corpus log-frequency.
`verify.freq` alone scores 0.1909 on the same rows - the same signal, inverted
and stronger. So wd's confidence is largely a **tag** prior, which the ensemble
already carries as `freq`, and not per-(image, tag) evidence at all. Entry 23's
premise was half right: it is a prior, and a prior over the wrong thing.

The `opus` row is the same shape as `agree:qwen3-vl` in § 14p - near-useless
pooled (0.5564), excellent on the 13% it speaks for (0.9430). That is a feature
with a silence term, not a verifier, and § 14p already established the
distinction. Entry 23 is deleted; no column was added and no re-tag was run.

**What it cost to find out: one 400-image forward pass, no card window, no
migration.** The entry had been sitting behind "blocked on a card slot" for the
4h30m re-tag it assumed it needed, when the number that killed it needed
minutes. Ask the kill-gate on a sample before booking the pass it gates.

### `verify.triples(source='tags')` was never seedable, and it produced a wrong number here

The `tags` branch drew with `ORDER BY random()`, which ignores `seed`. So the
argument `triples` documents as making scorers "directly comparable" did
nothing on the draw § 14p's real-population column was measured on: two runs of
`pad verify` ranked their scorers on different pairs.

It bit immediately. This probe cached its score vector under `(source, n)`, and
the second run zipped that cache against a **fresh** draw - different images,
different words - and printed **AUC 0.7940** out of nothing. The number was
plausible, sat between the two honest ones, and was pure artefact. It is § 5's
rule again: the inputs were wrong, not the model.

Fixed to a multiplicative hash over `image_id`, which is uniform, stable across
runs and processes, still a pushed predicate rather than a sort over 845,423
rows, and shifted by `seed` so a second independent draw is still available.
The probe's cache is now keyed on a hash of the draw itself, so a mismatch
cannot recur silently. **Any `tags`-column number in § 14p predates this and is
not reproducible from its stated command**; the scorers were ranked against
each other within a run, which is what those rankings claimed, but the pairs
are gone.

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

## 14x. § 14p's tags column, re-collected on a draw that reproduces (2026-09-05)

§ 14u found `verify.triples(source='tags')` was never seedable, which left every
number in § 14p's real-population column un-re-derivable from its own command.
Re-run on the seeded hash draw, `-n 1000 --set tags --seed 0`, on the E-cores
while the card ran entry 22's pass:

| scorer | AUC | 95% CI | pairs | decided | acc | § 14p |
|---|---|---|---|---|---|---|
| `family` | **0.7695** | [0.737, 0.798] | 455 | 0.815 | 0.822 | 0.7779 |
| `cosine` | 0.6120 | [0.592, 0.631] | 1000 | 1.000 | 0.640 | 0.6170 |
| `agree` | 0.5677 | [0.548, 0.588] | 1000 | 0.435 | 0.657 | 0.5587 |
| `freq` | 0.5175 | [0.491, 0.543] | 1000 | 1.000 | 0.506 | — |

**The old numbers were sound, just unreproducible.** Every scorer lands inside
or beside its § 14p value and the ordering is unchanged, so nothing built on
that column has to be revisited - which is worth stating explicitly, because
"the draw was broken" and "the results were wrong" are different claims and
only the first one is true here.

Entry 5's ensemble on the same draw is **AUC 0.7266 [0.705, 0.747]**, n=1000,
out-of-fold and grouped by image - pooled over both conditions, so it sits
between § 14r's 0.7802 where `family` speaks and 0.6548 where it does not.

**Its weights corroborate § 14u from the other direction.** `freq` gets a
**negative** coefficient (-0.325): a commoner tag is *more* likely to be the
stolen one, which is precisely the mechanism that made wd-tagger's
frequency-correlated confidence score below chance. Two independent fits of the
same fact, and neither was looking for it.

| term | weight |
|---|---|
| `family` | +1.069 |
| `family?` (silent) | -0.715 |
| `cosine` | +0.397 |
| **`freq`** | **-0.325** |
| `agree:qwen3-vl` | +0.203 |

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


## 14z. The neighbour vote is worth +0.078, and the re-embed was worth nothing (2026-09-05)

Entry 26's scorer, and the re-run § 14x was owed on the single-encoder table,
are the same command: both are `-n 1000 --set tags --seed 0`, the identical
draw § 14x used, so every column below is directly comparable with it.
`PAD_DEVICE=cpu` on cores 8-19 with the pipeline holding the card - the whole
run is **3m40s**, of which 41s is the neighbour matmul.

`verify.neighbour` is the fraction of an image's k=16 nearest neighbours whose
*own* wd-tagger row carries the tag being checked. Model-free: the vectors are
stored, the neighbours' tags are stored, and `neighbors.topk` is one
(1000 x 845k) matmul.

| scorer | AUC | 95% CI | pairs | decided | acc | § 14x |
|---|---|---|---|---|---|---|
| `family` | 0.7695 | [0.737, 0.798] | 455 | 0.815 | 0.822 | 0.7695 |
| **`neighbour`** | **0.7526** | [0.732, 0.773] | **1000** | 0.843 | 0.777 | new |
| `cosine` | 0.6111 | [0.592, 0.631] | 1000 | 1.000 | 0.637 | 0.6120 |
| `agree:florence2` | 0.5620 | [0.542, 0.582] | 1000 | 0.410 | 0.651 | — |
| `freq` | 0.5176 | [0.492, 0.543] | 1000 | 1.000 | 0.507 | 0.5175 |

| ensemble | AUC | 95% CI |
|---|---|---|
| without `neighbour` (= § 14x's fit, re-run) | 0.7262 | [0.704, 0.747] |
| **with `neighbour`** | **0.8038** | [0.785, 0.822] |

**The re-embed moved this by nothing, and that is a result with a bound.**
`cosine` went 0.6120 -> 0.6111 and the ensemble 0.7266 -> 0.7262, against a CI
half-width of 0.021 on the same draw: the two-encoder contamination § 14l found
and entry 22 spent 3h52m of card fixing is **1/50th of the CI** on the tag
verifier, and 1/180th of what the neighbour feature is worth on the same scale.
Entry 22 was still right - a corpus embedding table that means two things is
not a defensible artefact, and `dupes`, `variants` and `align` all read it -
but the tag-verification cluster was never what it was costing. Every number
in § 14n, § 14p, § 14r and § 14x can be read as written.

**And the feature nobody had built beat every one that was.** `neighbour`
alone (0.7526) outranks the entire six-feature ensemble it was added to
(0.7262), and its coefficient (+1.379) is the largest in the refitted model by
3.6x. TODO entry 26 predicted "+0.010 is what the last feature was worth"; the
answer is **+0.0776 with non-overlapping CIs**, which is 3.7 CI half-widths.

Why it wins where `family` does not: `family` is the better scorer on the rows
it sees (0.7695) and sees **45.5%** of them - a recolour family is a rare thing
to have - while `neighbour` speaks on 84.3% and needs nothing but a vector.
`design()`'s silence column is what lets the fit use both, and `family?` keeps
a large negative weight in the refitted model, so the two are complements, not
substitutes.

It is also the first scorer here independent of *both* the tagger and the text
tower. `family` asks a near-identical image's tagger row, which measures the
tagger's consistency as much as the tag's truth (verify.py says so); a
neighbour at cosine 0.3-0.8 is a different artwork by a different artist, so a
tag two of them share is evidence about the subject rather than about wd's
priors.

**Repro** — `taskset -c 8-19 env -u PYTHONPATH PAD_DEVICE=cpu
OMP_NUM_THREADS=12 .venv/bin/python -m pad verify --ensemble --set tags -n 1000
--seed 0` is the **with** row (`neighbour` is in `verify.FEATURES` now, so this
is what `--ensemble` fits); the **without** row is the same command at § 14x's
commit, before it was. Swap `--ensemble` for
`cosine,family,neighbour,agree:florence2,freq` for the first table. `neighbors.matrix` used to be pinned to `"cuda"`,
which is why this could not be run beside a pipeline until today; it goes
through `dupes.vectors` now and honours `PAD_DEVICE` like everything else.

## 14aa. The conditional unload is worth 3.5s a chunk, not 8 (2026-09-05)

TODO entry 20 replaced `attrs`' end-of-chunk `unload()` with a conditional one
(`pipeline._evict_llm`) and estimated the ceiling at ~3% of the stage, from an
~8s reload against a 4.1-minute chunk. Measured, with the pipeline stopped and
`attrs` run directly on its own pending rows - the scheduler will not reach
`attrs` for hours while `artist-focus` has 370k rows and is cheaper, and the
unload only ever lived in `attrs.run`:

| | s/chunk of 64 | model loads |
|---|---|---|
| `unload_after=True` | 58.2 | 0 |
| `unload_after=False` | 61.9 | 6 |
| **paired difference** | **3.54s [3.03, 4.05]** | 1 per unload |

**1.50% of a 256-row chunk [1.29, 1.72]**, so over the 511,713 rows `attrs`
still owes it is **about 2 hours of the 5.4 days**. Half the estimate, and the
estimate was the reload time: llama-swap brings the 9GB back in 3.5s, not 8.
The change stays - it is free and already deployed - but it is not a lever.

**Read the load column before the timing column.** The reload is paid by the
chunk *after* the unload, not by the one that issued it, so an interleaved
A/B/A/B attributes it to the wrong arm and the paired difference comes out
**negative** (-3.54s, the same number with the sign flipped). The first pass ran
the arms back to back, which attributes it correctly, and got +4.0s - but with
four chunks an arm that was +-4.4, a difference inside its own spread and
confounded with a cold first chunk. Both readings are the same measurement; the
loads-per-chunk count is what says which arm is which, and it is unambiguous.

**Count loads from a byte offset, not with `grep -c`.**
`/home/juli/Projects/locag/logs/llama-server.log` rotates, and the first pass
reported **-13** loads across an arm because of it.

**Repro** (~13 minutes of card, and it writes real `attrs` rows):

```bash
systemctl --user stop pad-pipeline.scope
./gpu-job.sh entry20b env PYTHONPATH=$PWD .venv/bin/python probes/entry20b.py
```


## 14ab. The attribute key, blind-scored: what a model has to beat, and what it does not (2026-09-06)

Two questions at once, on the 99 images `/label?q=attrs` had collected by
2026-09-06. First, is the key any good - which is asked by having a *second*
answerer do the same task blind and comparing. Second, is any of the four
attributes reachable by something cheaper than a person.

### The blind trial

Twenty labelled images, rendered from `clean_path` and viewed with no access to
the human answers, four attributes committed in writing before the reveal.

| attribute | agree | |
|---|---|---|
| `edges` | 19/20 | |
| `dither` | 18/20 | |
| `outline` | 15/20 | |
| `viewpoint` | **9/20** | |
| **all cells** | **61/80 (76%)** | |
| all cells, excluding the six contact sheets | **48/56 (86%)** | |

**The whole gap is one behaviour: the model answerer used `unclear` zero times
and the human used it eight, seven of them on the six contact sheets.** A grid
of thirty different drawings has no viewpoint, and answering "the dominant
sprite's" is a wrong answer dressed as a confident one. This is the same
failure `attrs` had at 98% "not applicable" (§ 12d) with the sign flipped: a
forced answer is poisoned whether the escape hatch is missing or merely unused.

The two systematic errors, both worth writing into the question text: a clock
and a fishbowl drawn straight on were called `side view` and are `flat / no
projection`; and `122600`'s outline and `130368`'s stipple were read as shading
and as clean fill. Nothing here is a disagreement about what the picture shows.

### The key's own shape, and what a probe gets off it

| attribute | n (excl. `unclear`) | majority | SigLIP2 probe, k-fold CV |
|---|---|---|---|
| `viewpoint` (4 classes) | 63 | 0.651 | 0.651 [0.520, 0.767] |
| `outline` | 85 | 0.553 | **0.682** [0.572, 0.779] |
| `dither` | 85 | 0.894 | 0.894 [0.808, 0.950] |
| `edges` | 80 | 0.850 | 0.850 [0.753, 0.920] |

Logistic regression on the stored `emb_image` vectors, L2-normalised, stratified
folds, no held-out tuning. **Nothing is established.** `outline` is the only
attribute where the probe beats its baseline at all (+0.129) and its CI still
contains the baseline. `dither` and `edges` reproduce the majority class exactly
- with 9 and 12 minority examples the probe learns "always say no", which is the
correct thing for it to learn and tells us nothing about the vectors.

To resolve `outline` at the effect it is showing, 0.553 -> 0.682 at 95%/80%:
**~120 non-`unclear` labels**, so about 35 more than exist. `dither` does not
need more rows, it needs *positives*: 9 of them puts any recall CI at roughly
+-30pp regardless of instrument.

### `unclear` is a deck problem, not a labelling problem

Unclear rate by drawn-size band (`facets.SIZES`):

```
viewpoint  icon 1/7  tiny 2/20  small 1/8  medium 4/7  large 3/10  scene 18/42
edges      icon 0/7  tiny 0/19  small 1/8  medium 0/7  large 0/11  scene 12/41
outline    icon 0/7  tiny 0/18  small 0/8  medium 0/7  large 1/11  scene  6/41
dither     icon 0/7  tiny 0/18  small 1/8  medium 0/7  large 0/10  scene  4/40
```

Below 256 drawn pixels the questions have answers. Two separate causes above it,
and each has its own fix:

**Contact sheets, and `images.sheet` says they are not sheets.** `label_queue`'s
attrs branch already excluded `coalesce(i.sheet, 0) > 0`, and `sheet` is **0**
for every one of the 151 `pixelgpt-contactsheet` rows and for `hf:lpc-4view`'s
turnarounds. Between them they are **9 of the 29 `unclear` viewpoints**. The
splitter looked at a 5x6 grid of captioned sprites and called it a single
image - see entry 31. The deck excludes the two sources by name in the
meantime, which is exact and costs nothing.

**Photographs and 3D renders.** `stats.notpix < 0` (the bottom 90% of the score)
takes `edges` from **14% -> 5% unclear for 18% of the rows**, and is now in the
attrs queue. It does almost nothing for `viewpoint` (31% -> 25%), because
viewpoint's unclear is the sheets.

### "anti-aliased" is not "not pixel art"

The intuition is reasonable and the data says no. Of the 12 anti-aliased
answers, `2103029` is **16x16 with 13 colours** and deliberately anti-aliased on
the round silhouette; `112628` is 64x64 native at 20 colours. Of the 25 images
carrying both an `edges` answer and an `is_pixel_art` verdict, **all 25 are
`ok = 1` and 4 of them are anti-aliased**. Selective anti-aliasing inside real
pixel art is a technique, not a category error.

What was true is that the question was being *asked of photographs*: 5 of the 12
are above 20k true colours, where "anti-aliased" is trivially yes.
`stats.notpix` separates the two classes at **AUC 0.754 [0.587, 0.921]**, which
is the tell that the deck's population was wrong, not that the attribute is
redundant.

**All 93 `edges` answers were retired to `attr = 'edges@v1'`** - renamed, not
deleted, one `UPDATE` to reverse - because they were collected before the gate
and before the question said what it meant. The question now reads "hard, or
softened **with in-between tones**". For the re-ask to happen at all,
`label_queue`'s "answered" count had to be restricted to `facets.ask_sql()`:
a retired attribute's rows would otherwise hold 93 images out of the deck for
good.

### Dithering, deterministically: 2x2 wins and nothing else came close

Scored on the 85 non-`unclear` `dither` answers (9 positives), AUC by
Hanley-McNeil:

| feature | AUC |
|---|---|
| `checker` - 2x2 window, `a==d and b==c and a!=b`, two colours within \|dRGB\|_1 <= 120 | **0.785 +-0.183** |
| `checker` over lattice steps 1-4 (max) | 0.777 +-0.185 |
| `quarter` - 2x2 windows that are 3-of-one-colour and 1 near other (25%/75% Bayer ramp tones) | 0.746 +-0.192 |
| `specks` - pixel differing from all four neighbours and close to all four | 0.712 +-0.198 |
| autocorrelation of the 3x3 high-pass residual, lags 1-8, four directions | 0.573 +-0.205 |
| peak-to-median of the high-frequency power spectrum | **0.404 +-0.186** |

**The frequency-domain features are worse than chance and it is not a bug.**
Checked: only 10 of 85 images are under 32px and none of them are positives, and
rebuilding the spectrum on the whole image resized to 128x128 instead of a
central crop gives 0.390. The reason is structural - **pixel art is already
periodic**. Tiles, regular grids and repeated hard-edged shapes all put sharp
peaks in the spectrum, so peakiness does not separate. What makes the
pixel-domain test work is the constraint that the two alternating colours be
*close*, and a power spectrum has thrown colour away before it starts. "Try more
scales" was the wrong axis; the colour predicate is the detector.

**`clean_path` is already at the native grid.** Dividing by `pixel_scale` a
second time drops `checker` from 0.785 to **0.632** - `130375` is 1200x1200 with
`pixel_scale` 12 and its `clean_path` file is 100x100. Every pass that thinks in
drawn pixels has this trap in it.

**Dithering here is two footprints, not one.** `351173` is a sword shaded with
scattered isolated greys and scores exactly **0.0000** on the checkerboard test;
`specks` is what sees it, and `specks` is 0.86 on photographs, so it is only
usable behind the notpix gate.

**The bound is the result.** At 9 positives every CI half-width is +-0.19: 0.75
and 0.79 are indistinguishable on this key. Further feature work is
*unmeasurable*, not merely unpromising - the next move on dithering is more
dither labels.

**Rate: 116 img/s** over `clean_path` with `util.tmap`, on a 3,000-image random
draw - **2.02h for 845,414 rows, CPU only, no card.** Of the top 24 by
`checker`, six were cropped and zoomed: five are unambiguous dithering
(a grass checkerboard, a cloud, a pastel ramp, a face, a fish) and the sixth
crop landed on a black region. Against a 10% base rate that is the enrichment
the sampling problem needs - but a dither-ordered sub-deck is a **biased
stratum** and its labels measure recall, not prevalence, so they must pool
separately from the § 2c draw, exactly as `notpix` mode already does.

### Two answers that are not a disagreement

A fishbowl drawn straight on is flat *and* a side elevation and there is no fact
that decides between them, so scoring an instrument strictly against one of them
measures the coin flip. `facets.ALIKE` names the pairs - `flat / no projection`
~ `side view`, `three-quarter` ~ `isometric`, `outlined` ~ `partial` - and every
scorer reports strict and lenient. `unclear` is deliberately alike to nothing:
"I cannot tell" and "it is flat" is a real disagreement, and collapsing it would
hide the one behaviour the blind trial found.

**Repro** (needs the card; `probes/qwenattrs.py` scores the VLM arm):

```bash
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/qwenattrs.py /tmp/qwen.json
```

`facets.ASKED["viewpoint"]` gained **`perspective`** in the same edit - the value
photographs, 3D renders and vanishing-point scenes had nowhere to go, which is
most of the `unclear` that is not a sheet - and the question now carries
"(front-on with no depth is flat)", which is the boundary the blind trial
actually missed.

## 14ac. qwen3-vl cannot answer the attribute questions: three columns, none above baseline (2026-09-06)

Entry 30's whole hope was that the VLM already on the card could label the
corpus and make the answer key a formality. It cannot. All 96 labelled images,
one request each carrying all three live questions with `RULES` disambiguations
and a JSON-schema enum, temperature 0, thinking off:

| attr | n | majority | qwen lenient | 95% CI | n (human decided) | majority | qwen lenient | 95% CI |
|---|---|---|---|---|---|---|---|---|
| viewpoint | 94 | 0.436 | 0.532 | [0.426, 0.636] | 65 | 0.631 | **0.754** | [0.631, 0.852] |
| outline    | 92 | 0.511 | 0.554 | [0.447, 0.658] | 85 | 0.553 | 0.600 | [0.488, 0.705] |
| dither     | 90 | 0.844 | 0.844 | [0.753, 0.912] | 85 | 0.894 | 0.894 | [0.808, 0.950] |

Every confidence interval contains its own majority baseline - `viewpoint`'s
lower bound *is* the baseline, to three decimals. Scoring is lenient
(`facets.agree`, so flat/side-view and three-quarter/isometric do not count
against it); strict is lower everywhere.

**`dither` is the clean kill: the model answered "no dithering" 90 times out of
90.** Not "mostly" - the answer distribution has one entry. It scores exactly
the majority rate because it *is* the majority classifier, and it misses all 9
dithered images. The 2x2 checker of § 14ab is AUC 0.785 on the same 90 rows,
which is not much, but it is not zero, and a constant is.

The other two are the same failure wearing a distribution. `viewpoint` is
"flat / no projection" 74 times in 94 (the human says it 41 times); `outline`
is "no outline" 66 in 92 against the human's 38, on a column the human splits
almost evenly. The apparent 0.754 on decided viewpoints is what answering
"flat" into a 63%-flat subset buys.

**And it never declines: 1 `unclear` in 94, 0 in 92, 0 in 90, against the
human's 29 / 7 / 5.** That is the same behaviour the blind trial found in
Claude and worse - and it is not a prompt bug: the prompt names `unclear`, the
schema lists it, and there is a paragraph telling the model to use it for a
contact sheet or a too-small subject. A forced answer is what a model does when
it has nothing, which is `attrs`' original 98%-"not applicable" over again
(§ 14ab). The 29 images the human could not settle are exactly the ones a
labelling pass most needs to hear "unclear" about.

Throughput is moot at this accuracy but was measured anyway: **96 images in
30.3s = 190 img/min at `PARALLEL = 6`**, so a corpus pass is 74h. That is the
rate to beat if a later model version passes the accuracy gate - and it is a
gate cleared for 30 seconds of card, before any column, migration or pass was
booked.

**What this does not rule out.** One request carried all three questions; per
question would be 3x the cost and might separate them. Bigger images (`LLM_MAX_PX`
is 768, and pixel art is upscaled with NEAREST into it) and few-shot examples
from the key are both untried. None of them are worth doing before the key is
bigger: at n=90 an improvement has to be ~15 points to clear the CI, and
nothing here is close enough to make that plausible.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/qwenattrs.py /tmp/qwen.json
```

## 14ad. The probe ladder on 110 labelled images: `outline` is real, the other three are not (2026-09-06)

§ 14ab ran the probe on 85 rows and could only say "`outline` is the one that
moves". 25 more images later it resolves, and two of the four columns are now
answered in the other direction as well.

Two things changed in how it is scored, and both matter more than the extra
rows:

* **Folds are grouped by `images.variant_id`.** A recolour of a training image
  landing in the test fold is a memorised answer, not a prediction, and this
  corpus is full of them (§ 13). `outline` came out *higher* under grouping
  (0.696 -> 0.717), so the earlier number was not inflated by leakage - but that
  was luck, not method, and nothing below is ungrouped.
* **Features are standardised.** `dith2.peak` is in the thousands and a
  normalised SigLIP2 vector is not, so one un-scaled column owned the whole L2
  penalty: the 4-feature dither probe scored AUC 0.390 before the scaler and
  0.683 after, on identical inputs.

| attribute | n (excl. `unclear`) | majority | SigLIP2 probe | McNemar vs majority | AUC |
|---|---|---|---|---|---|
| `outline` | 92 | 0.543 | **0.717** [0.614, 0.806] | 29/13, **p=0.020** | **0.789** |
| `viewpoint` (5 classes) | 69 | 0.638 | 0.710 [0.588, 0.813] | 6/1, p=0.125 | - |
| `edges` | 51 | 0.745 | 0.725 [0.583, 0.841] | 1/2, p=1.000 | 0.482 |
| `dither` | 92 | 0.902 | 0.902 [0.822, 0.954] | - | 0.455 |

**McNemar is the test, not the overlapping CIs.** The probe and the majority
classifier are scored on the same rows, so their unpaired intervals overlap by
construction - § 14ab read that overlap as "nothing is established" and for
`outline` that was the wrong reading. The paired count is 29 rows the probe gets
right and majority gets wrong against 13 the other way.

**The learning curve says `outline` is finished, not starving.** Same CV at
growing n, 20 subsamples each:

| n | `outline` | `viewpoint` | `edges` |
|---|---|---|---|
| 30 | 0.692 +-0.091 | 0.625 +-0.072 | 0.710 +-0.076 |
| 45 | 0.689 +-0.082 | 0.678 +-0.048 | 0.722 +-0.035 |
| 60 | 0.707 +-0.040 | 0.667 +-0.039 | - |
| 75 | 0.698 +-0.034 | - | - |
| all | 0.717 | 0.690 | 0.725 |

Flat from n=30. **§ 14ab's "~120 labels to resolve `outline`" was answered by 92
and the extra ones would not have bought accuracy** - they bought the *test*,
not the classifier. A linear probe on frozen SigLIP2 tops out near 0.72 here;
past that the representation is the limit, not the key, and the next lever is a
different feature (`emb_naflex`, the entry-1 fine-tune) rather than more cards.

**`edges` and `dither` are not weakly sighted, they are blind.** Both SigLIP2
AUCs are *below* 0.5 on their minority class (0.482, 0.455) - the semantic
embedding does not encode "did the artist anti-alias" or "is this dithered" at
all, which is unsurprising: it was trained to be invariant to exactly that. For
`dither` the deterministic features remain the only signal and § 14ab's ranking
holds on the larger key (`checker_ms` AUC 0.772, `quarter` 0.754, `specks`
0.701, `peak` 0.408 - `peak` is worse than a coin and its FFT idea is dead).

**wd-tagger tags are worth nothing here.** A one-hot over every tag on >=3 of
the labelled images (39 features for `outline`) scores 0.554 against a 0.543
baseline, McNemar 23/22. Ungrouped it looked like 0.652 - the entire apparent
signal was variant leakage, which is the cleanest demonstration of why the
grouping went in. Rung two of the ladder is retired.

**What `dither` needs is positives, not rows.** 9 of 92 at a ~10% base rate
means 300 more random cards buys ~30, and the recall CI stays +-20pp. The deck
is uniform-random by construction; ranking a sample by `checker_ms` and labelling
the top of that list is the same labour spent where the positives are. That is a
biased sample and cannot produce a base rate - it can produce a *threshold*,
which is what entry 32 actually wants.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/probe.py
```

## 14ae. Four backbones, one ceiling: `outline` is 0.72-0.75 whatever the vectors are (2026-09-06)

§ 14ad left one question open - is 0.717 the key's limit or SigLIP2's? - and it
is answerable without a card and without a label. All four registered image
models scored on the same 92 rows, same grouped folds, same probe. **The
pipeline held the GPU at 92% throughout**; `PAD_DEVICE=cpu` on cores 8-19 did
110 images per model in 4-8 minutes.

`outline`, n=92, majority 0.543:

| features | acc | McNemar vs majority | AUC |
|---|---|---|---|
| `naflex` (stored) | **0.750** [0.649, 0.834] | 30/11, p=0.004 | 0.757 |
| `siglip2` (stored) | 0.717 [0.614, 0.806] | 29/13, p=0.020 | 0.789 |
| `pixel` (entry 1's merge) | 0.717 [0.614, 0.806] | 29/13, p=0.020 | 0.788 |
| `dinov3` | 0.707 [0.602, 0.797] | 28/13, p=0.028 | 0.766 |
| `dinov2` | 0.620 [0.512, 0.719] | 24/17, p=0.349 | 0.635 |

**Paired, none of the top four separates from another.** naflex vs siglip2
differ on 13 of 92 rows, McNemar 5/8 p=0.581; naflex vs dinov3, 22 rows, 9/13
p=0.523; siglip2 vs dinov3, 23 rows, 11/12 p=1.000. Only dinov2 is beaten, and
only by naflex (9/21, p=0.043). Three architectures, two pretraining objectives
and 384px-square against native-aspect all land in the same three points, so
**~0.75 is the ceiling of a linear probe on a frozen backbone here, not a
property of SigLIP2**. Take `naflex`: it is top of the table, it is already
stored for the whole corpus, and it costs nothing to switch to.

**`pixel` is identical to `siglip2` by construction and this was a wasted 7
minutes.** cos(siglip2, pixel) is **p50 0.9999, min 0.9995** over the 92
images, and the two probes agree on every single row. `pad finetune` ran with
`freeze_image`, for the reason the comment at `finetune.py:329` gives - the
image tower was the whole of the tag regression - so entry 1 adapted the *text*
tower and `emb_image` is deliberately untouched. **An image-side probe can never
see an entry-1 improvement.** The check is one cosine, and it should be run
before any future "does the fine-tune help X" question that reads image vectors.

**`dither` and `edges` are blind on all four.** dither AUC 0.420-0.462 and edges
0.330-0.589, every one of them straddling or below chance. That is no longer one
model failing: four backbones, including two self-supervised ones with no
language objective to be invariant *for*, cannot see anti-aliasing or dithering
in a pooled global vector. The deterministic `checker_ms` (AUC 0.772) beats all
of them on `dither` by a wide margin, and it is 4 numbers of numpy.

Repro:

```bash
taskset -c 8-19 env PYTHONPATH=$PWD PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
  .venv/bin/python probes/probe.py naflex siglip2 dinov3 dinov2
env PYTHONPATH=$PWD .venv/bin/python probes/probe_cmp.py outline naflex siglip2 dinov3
```

## 14af. Accuracy was the wrong yardstick: the probes ship as abstaining columns (2026-09-06)

§ 14ad and § 14ae both scored a probe the way a benchmark does - one number, all
rows, forced answer - and concluded `outline` tops out at 0.72-0.75 and
`viewpoint` is undecided. **Both conclusions were an artefact of the yardstick.**
`facets.py`'s own docstring says the consumer is "generator conditioning first,
search second", and a conditioning token has an option a benchmark does not
score: **leave it off**. The alternative to a wrong `outline` token is no
`outline` token, not a coin flip, so what decides whether a column ships is
precision at a coverage - and neither is readable off an accuracy.

**First, the fits were unregularised in disguise.** Every number in § 14ad and
§ 14ae used sklearn's default `C=1.0` at d=1152 against n=92, and nobody checked
it. Sweeping C:

| C | `outline`/naflex acc | top-50% precision | mean confidence |
|---|---|---|---|
| 0.003 | 0.717 | 0.804 | 0.692 |
| 0.03 | **0.772** | 0.826 | 0.805 |
| 0.3 | 0.761 | 0.761 | 0.868 |
| 1.0 (what was reported) | 0.750 | 0.761 | 0.887 |

The accuracy moves 2 points, which is nothing. **The calibration moves the
result**: at `C=1.0` the probe's mean confidence is 0.887 and its top-50%
precision equals its accuracy - the confidence carries no information, so
abstention buys nothing, and a first pass at precision-vs-coverage came back
flat at ~0.75 from 100% coverage down to 20%. Regularised, confidence starts
ranking. **An over-confident probe looks exactly like a probe with no headroom.**

**Nested, so the C is not chosen on the folds it is reported on** (inner
GridSearchCV on the training folds only, outer grouped 5-fold, n=92/69):

| attribute / features | acc (cov 1.00) | prec @ cov 0.75 | prec @ cov 0.50 | rows at 0.50 |
|---|---|---|---|---|
| `outline` / siglip2 | 0.707 | 0.797 [0.683, 0.884] | **0.891 [0.764, 0.964]** | 422,662 |
| `outline` / naflex | 0.728 | 0.783 [0.667, 0.873] | 0.804 [0.661, 0.906] | 422,662 |
| `viewpoint` / naflex | 0.696 | **0.808 [0.675, 0.904]** | 0.824 [0.655, 0.932] | 416,536 |
| `viewpoint` / siglip2 | 0.696 | 0.769 [0.632, 0.875] | 0.853 [0.689, 0.950] | 416,536 |

**`viewpoint` is the reversal.** At full coverage it is 0.696 against a 0.638
majority, McNemar 5/1 **p=0.219** - the number that had it filed as "undecided,
needs double the labels". At three-quarter coverage it is **0.808 precise**, and
its 25% band is 0.941. It was never undecided; it was being asked to answer 30%
of rows it should decline, which is the same failure the human answerer avoids
by pressing `unclear` and qwen3-vl never did (§ 14ac).

**The bar is inter-annotator agreement, not 1.0.** § 14ab's blind trial is the
only measurement of what the key itself is worth: two answerers agreed on
**76% of cells pooled, 86% off the contact sheets**. A probe cannot be asked to
beat its own labels, so 0.86 is the ceiling and `outline`/siglip2 at 0.891 on
422k rows is *at* it, inside CI. The per-attribute blind splits (`outline`
15/20, `viewpoint` 9/20) are n=20 and +-0.19, so the pooled figure is the one to
quote.

**What this does not establish.** The coverage thresholds are read off 92 and 69
rows, so the 0.50-coverage precision CIs are 20 points wide and the operating
point is a shape, not a setting; and a threshold picked on the key is a threshold
fitted on 92 images, which has to be re-measured on the corpus's own confidence
distribution before a pass writes 422k rows. The finding is that the headroom
exists, not where exactly to cut.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/probe_c.py outline naflex siglip2
env PYTHONPATH=$PWD .venv/bin/python probes/probe_nested.py outline viewpoint
```

## 14ag. Entry 31 was two different bugs, and neither was the detector's threshold (2026-09-06)

The entry read "the splitter looked at a 5x6 grid of captioned sprites and said
'not a sheet'... an hour to see why, unknown to fix". Both halves of it were
misdiagnosed, in opposite directions.

**`pixelgpt-contactsheet` is not artwork.** The 151 rows' `path` is
`PixelGPT-24x24-20K-Free-v1.0/contact_sheets/categories/*.png` - the *vendor's
own index pages* over the 19,966 `pixelgpt` sprites this corpus already holds
individually. Four captions read off the first sheet's cells ("leopard frog
jumping", "frog with fly on ton", "spotted frog", "newt tail blob") each match
exactly one `source='pixelgpt'` row. Splitting them would have manufactured
duplicates of rows we have; the entry's "make `sheet` mean what it says" would
have kept 151 index pages in every embedding table and every pending set.
**Retired** through `ingest.retire` (reason: "vendor contact sheet: index page
over pixelgpt sprites already ingested individually"), so the files stay on disk
and `pad restore` reverses it. The 27 attribute answers on them survive as
orphans - `attributes` is not in retire's delete list, by the same rule that
exempts `verdicts` and `gt-%` captions.

**`hf:lpc-4view` is a detector that is 3.4% consistent on a uniform source.**
1,731 rows detected as `sheet=4`; **48,038 identically-shaped rows missed**. Not
a borderline call - the source is uniform to the pixel:

* every row is 128x128, and the 1,731 that *were* cut all cut on the same 2x2
  grid into 64x64 cells (`cell` is `[0,0] [0,1] [1,0] [1,1]`, 1,690-1,715 of
  each);
* 300 sampled missed rows: **0 with an empty quadrant**, per-quadrant mean ink
  0.215-0.265, minimum coverage over all 1,200 quadrants 0.181;
* 24 sampled visually are all one character in four views.

This is `detect_sheet`'s documented blind spot, not a tuning error - the four
views are packed edge to edge and **a packed sheet has no gutters to find**. The
seam detector that would find them was tried and removed for good reason (16
ordinary artworks flagged to win 10 real sheets). So the fix is not in the
detector at all: `groups.SOURCE_GRIDS` is one dict entry saying this source is
2x2 by construction, checked before any geometry runs. Exact where a threshold
change would have been a corpus-wide risk.

**What the split costs, measured before it was booked.** 48,032 sheets x 4 =
~192,000 new 64x64 rows. The split pass itself is **~30 minutes of CPU** (20
sheets cut in 0.6s of work). Downstream, at the rates already on this file:
embed-image + embed-naflex 2 x 192k / 61.5 img/s = **1.7h**, florence2 +
wd-tagger at ~55 img/s **~2h**, `attrs` at the pipeline's observed 137 rows/min
**23.4h** - which is +43% on the current 54h `attrs` backlog and the whole of
the cost. `caption-joycaption` inherits 192k more of an 844k backlog it has not
started (9 of the 6,807 existing lpc cells have one). **~27h of card, ~87% of it
`attrs`.** One thing that could cut it and is not yet known: `attrs` runs once
per variant family, and four views of one character may cluster into one family.

Repro:

```bash
env -u PYTHONPATH .venv/bin/python -m pad split --redo \
  --where "source='hf:lpc-4view' AND coalesce(sheet,-9) <> 4"
```

## 14ah. The 45-hour qwen3-vl backfill, argued and killed on a 6-minute ablation (2026-09-06)

TODO entry 24 has carried this line for two days: "the remaining 497,317 images
are 45 hours of card, which is the largest unbooked GPU number on this file and
the one nobody has argued for or against". Here is the argument.

**First, a coverage split nobody had looked at.** Of the 68,452 `merged`
captions `attrs` has written, **66,100 - 96.6% - had no `qwen3-vl` caption to
merge**. Of the 866 `gt-opus` ruler subjects, **846 do**. So § 12b's "+0.111
[+0.065, +0.155] for the merge on tier-0 rows" was measured on a population that
is the exact complement of the one the stage is running on, and the direction of
that mismatch is unknown until it is asked. Only 7 ruler images lack a qwen3-vl
caption *and* have a merge, so the question cannot be answered by subsetting the
ruler - it has to be answered by ablation.

**`PAD_ATTRS_SKIP` drops a captioner from the merge**, which makes the ablation
two lines in `build_prompt` and a `pad bench caption merged` run per arm. Both
arms over the same 400 ruler images, `blind=True`, paired per image:

| metric | n | with `qwen3-vl` | without | McNemar | 95% CI on the difference |
|---|---|---|---|---|---|
| subj | 372 | 0.527 | **0.535** | 28/31, p=0.795 | **[-0.050, +0.035]** |
| subj@12 | 372 | 0.460 | **0.489** | 25/36, p=0.200 | **[-0.070, +0.014]** |

**The source is worth nothing to the merge, and that is bounded, not shrugged.**
The point estimate is *negative* on both metrics - the merge is slightly better
without qwen3-vl - and the interval excludes any gain above **+0.035 subj** and
**+0.014 subj@12**. Against entry 0's recaption, which moved the same metric
+0.085 to +0.160 on five slices (§ 14t), the *most* this 45-hour pass could buy
the merge is a quarter of the smallest of those, and the best guess is zero.
Cost of finding out: **6 minutes of card**, two arms of 400 rows, on a question
that had been sitting at 45 hours.

**What it does not kill.** The merge is the largest consumer of a qwen3-vl
caption but not the only one: entry 24's `agree:qwen3-vl` separates 3.8% of tag
pairs at 0.842 accuracy and that coverage *is* linear in the backfill, and § 12's
tier boundary moves to >=2 only where a third opinion exists. Both are features
of entry 5's ensemble, which the neighbour vote already took to 0.8038 (§ 14z).
Neither is worth 45 hours on its own, and neither was ever the reason the number
was on the file - the merge was.

**The number is also now 62 hours, not 45**, because entry 31's split added
192,128 lpc cells with no caption of any kind (§ 14ag). A pass whose value is
bounded at +0.035 does not get 62 hours while `attrs` has 445,035 rows pending.

Repro:

```bash
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/qwen_ablate.py 400
./run-all.sh
```

## 14ai. `attrs` is 127 rows/min, `viewpoint` is a constant, and entry 8's cut is dead (2026-09-07)

Three questions that were all "waiting for the card back" and none of which
needed it. The pipeline was up throughout; every number here is CPU, SQL, or a
log file.

#### The caption-only prompt is 2.04x, and nobody had read the log

Entry 30 shipped `attrs.FIELDS_CAPTION` on 2026-09-06 and closed with "whether
that is also faster is **unmeasured** - it needs the card back". It did not: the
stage had been running the new prompt for eighty minutes and the chunk lines
answer it. 39 consecutive chunks, median gap **121s for 256 rows**:

| | calls/min | source |
|---|---|---|
| ten-field prompt, `-np 6` | 62.25 | § 14g |
| caption-only prompt, same config | **127** | 39 chunks, 2026-09-07 |

`nvidia-smi` alongside: **100% utilisation, 192.23W of a 200W cap, 11,159MiB of
12GB.** The card is saturated, so this is a ceiling and not a scheduler
artifact - the check CLAUDE.md requires before a rate is a measurement, and the
one that found § 14f's 45%/135W.

**The status page said 85/min and it was not wrong, it was averaged.** That
window had `artist-focus`, `embed-text` and `align` draining 194k-258k rows
each alongside `attrs`; once they hit zero the same counter reads 137/min. A
stage's rate taken while three others share its lane is the *scheduler's*
number, which is § 10c's lesson pointed the other way.

Corpus consequence: 628,222 pending is **3.44 days**, not the 5.4 every entry on
the file was quoting.

#### § 12c re-run: the tier split is unchanged, for a reason that is not stability

Entry 8 is priced on the share of the pending set where the merge is a no-op.
§ 12c measured 58.0% over 484,593 rows; entry 31 has since added 192,128 lpc
cells whose tier nobody had asked. 20 seconds of CPU:

| tier | rows | share |
|---|---|---|
| 0 - merge worth +0.111 [+0.065, +0.155] (§ 12b) | 265,246 | 42.2% |
| >=1 - merge worth +0.023 [-0.034, +0.079] | **362,976** | **57.8%** |

**57.8% against 58.0% is a coincidence and reading it as stability would be
wrong.** The composition moved hard underneath it: `hf:lpc-4view` is 192,513
rows at **21.3% tier >=1**, and `reddit:PixelArt` is 251,747 at **84.7%**. Two
large blocks pulling opposite ways landed on the old number.

At 127 rows/min the cut is **1.98 days of the 3.44**.

#### The probes: one ships, and the other is `medium` again

§ 14af closed by saying its thresholds were fitted on 92 images and "have to be
re-measured on the corpus's own confidence distribution before a pass writes
422k rows". Both of its conclusions changed when they were.

**The corpus is less confident than the key.** Mean confidence 0.710 over
1,037,369 rows; at 60% coverage the corpus threshold is 0.681 where the key said
0.704. A coverage transfers between the two distributions because it is a rank;
a threshold does not, and using the key's would have written a different set.

**`outline`, swept against those confidences:**

| cov | thr | precision on key | 95% CI | rows | answered classes |
|---|---|---|---|---|---|
| 1.00 | 0.500 | 0.764 | [0.662, 0.848] | 1,037,369 | 0.33 / 0.67 |
| 0.75 | 0.614 | 0.821 | [0.708, 0.904] | 778,027 | 0.28 / 0.72 |
| **0.60** | **0.681** | **0.830** | **[0.702, 0.919]** | **622,421** | 0.26 / 0.74 |
| 0.50 | 0.723 | 0.795 | [0.647, 0.902] | 518,685 | 0.24 / 0.76 |
| 0.25 | 0.803 | 0.727 | [0.498, 0.893] | 259,343 | 0.10 / 0.90 |

The maximum is at 0.60 and it falls away on both sides, so this is a peak and
not a corner of a plateau. **It is not § 14af's 0.891 at cov 0.50** - that came
back 0.795 here. The bar is 0.86 (§ 14ab), so `outline` sits *at* it within CI
rather than above it, and the CI is 22 points wide because the key is 89 rows.
Shipped anyway: 622,421 rows in `image_probes`, an absent row where it declines.

**`viewpoint` does not ship, and the reason is not its precision.** Its
precision does climb exactly as § 14af said - 0.662 at full coverage to 0.853 at
half. But the rows abstention keeps are not the confident ones, they are the
**flat** ones:

| cov | precision on key | answered classes on the corpus |
|---|---|---|
| 1.00 | 0.662 | flat 0.92, side view 0.02, three-quarter 0.06 |
| 0.75 | 0.765 | flat 0.99, three-quarter 0.01 |
| 0.60 | 0.829 | **flat 1.00** |
| 0.25 | 0.824 | **flat 1.00** |

At the operating point that makes it look shippable the column states one value
for every row it states anything about. **That is `medium`'s failure exactly**
(99.1% one value, § 12d) and a constant conditions nothing. § 14af could not see
it because it scored precision on 68 key rows and never asked what the corpus
was answered - the same shape as § 14u, where a scorer separated classes by
construction and the pooled number hid it.

So of the four SEEN attributes: `outline` ships marginally, `viewpoint` is a
constant, and `edges` and `dither` are below chance on every backbone (§ 14ad).
**One of four, not two.**

#### Entry 8's last blocker, and it kills the entry

Entry 8 was down to one unmeasured thing: `embed-text` embeds the `merged`
caption, so a skipped row carries a captioner's raw text into `emb_text`. Free
to ask, because `align` already stores cos(image, caption) per source - only
cos(image, merged) was missing, and that is one text forward through
`align.phrase` and `align.MODEL`, so the two cosines differ *only* in the text.

**Two runs were thrown away for the same bug in different clothes**, and it is
the § 12d/§ 14ah failure a third time. `ORDER BY i.id` returned 3,279 rows of
which **100% had `dataset` as their top caption**. Hash-ordered, the sample was
**79% `hf:lpc-4view`**. Both pooled to a confident wrong answer:

| sample | n | merged - top single | reading |
|---|---|---|---|
| by id (all `dataset`-topped) | 3,279 | **+0.0033** [+0.0024, +0.0043] | wrong population |
| hash-ordered (79% lpc) | 4,000 | **-0.0077** [-0.0089, -0.0064] | wrong population |
| `hf:lpc-4view` alone | 3,163 | -0.0135 | the merge *hurts* here |
| **`reddit:PixelArt` alone** | **83** | **+0.0146 [+0.0074, +0.0222]** | the cut's real population |

The pooled sign flips with the mix, and the two blocks pull opposite ways.
`reddit:PixelArt` is **213,253 of the 362,976 rows the cut would take (58.8%)**,
and there the merge *improves* the text vector by +0.0146, wilcoxon p=3e-04,
better on 68.7% of rows. Every non-lpc source agrees in sign: `opengameart`
+0.0300, `itch` +0.0254, `IndieDev` +0.0245, `freepixel` +0.0253.

**On § 14s's scale that is not small.** ±0.005 cos was ruled equivalent there
and stated as a thirteenth of what a *wrong subject* costs, so a wrong subject
is ~0.065 and **+0.0146 is 22% of one.** Entry 8 traded that against 1.98 days
of card on the strength of a subject metric that could not resolve it
(+0.023, CI through zero). The text vector can, and it says the merge is doing
work on the rows the cut was aimed at. **The cut is not taken and entry 8 is
deleted.**

The one block where the measurement backs a skip is `hf:lpc-4view`: 40,955 tier
>=1 rows at -0.0135, which is **0.22 days**. Not worth a predicate.

**The n=83 is the whole population, not a sample of it.** Only 83
`reddit:PixelArt` rows have a merged caption at all, because `attrs` has 251,747
of them still pending - so this number cannot be enlarged without running the
pass the entry wanted to cut. It is a bound taken at the only place it could be
taken, and both it and § 12b point the same way.

Repro:

```bash
grep -h "\[gpu\] attrs" logs/*.log | tail -40      # the rate, and nvidia-smi beside it
env PYTHONPATH=$PWD .venv/bin/python probes/tier_now.py
env PYTHONPATH=$PWD .venv/bin/python probes/probe_sweep.py outline viewpoint
taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=$PWD .venv/bin/python \
    probes/entry8_text.py 3000 reddit:PixelArt
.venv/bin/python -m pad probe --dry
```

## 14aj. Entry 30's outline question is settled; the dither deck was never running (2026-09-07)

263 more `outline`/`dither` answers arrived (177 `outline`, 273 `dither`,
against 89 and 101 at § 14ab). Two results, and one of them is a bug report
against the previous day's work.

**`outline` clears its baseline and the probe is SigLIP2, not tags.** n=158
non-`unclear`, majority 0.544, and the baseline CI needs > 0.624 to be beaten:

| features | d | accuracy | 95% CI | McNemar | AUC |
|---|---|---|---|---|---|
| SigLIP2 | 1152 | **0.791** | [0.719, 0.852] | 52/13 p<0.001 | 0.848 |
| wd-tagger tags | 65 | 0.627 | [0.546, 0.702] | 50/37 p=0.198 | 0.651 |
| both | 1217 | 0.766 | [0.692, 0.829] | 50/15 p<0.001 | 0.844 |

§ 14ab's estimate was right to the label: it said ~120 non-`unclear` answers
would resolve it, and 158 did. Tags stay inside the baseline CI and adding them
to SigLIP2 *costs* 2.5 points, so the answer is one instrument, not two. As a
conditioning token it is better than the accuracy suggests - precision at
coverage 0.50 is **0.899 [0.810, 0.955]** over 518,679 rows, and 0.937 at
coverage 0.40 (413,630 rows), because the alternative to a wrong token is no
token (`probe_cov.py`).

**`dither` did not move, because `/label?q=dither` was serving the plain § 2c
draw.** The score-ordered branch was added *after* `if mode == "attrs" or mode
in facets.ASKED:`, and `dither` is in `facets.ASKED` - so the first branch
swallowed it and the sub-deck code was unreachable. 171 cards went through the
uniform draw and returned 21 positives in 263 answers: **8.2%, the base rate**,
which is exactly the enrichment the sub-deck exists to avoid paying for. One
`and mode != "dither"` fixes it; the deck now opens on scores 1.000, 0.942,
0.939 where it was opening on 0.0195, 0.008, 0.007.

The silver lining is that all 266 existing `dither` answers are the unbiased
draw and pool with everything else. `stats.dither` on them scores **AUC 0.776
[0.642, 0.887]**, consistent with § 14ab's 0.785 on a third the positives.
Accuracy is the wrong ruler at 8% prevalence - the majority baseline is 0.918
and beating its CI needs 0.949 - and no learned probe comes close: SigLIP2 AUC
0.652, tags 0.545, the four hand features 0.703. **The pixel feature is still
the best dither instrument in the store.**

**What it would take.** The AUC half-width is 0.122 at n1=21, so +-0.05 needs
about **125 positives**. The corpus has 55 rows scoring >0.5, 220 >0.3 and
2,757 >0.1 (`clean_path`, non-sheet, `notpix < 0` - the deck's own population),
so the top of the fixed order is a few hundred cards deep and no more: the
detector is an enrichment tool with low recall, not a classifier. Those labels
are a biased stratum and do not pool with the 266 above.

**Still open on the same key:** `viewpoint` 0.721 [0.599, 0.823] against a
0.632 majority needing 0.746 - the closest unresolved one, ~30 answers from
being decided. `edges` is 0.725 against a 0.745 majority at n=51 after the
`edges@v1` retirement, with no signal yet.

## 14ak. `viewpoint` at 238 labels: the n=68 reading was optimism (2026-09-07)

300 `viewpoint` answers now (was 101 at § 14ab, 71 at § 14ad), 243
non-`unclear`. § 14ad said ~30 more would decide it. 170 more arrived and the
estimate went **down**:

| n | features | accuracy | 95% CI | baseline | needs |
|---|---|---|---|---|---|
| 68 | SigLIP2 | 0.721 | [0.599, 0.823] | 0.632 | 0.746 |
| 238 | SigLIP2 | 0.651 | [0.587, 0.712] | 0.592 | 0.655 |
| 238 | tags | 0.609 | [0.544, 0.672] | 0.592 | 0.655 |
| 238 | **both** | **0.676** | [0.613, 0.735] | 0.592 | 0.655 |

SigLIP2 alone now *fails* the threshold it looked close to at n=68 - the small
sample was flattering it by 7 points. Only the combined feature set clears, at
0.676 with McNemar 36/16 p=0.008, and it clears by 0.021. **This is the
opposite of `outline`** (§ 14ad), where tags were inside the baseline CI and
adding them cost 2.5 points; there is no general rule about the two feature
sets, only a per-attribute one.

**What it actually learned is flat-vs-not.** Per class, out of fold:

| class | n | precision | recall |
|---|---|---|---|
| flat / no projection | 141 | 0.77 | 0.90 |
| perspective | 32 | 0.50 | 0.44 |
| three-quarter | 16 | 0.64 | 0.44 |
| top-down | 10 | 0.67 | 0.20 |
| side view | 39 | **0.28** | **0.23** |

`side view` is the failure and it is not a labelling problem: `flat` and `side
view` are a `facets.ALIKE` pair precisely because the boundary is thin, and
scoring leniently confirms the probe is not being cheated of anything -
**0.782 lenient against a 0.756 lenient majority baseline**, a 2.6-point gap
where the strict gap is 8.4. Most of the strict win is `flat` recall.

As a conditioning token it is usable anyway, for `probe_cov.py`'s reason:
precision **0.832 [0.752, 0.894] at coverage 0.50** (518,677 rows), 0.915 at
0.30, 0.979 at 0.20. `unclear` is 57/300 = 19% of answers, the highest of the
four questions.

**Ranking of the four after 2026-09-07's labelling:** `outline` resolved and
strong (0.791, AUC 0.848); `viewpoint` resolved and weak (0.676, and only
combined); `dither` unresolved but with a working instrument that is not a
learned probe (`stats.dither` AUC 0.776); `edges` unresolved with no signal at
n=51.

## 14al. The fixed dither deck priced its own detector, and anti-aliasing has a deterministic footprint (2026-09-07)

The `?q=dither` sub-deck ran for the first time after § 14aj's branch-order fix
and 99 cards came back through it. That is enough to answer three things.

**The fix worked, and the enrichment is 3.7x.** The score-ordered rows are
73/97 dithered against 21/254 on the unbiased draw - **31% against 8.3%** - so
a card in the sub-deck buys a positive nearly four times as often. Split at
2026-09-07 13:50, which is when the fix landed; everything before it is the
plain §2c draw whatever its `?q=`.

**`stats.dither` is precise and nearly blind, and the deck measures that
directly.** The sub-deck walks the ranking from 1.000 downwards, so its answers
*are* precision at threshold, no model and no cross-validation:

| `stats.dither` >= | answered | precision | 95% CI | corpus rows |
|---|---|---|---|---|
| 0.80 | 6 | 1.000 | [1.000, 1.000] | 9 |
| 0.60 | 36 | 0.861 | [0.750, 0.972] | 44 |
| 0.50 | 51 | 0.863 | [0.765, 0.941] | 62 |
| 0.40 | 92 | 0.772 | [0.685, 0.848] | 106 |
| 0.30 | 97 | 0.753 | [0.660, 0.835] | 240 |

The column is computed on all 1,037,350 rows, so those corpus counts are the
whole store. At 8.3% prevalence the corpus holds roughly **86,000** dithered
images and the detector puts **240** of them above 0.30: recall about 0.3%.
That is not a finder, it is a purity instrument - which is exactly what the
sub-deck needs it for and exactly what a `dithered` conditioning token cannot
be built on.

**Training on the enriched rows and scoring on the unbiased ones does not
resolve it either.** Out-of-fold over all 351 non-`unclear` answers, AUC
reported on the 254 unbiased rows alone (21 positives, so every CI is ±0.14):

| features | AUC on the draw | 95% CI | (pooled, for scale) |
|---|---|---|---|
| `stats.dither` alone | 0.663 | [0.534, 0.792] | 0.886 |
| SigLIP2 | **0.702** | [0.560, 0.831] | 0.838 |
| wd-tagger tags | 0.613 | [0.495, 0.720] | 0.716 |
| SigLIP2 + tags | 0.673 | [0.511, 0.810] | 0.851 |
| SigLIP2 + `stats.dither` | 0.701 | [0.563, 0.831] | 0.857 |

The gap between the pooled and the honest column is the whole lesson: 0.886
pooled and 0.663 on the draw is the same classifier measured on a stratum it
was selected into. Quote the draw. `probes/probe_dither.py`.

**Anti-aliasing does have a deterministic footprint, and it is the complement
of dithering.** `edges` had no signal at all from the learned probes (0.725
against a 0.745 majority, § 14ab) and the free columns are weak - `n_colors`
AUC 0.681, `true_colors` 0.583, `edge_density` 0.657, `colorfulness` 0.466.
`probes/aa.py::blend` asks the one question the label asks: is this pixel a
*mixture*, i.e. does its colour sit on the segment between its two opposite
neighbours' colours without equalling either? Dithering fakes the same
intermediate tone out of two pure pixels, so the two footprints are opposites,
not variants.

**AUC 0.796** on the 76 non-`unclear` answers, at 104.5 img/s - 2.8h
corpus-wide, CPU only. Not a tuned number: over a 54-point grid of its four
constants it reads 0.763-0.807, and `off < 15` beats `off < 30` at every one of
the other settings, which is how that constant was picked rather than by the
AUC it produced.

The useful half is the *negative* tail, and asymmetrically so:

| | coverage | precision | 95% CI |
|---|---|---|---|
| `blend <= 0.0033` -> **hard pixels** | 0.30 | **0.957** | [0.781, 0.999] |
| `blend <= 0.0087` -> hard pixels | 0.50 | 0.895 | [0.752, 0.971] |
| `blend >= 0.0351` -> anti-aliased | 0.21 | 0.688 | [0.413, 0.890] |
| `blend >= 0.0715` -> anti-aliased | 0.11 | 0.625 | [0.245, 0.915] |

Zero blend pixels proves there is no anti-aliasing; many blend pixels are also
what a gradient, a soft shadow or a resaved JPEG look like. So it ships as a
`hard pixels` certifier and as the sub-deck order for collecting the
`anti-aliased` minority, the same job `stats.dither` does for `dither` - and on
this key the minority is 26/76 = 34%, so the deck is far less starved than
dither's was.

## 14am. The `aa` stage is ~137 rows/s in the lane, and the label deck got a loupe (2026-09-07)

**The scratch bench was a floor and the burst rate was a lie**, which is the
pair worth writing down. `probes/aa.py` measured 104.5 img/s in a single
process, so § 14al booked 2.8h corpus-wide. Through `util.imap` the stage did
103k rows in its first seven minutes - **~250/s**, which would have been a 70
minute pass - and then settled to **~137/s sustained**, 181k rows in 22
minutes, a **~2.1h** pass. Both readings are real: the head of the corpus by id
is small sprites and the tail is not, so an early rate on an id-ordered stage
measures the image size distribution and not the stage. The bench was the
honest number all along (1.3x, not 2.4x). Quote a single-process bench as a
floor for these stages; never quote the first five minutes of a pass at all.

**The pass finished at 15:50**: `stats.aa` holds **1,037,348** rows, 7 of them
`FAILED` (-1.0) for an undecodable file. The failures are written rather than
skipped, so they leave the pending set and cannot stall the stages below - the
pending count is 0, not 7.

Migration and pass ran with the GPU lane up throughout: `stats.aa` is one
`ALTER TABLE` with no index, so `pad migrate` was seconds of exclusive lock, and
`aa` is CPU work in the lane that is idle while `attrs` holds the card.

**The label deck can now be read on a phone.** Every deterministic instrument
in this file is calibrated against labels typed on a 6-inch screen, and until
today the only way to see a 24px sprite's actual pixels was to open the file in
a new tab and lose the card. The pane already spends the horizontal gesture on
yes/no and the vertical one on the page, so the free gesture is the **long
press**: hold anywhere on the image and a 5x loupe rides above the finger and
tracks it, release and it is gone. No zoom state to undo before the next card,
which is why this rather than pinch-and-pan - the deck's whole cost model is
that a card is one reflex.

It is a CSS `background-image` at `image-rendering: pixelated` on the file the
page has already decoded, so there is no canvas, no second fetch and no
library; the alpha checker is the second background layer. The touch point is
mapped through the image's natural size before it becomes a background offset -
`contain` means the element's box is not the image's box, and skipping that
step puts the loupe on the wrong pixel for every sprite that is not exactly the
pane's aspect. `touch-action` is now `pan-y pinch-zoom`, so the browser's own
pinch stays available as the fallback it costs nothing to keep.

**The browser's own long-press had to go, and only one of three fixes worked
everywhere.** A long press on an image opens the save/share menu, which covers
the loupe the instant it appears. `-webkit-touch-callout: none` handles iOS;
`preventDefault()` on `contextmenu` handles Android Chrome; **Android Firefox
honours neither**, because Gecko's long-tap menu is attached to the image
element itself and fires outside the cancellable event. So `#shot` is a `div`
with a `background-image` rather than an `<img>` - a background carries no such
affordance on any browser - and an off-screen `Image()` keeps the prefetch and
reports the natural size the mapping needs. The other two fixes stay: they cost
nothing and they are the ones that document why the div is a div.

## 14an. The dither deck is exhausted, and the extra labels moved the estimate down (2026-09-07)

**215 deck answers, 187 dithered, and 202 of the 239 corpus rows above 0.30 are
now answered.** The sub-deck walks `stats.dither` downwards, so its answers
*are* precision at threshold, and the interval that read 0.753 on 240 rows
reads:

| `stats.dither` >= | answered | precision | 95% | corpus rows |
|---|---|---|---|---|
| 0.60 | 36 | 0.861 | [0.722, 0.945] | 44 |
| 0.50 | 51 | 0.863 | [0.749, 0.936] | 62 |
| 0.40 | 92 | 0.772 | [0.678, 0.848] | 106 |
| 0.30 | 202 | **0.861** | [0.809, 0.904] | 239 |

The 0.40 row is not a dip in the detector - it is 92 answers against 106 rows
where the two bands above it are near-complete, so the same 41 wrong calls are
divided by a smaller denominator. **Read the >= 0.30 line**: 0.861 [0.809,
0.904] over 239 images. The deck reached down to 0.20 and stopped; below that it
has answered nothing, which is why >= 0.20 and >= 0.10 print the same 187/215.

**More labels made the learned probe *worse*, and that is the honest reading.**
The unbiased § 2c draw is unchanged at 254 rows with 21 positives - every one of
the 118 new answers is in the score-first stratum - so training grew and the
denominator did not:

| feature set | AUC on the unbiased draw | pooled |
|---|---|---|
| `stats.dither` | 0.588 [0.450, 0.724] | 0.883 |
| SigLIP2 | 0.594 [0.435, 0.753] | 0.858 |
| tags | 0.617 [0.488, 0.737] | 0.737 |
| SigLIP2 + tags + `stats.dither` | 0.571 [0.406, 0.722] | 0.898 |

SigLIP2 alone read 0.702 [0.560, 0.831] at 351 answers and reads 0.594 at 469.
Every interval crosses 0.5. The enriched positives pulled the boundary towards
the deck's own stratum, which is what a training set drawn score-first does to
an evaluation that is not - and the pooled 0.86-0.90 column is the artifact,
unchanged, sitting beside it as the control.

**So `dither` is finished as a question and more dither labelling buys nothing.**
The instrument that ships is the deterministic one at its own threshold: 0.861
precision over 239 images. The learned probe is bounded by 21 positives in the
unbiased draw, and only an unbiased deck could move that - 12 answers per
positive at the 8.3% base rate, which is 250 cards for ten more.

## 14ao. `/label?q=tags` exists (2026-09-07)

Entry 29's queue, and it is four small edits rather than a new view: the chips,
the `tag:<t>` verdict rows and the undo path all predate it. The queue is the
same § 2c hash draw as every other deck here, with the subject ruler's
three-caption requirement dropped - that requirement is about captions and the
tags question is not - so its verdicts pool with the 450 that arrived as a side
effect of entry 14's labelling.

**"Has a tag left to judge" is a scalar per row, not a split-and-compare.**
There is no table of tags; the chips have always split wd-tagger's one comma
list. `length(x) - length(replace(x, ',', '')) + 1` over `trim(text, ' ,')`
against the count of `tag:%` verdicts is the whole predicate. The `trim` is
load-bearing: a trailing comma counts one tag more than the client renders
chips for, and such a row is served forever, shows no card, and never leaves -
the immortal-row shape the scheduler rules are about, arriving in a queue.

`label_save` gets the same predicate asked of one row, because the caption-based
`done` is false for every card this deck writes and the 400-id cache would
otherwise never see the list run short.

## 14ap. The `edges` deck ran, and it bought the positive tail and a definition problem (2026-09-07)

**94 new answers, 90 of them positive, and the positive tail is now measured.**
Before this batch every `edges` answer sat below `aa` 0.013 - the corpus median -
so the whole upper half of the instrument was unlabelled. The score-ordered deck
fixed that in one session:

| band | answered | anti-aliased | 95% | corpus rows |
|---|---|---|---|---|
| `aa` >= 0.50 | 19 | 0.947 | [0.779, 0.994] | 39 |
| `aa` >= 0.30 | 94 | **0.957** | [0.902, 0.985] | 538 |
| `aa` <= 0.0033 | 24 | 0.958 *hard* | [0.821, 0.995] | 758,181 above it |
| `aa` <= 0.01 | 40 | 0.850 *hard* | [0.717, 0.935] | |

AUC over all 170 scored answers reads **0.913 [0.855, 0.958]** against 0.796 on
the 76 that existed before. **That is not a corpus AUC and must not be quoted as
one**: 90 of the 94 new rows came from `ORDER BY st.aa DESC`, so the number is
computed on a stratum chosen for the score being tested - the same trap § 14an
documents for `dither`, arriving one deck later.

**The labelled set is bimodal and the corpus is not.** Its deciles run 0.000,
0.001, 0.008, 0.020, 0.072, **0.372**, 0.397, 0.417, 0.443, 0.509: only **24 of
170** answers land between 0.02 and 0.30. The corpus puts **40.6%** of itself
above 0.02 and **0.2%** above 0.20. So both tails are now well measured and the
band that decides what the column means for four hundred thousand images has
two dozen labels. The next cards are worth nothing at the top of the ranking and
a great deal in the middle, and no deck serves the middle - `SCORED` is
`ORDER BY DESC`, full stop.

**The blind test found a definition disagreement, not noise** (16 images, model
labels committed in chat before the key was read). Agreement **11/16 = 0.688
[0.444, 0.869]**, and *all five* disagreements go the same way: the model said
`hard pixels`, the human said `anti-aliased`. Four of the five are the same
picture - **a smooth background gradient or interior shading behind shape
boundaries that step cleanly** (a sunset sky at `aa` 0.369, a curtain at 0.416, a
shaded sphere at 0.545, a gradient backdrop behind a hard-outlined `?` at 0.453).

That is exactly what `aa` measures, so the column and the human label agree *by
construction* on gradient images, and the 0.913 above is partly that agreement.
The two readings of the question are different downstream: "are the shape
boundaries blended" is what a `hard pixels` conditioning token has to mean, and
"does this image contain smooth colour transitions" is what the labels currently
say. The fifth disagreement is a genuine miss in the other direction - `1892177`
at `aa` 0.0050, called `anti-aliased` by the human and `hard` by both the model
and the detector.

**What to do about it is a wording change, not a retune.** The card asks about
`edges`; it does not say that a gradient sky behind a hard-edged cloud is not an
anti-aliased edge. Until it does, the instrument is measured against a label
whose meaning nobody wrote down - the § 14 rule about checking what the label
means before quoting an AUC on it, in its non-circular form.

**Run length splits the blend, and it says the labels are about shading**
(2026-09-07, `probes/aa_split.py`). A boundary between two flat regions puts
one or two blend pixels between them; a gradient puts a long unbroken run of
them. Same predicate as `aa.score`, counted by run instead of by pixel, so it is
the same forward pass. Over the 170 scored `edges` answers:

| feature | AUC |
|---|---|
| `aa` (all blend pixels) | 0.913 [0.857, 0.960] |
| `ramp` (runs >= 3 - gradients, blur) | **0.921** [0.877, 0.960] |
| `iso` (runs <= 2 - classic edge AA) | 0.830 [0.754, 0.897] |
| `iso` as a share of `aa` | **0.311** [0.204, 0.428] |

The last row is the finding: **below chance**, and it is not a broken feature.
It says that the more of an image's blend is *isolated edge* rather than *long
ramp*, the more likely the answer was `hard pixels`. The labels track softness
of rendering, not blending of boundaries - which is what the blind test's five
disagreements said qualitatively, now with a number on it.

It also kills the tempting fix. "Just score the isolated runs and you have the
edge detector" does not hold: heavily anti-aliased and blurred images produce
multi-pixel ramps too (`188775`, a soft grey UFO both raters called
anti-aliased, is `ramp` 0.323 against `iso` 0.059), and a striped texture
produces isolated ones (`253721`, a curtain, is `iso` 0.323). Run length
separates *gradient from step*, which is a real facet, and it is not the same
axis as *edge blended or not*.

## 14aq. A score-ordered deck labels the wrong end, and log bins say by how much (2026-09-07)

`dither` and `edges` were both drawn `ORDER BY score DESC`, which fills the
minority class fast and then labels the same handful of rows forever. Binning
the two columns by log score - both are power laws, so equal-width bins put 92%
of `aa` in one bin and 19 of 20 *equal-mass* quantiles of `dither` below 0.0153
- shows what that bought:

| bin | `edges` corpus | labels | `dither` corpus | labels |
|---|---|---|---|---|
| 0.010-0.018 | 125,159 | 7 | 22,361 | 15 |
| 0.018-0.032 | 231,722 | 11 | 13,512 | 5 |
| 0.032-0.056 | 172,257 | 8 | 8,631 | 6 |
| 0.056-0.10 | 35,361 | 6 | 4,988 | 3 |
| 0.10-0.18 | 16,167 | 4 | 2,210 | **0** |
| 0.18-0.32 | 3,572 | **0** | 716 | 44 |
| 0.32-0.56 | **402** | **87** | **160** | **132** |
| 0.56-1.00 | **16** | **7** | **48** | **40** |

94 of `edges`' 170 labels sit in two bins holding 418 corpus rows between them,
and the 3,572-row bin below them has none. **This corrects § 14an's "more dither
labelling buys nothing"**: that was true of the top-first deck, which has
answered 202 of the 239 rows above 0.30 and has nothing left to serve. It is not
true of the column - the 0.10-0.18 bin is 2,210 unlabelled rows with zero
answers, and it is nearer the threshold than anything already labelled.

`browse.label_queue()` now orders the `SCORED` decks by
`(labels already in this row's bin) + row_number() over (partition by bin)`,
which fills from the sparsest bin and keeps the bins level within one deck. The
`row_number()` half is load-bearing: on the label count alone every empty bin
ties, and the § 2c hash then serves them in proportion to bin size, which is the
unbiased draw again with extra steps. Both decks now return 400 ids spread over
14 bins (`edges` 22-33 per bin, `dither` leaning 40-45 into the sparse
0.018-0.18 band) instead of 400 from the top two. Cost is 2.09s -> 3.03s per
deck build, once per 400 cards.

The labels stay a stratum and still do not pool with the § 2c draw - more so,
not less. They are reconstructible exactly because the score is stored:
precision at a coverage is the per-bin positive rate reweighted by the corpus
histogram above, which is a tighter estimate than the top-first deck could give,
but it is never the raw count.

## 14ar. `edges` is three values now, and 189 answers went back in the deck (2026-09-07)

§ 14ap's finding - `iso` as a share of the blend scores **0.311 [0.204, 0.428]**,
below chance, against the `edges` labels - says the two-value question was
answered as two different questions. The v3 card asks about the boundary and
gives the interior its own answer:

| answer | at a colour boundary | inside a region |
|---|---|---|
| `anti-aliased` | 1-2 in-between tones on the boundary | anything |
| `soft shading only` | a clean 1-pixel step | a long run of tones - gradient, blur |
| `hard pixels` | clean step | flat, or banded in deliberate steps |

Checking the boundary first and only falling through to the interior is what
makes the three exclusive, and the 5x long-press loupe already on the card is
the instrument: count how far the in-between tones run. That count is exactly
what `iso` and `ramp` measure, so the eye and the detector are on the same
quantity.

**The 116 `anti-aliased` answers cannot be re-derived and were parked**, with
the 73 `unclear`, in `edges@v2` (189 rows; nothing is deleted). The reason is a
count, not a preference:

| the 116 `anti-aliased` | rows |
|---|---|
| ramp-only (shading, no edge blend) | 19 |
| iso-only (edge blend, no shading) | 10 |
| **both present** | **71** |
| faint, neither | 16 |

61% contain both phenomena, so no rule recovers which one the labeller meant.
The 54 `hard pixels` are **kept**: v2-hard implies v3-hard, and 47 of the 54
have neither phenomenon at all. 3 carry a ramp above 0.05 and are the known
impurity in that class.

`SCORED` still bins `edges` by `stats.aa`, which is now the *union* of the two
things the card separates. That is right for a draw and wrong for a detector:
scoring v3 means `iso` against `anti-aliased` and `ramp` against
`soft shading only`, and neither is a stored column yet. Ask that question after
the labels exist, not before - `ramp` already reads 0.921 against the mixture.

## 14as. The reweighting cannot be validated yet, because the two strata do not overlap (2026-09-07)

The plan in § 14aq was to check the bin-reweighted stratum estimate against the
254 unbiased § 2c answers before trusting it. Over the 414 `dither` labels with
`dither > 0` (199 unbiased, 19 positive; 215 stratum, 187 positive):

| estimate | corpus prevalence | bins covering |
|---|---|---|
| direct, unbiased 199 | 0.0955 [0.0553, 0.1357] | - |
| reweighted, stratum only | 0.9633 [0.9503, 0.9751] | **0.001 of corpus** |
| reweighted, all labels | 0.0784 [0.0460, 0.1149] | 0.997 |

The last two rows are not a validation, they are the finding. **The top-first
stratum lives entirely in bins 13-15 and those bins are 0.1% of the corpus**:
215 cards bought information about 924 rows. Its reweighted "prevalence" of 0.96
is the correct answer to a question about a thousandth of the store, and the
"all labels" row agrees with the unbiased draw only because the stratum
contributes 0.001 of the weight - it is the unbiased estimate with a rounding
error added, and proves nothing.

The within-bin bias check therefore **cannot be run**: there is no bin holding a
usable sample from both decks. Only bin 13 has any overlap at all, 1 unbiased
row against 43 stratum rows.

What the unbiased 199 do give, on their own, is a calibration curve over 99.6%
of corpus weight - which is more than the pooled AUC ever said:

| bin | 0.0001-.0018 | .0018-.0032 | .0032-.0056 | .0056-.010 | .010-.018 | .018-.032 | .032-.056 | .056-.10 |
|---|---|---|---|---|---|---|---|---|
| positive rate | 0.00-0.07 (n=68) | 0.06 (31) | 0.05 (20) | 0.11 (28) | 0.05 (22) | 0.20 (15) | 0.60 (5) | 0.33 (6) |

Monotone from bin 8 up and flat below it, on 3-31 rows a bin. That is the shape
a threshold is chosen from, and the reason it is not yet usable is n, not bias.

**So the order changes: label before adding the column.** The balanced deck
serves bins 0-13, which is exactly where the unbiased rows are, so ~400 cards
gives every bin from 4 to 12 both a balanced and an unbiased sample and the
overlap check becomes answerable. Nothing else unblocks it.

The provenance column is still needed, and § 14aq sharpened why: the top-first
stratum was identifiable *by score alone*, because bins 13-15 had no other deck
that could reach them. From now `q=attrs` (the § 2c draw) and `q=dither` (the
balanced draw) both produce `dither` answers in every bin, so `a.at < CUT` can
no longer separate them and no constant can. One `TEXT` column on `attributes`,
written by `browse.label_save()` from the card's mode.

## 14at. Balanced cards moved `dither`'s usable threshold by 34x in coverage (2026-09-07)

§ 14as could not run the within-bin check because the two strata were disjoint.
Two sessions on the balanced deck (261 non-`unclear` answers, bins 0-12) fixed
that. Per-bin positive rate, by deck:

| bin (`dither`) | corpus w | unbiased | balanced | top-first |
|---|---|---|---|---|
| .0001-.0018 | 0.086 | 0.00 (n=19) | 0.00 (n=17) | - |
| .0018-.0032 | 0.086 | 0.00 (13) | 0.04 (23) | - |
| .0032-.0056 | 0.084 | 0.07 (14) | 0.05 (21) | - |
| .0056-.010 | 0.084 | 0.00 (22) | 0.00 (12) | - |
| .010-.018 | 0.148 | 0.06 (31) | 0.00 (7) | - |
| .018-.032 | 0.159 | 0.05 (20) | 0.12 (17) | - |
| .032-.056 | 0.185 | 0.11 (28) | 0.11 (9) | - |
| .056-.10 | 0.092 | 0.05 (22) | 0.06 (16) | - |
| .10-.18 | 0.032 | 0.20 (15) | 0.25 (20) | - |
| .18-.32 | 0.019 | 0.60 (5) | 0.52 (29) | - |
| .32-.56 | 0.012 | 0.33 (6) | **0.74 (27)** | - |
| .56-1.0 | 0.007 | 1.00 (3) | 0.80 (30) | - |
| 1.0-1.8 | 0.003 | - | 0.88 (33) | - |
| 1.8-3.2 | 0.001 | 0.00 (1) | - | 1.00 (43) |

(bin labels are the log-spaced edges x10^-2 from bin 4 down; the first four rows
are x10^-4.)

**The check runs and it passes, with a real bound now.** Over the 11 bins with
n>=5 in both - **98.8% of corpus weight** - balanced minus unbiased is
**+0.0122 [-0.0370, +0.0639]** at 564 stratum labels (it read +0.0104 [-0.0454,
+0.0758] at 261, so the point estimate held and the bound kept narrowing). That
is an eighth of the prevalence it estimates (0.0955), and the interval now rules
out any bias above 0.7x that prevalence. It was +0.0452 [-0.0637, +0.1692] over
23.4% of weight two sessions earlier. The two decks are
interchangeable within a bin; the reweighting is sound.

Efficiency: 261 balanced cards cover **0.997** of corpus weight where 215
top-first cards covered **0.001**.

**Precision at coverage** (unbiased + balanced, top-first excluded):

| >= `dither` | corpus rows | precision |
|---|---|---|
| 0.0100 | 52,625 | 0.479 [0.405, 0.555] |
| 0.0178 | 30,264 | 0.654 [0.568, 0.734] |
| 0.0316 | 16,752 | 0.729 [0.643, 0.810] |
| **0.0562** | **8,122** | **0.761 [0.678, 0.838]** |

Against the shipped § 14an number - **0.861 [0.809, 0.904] at >= 0.30, over 239
rows**. This is a **trade, not a free lunch**, and the first reading of it here
was too kind: with 96 balanced cards the estimate was 0.817 [0.710, 0.896] and
the intervals overlapped comfortably; with 261 it is 0.761 and they barely
touch. `>= 0.056` is about **0.10 of precision cheaper for 34x the rows**. Which
one ships depends on what the token is for - a purity filter for a training
subset wants 0.30, a `dithered` facet on 8,122 images wants 0.056 - and the
point is that the choice now exists, where the top-first deck could only ever
offer one end of it.

Not to be over-read: the curve is a plateau from 0.032 up (per-bin 0.74, 0.80,
0.88), so the exact cut inside it is arbitrary. And **nothing at or above 0.10
is estimated here** - bins 13-15 hold exactly one non-top-first label. Bins 14
and 15 are 82.5%/83% enumerated by the old deck, so their rates are near-census
and fine; bin 13 is the top 43 of 716 and is not. The balanced deck reaches bin
13 only *after* the sparser ones, because the draw counts all 44 labels already
there regardless of which deck wrote them - it is 20 of the next 400 cards, and
672 unlabelled rows remain in it. Three sessions on, bin 13 still has **one**
non-top-first label, and it is what makes the `>= 0.10` row of the curve read
0.661 [0.585, 0.736]: bin 13 carries 24% of the weight above that cut on the
strength of that single answer. The number is an artifact of one card, not a
fall in precision above 0.056.

## 14au. A group's labels certify almost nothing; its instrument certifies a lot (2026-09-07)

"Every LPC sprite I have looked at is non-dithered, and probably all of them are
outlined" is a rule with an error rate, and the store can express hundreds of
candidate groups: `source`, reddit `sub`, opengameart `author` and `collection`,
dataset `category` / `family` / `gt_class`, `license`, `format`, `pixel_scale`,
`has_alpha`, palette size, pixel area, aspect, sheet parentage, variant family,
the `attrs` facets (`style`, `medium`, `perspective`, `setting`), the source's
own tags, `image_tags`' object tags, and all 9,544 wd-tagger tags.
`probes/groupprop.py` scores every one of them against the human answer key;
`groupdither.py` and `groupauto.py` are the two follow-ups it forced.

**Three findings, and the first two are corrections.**

**A clean sweep is worth much less than it reads.** One-sided 95% Clopper-Pearson
on k of k:

| 5/5 | 10/10 | 13/13 | 20/20 | 29/29 | 40/40 | 59/59 | 120/120 |
|---|---|---|---|---|---|---|---|
| 0.55 | 0.74 | 0.79 | 0.86 | 0.90 | 0.93 | 0.95 | 0.98 |

`hf:lpc-4view` is 13 of 13 `no dithering` over 199,015 images - certified purity
**0.79**, against a corpus rate of 0.94. The rule is true and it is *worse than
saying "no dithering" everywhere*. Nothing in the store has enough labels in one
group to clear its own base rate except by going the other way: a group is
informative when it is unusually *impure*, and 19 of the 20 sources are not.

**The § 2c attrs deck is round-robin over `source`, so a pooled label rate is
not a corpus rate - it is the unweighted mean over sources.** The three sources
holding 87% of the corpus carry 22 of the 159 `outline` answers, and r/blender's
110 images carry 9. Reweighting each source's own rate by its corpus share:

| attribute | pooled | source-weighted |
|---|---|---|
| `dither` = dithered | 0.083 | **0.059 [0.005, 0.117]** |
| `outline` = outlined | 0.541 | **0.844 [0.760, 0.917]** |
| `viewpoint` = flat | 0.583 | **0.680 [0.594, 0.761]** |

`outline` is the one that matters: the answer key reads as a 54/45 split and the
corpus is more like **6 outlined to 1**. Every prevalence quoted off this deck -
including the 0.08 `dither` base rate used throughout § 14a* - is the source-mean
unless it says otherwise. The draw itself stays round-robin (it is what makes
per-group rates unbiased, and a proportional draw would be a survey of
opengameart); what changes is that a corpus-level number off it must be
reweighted, and that the three big sources are where the next labels are worth
most - 4, 10 and 8 answers is not a stratum.

**The instrument beats the labels by two orders of magnitude.** Every image has
`stats.dither`, and § 14at fitted P(dithered | log-score bin). A group's rate is
then its own bin histogram against those numbers - an estimate over *all* of it,
with the human labels spent on the calibration instead of on the group:

| group | images | est. dithered |
|---|---|---|
| `hf:opengameart` | 390,091 | 0.042 |
| `hf:lpc-4view` | 199,015 | 0.075 |
| `reddit:PixelArt` | 252,000 | 0.107 |
| `reddit:gamedevscreens` | 22,322 | 0.160 |
| palette <= 8 colours | 217,728 | 0.047 |
| palette <= 256 colours | 49,035 | 0.177 |
| author `reddit:PixelArt/v78` | 469 | 0.425 |
| meta tag `liquid` / `goo` | 357 | 0.241 |

The check that licenses this is the last block of `groupdither.py`: predicted
against observed on each source's own unbiased labels. 19 sources, and the two
move together (lpc 0.065 vs 0.000, r/PixelArt 0.072 vs 0.214, pixilart 0.236 vs
0.500, r/AnimatedPixelArt 0.146 vs 0.143) - noisy at n=12-17 apiece, no source
where the calibration is obviously not the corpus one. `outline` has the same
shape through a different instrument, the stored SigLIP2 probe over 622,421
images: at conf >= 0.75 it agrees with the human answer **40 of 42** where it
says `outlined` and **29 of 29** where it says `no outline`.

**What the groups are actually good for is drawing the deck, not filling it in.**
wd-tagger's tags have 100% coverage, and the ones that separate cover most of the
corpus: for `viewpoint`, 32 tags separate at p<0.01 over 977,310 images -
`outdoors` 3/39 flat, `no lineart` 29/30, `looking at viewer` 38/42, `blending`
29/31. For `dither`, `night` is 4/8 and `star (sky)` 2/8 against a 0.94 base -
a 6x enrichment available for the asking, from a column that is already there.
`palette <= 8` versus `palette <= 256` is a 3.8x spread on the same attribute.


## 14av. Five decks became one, and the draw is a deficit over five axes (2026-09-07)

§ 14aq balanced `dither`'s deck across log score bins; § 14au showed the *other*
deck was round-robin over `source` and had spent 87% of the corpus's entitlement
on 13% of it. Those are the same problem twice, and `label_queue` was carrying
five answers to it: the § 2c hash draw, the same draw narrowed to one attribute
(`?q=viewpoint`, `?q=outline`), and two score-first sub-decks. All four facets
now come off one query.

**The rule.** A row sits in one cell per axis. The cell's *entitlement* is its
quota share of the deck; its *spend* is the answers already in it plus this
deck's own running count in it (`+ row_number()`, for the reason § 14aq gives -
on the stored count alone every empty cell ties and the hash then serves them in
proportion to cell size, which is the unbiased draw with extra steps). Need is
`sum over axes of spend / entitlement`, smallest first.

**Two quota rules, because the axes answer different questions.** Provenance
axes - `source`, palette size - get **sqrt of the candidate count**: opengameart
stays ahead of r/blender without taking 40% of every deck, which is what a
corpus prevalence needs and what round-robin got wrong by a factor of six on
`outline`. Score and probe axes - `stats.dither`, `stats.aa`, the stored
`outline` probe's confidence - get a **flat** quota: those cells exist to resolve
P(answer | score), and a bin holding a million rows is no more informative there
than one holding four hundred.

**Three things had to be right or the draw silently degenerates.**

* **A NULL cell is not a free ride.** With `CASE WHEN score > 0 THEN bin END`,
  a row the detector scored zero contributes no term at all and is therefore
  cheapest: 214 of the first 400 cards came back scoreless. Every expression
  names a cell for every row (`ditherz`, `p?`).
* **`MATERIALIZED` is load-bearing.** `cand` is referenced sixteen times and
  sqlite re-ran the whole candidate scan per reference: **3.8s against minutes**.
* **The hash prefilter is free.** The draw serves 400 rows and orders by that
  hash inside a cell anyway, so restricting to a fifth of the corpus costs
  nothing and takes five window sorts from 19s to 3.8s. It is also the one thing
  a three-row test store trips over, which is what `tests/test_label.py`'s ids
  are chosen around.

400 cards, current corpus: `source` r/PixelArt 170 / lpc 130 / opengameart 65 /
r/IndieDev 14 (sqrt over *candidates*, which is not the corpus - lpc's members
inherit and most of opengameart is already answered); palette 7 buckets over 10;
`dither` bins 36/26/23/31/58/56/47/37 across bins 0-7 with 47 in the zero cell;
`aa` bins peaking 73/67 where the corpus is; probe confidence 123/123/26/6 plus
122 with no probe row.

**Every label this deck writes is a stratum row, and there is no unstratified
deck left to pool with.** That is the deliberate trade: all five axes are stored
columns, so the stratum is exactly reconstructible and any corpus number is the
per-cell rate reweighted by the corpus histogram - which § 14at showed is
*tighter* than the unstratified draw, not looser. What it costs is that a pooled
count off `attributes` is now always wrong, where before it was only wrong for
the two score-first decks.

Retired with it: `?q=viewpoint`, `?q=outline`, `?q=dither`, `?q=edges` and the
`SCORED` map. `mode_of()` folds an unrecognised `?q=` onto the subject deck -
`?q=dither` stayed a live url after its branch went and served a differently
drawn queue under the old name.


## 14aw. A second labeller is worth having and it is not qwen3-vl - but on the two questions it can answer, the stored instrument already beats it (2026-09-07)

§ 14ac ruled qwen3-vl out as *the* labeller on 96 rows. This asks the narrower
question the deck actually raises: is a second answerer - Claude or qwen -
worth running over the human's cards, as a key-expander or as a check? Both
arms saw the same 60 images, blind, and committed all four `facets.ASKED`
answers to a file before the key was opened
(`probes/blind.py`, `blind_qwen.py`, `blind_score.py`).

The draw is two strata, because a uniform sample of the key is 92% "no
dithering" and cannot see a constant classifier: 30 images carrying three or
four answers (the only rows that score `viewpoint`, `outline` and `edges` at
all) and 30 dither-only rows balanced 15/15 on the human's answer. Every rate
below is also given per human class, so the stratification cannot flatter one.

Lenient scoring (`facets.agree`); strict differs only on `viewpoint`.

| attr | n | majority | claude | 95% CI | qwen | 95% CI |
|---|---|---|---|---|---|---|
| `dither` | 60 | 0.700 | **0.950** | [0.861, 0.990] | 0.733 | [0.603, 0.839] |
| `outline` | 30 | 0.633 | **0.767** | [0.577, 0.901] | 0.500 | [0.313, 0.687] |
| `viewpoint` | 30 | 0.400 | 0.567 | [0.374, 0.745] | 0.567 | [0.374, 0.745] |
| `edges` | 17 | 0.824 | 0.824 | [0.566, 0.962] | 0.824 | [0.566, 0.962] |

**§ 14ac's constant reproduces exactly, one day and 30 positives later.** qwen
called `dither` "no dithering" 58 times in 60: 42/42 of the negatives and
**2/17 of the positives**, on a stratum built to be half positive. Claude got
17/17 and 40/42. McNemar over the pair is 15/2, p=0.002 - the one comparison
here that resolves. `outline` is the same shape wearing a distribution: qwen
answers "no outline" into a 19/30-outlined sample and scores 6/19 on the
outlined class, *below* the majority baseline; McNemar 11/3, p=0.057.

**Neither arm declines.** The human used `unclear` 8 times on `viewpoint` (five
of them sheets or turnarounds), once on `dither`, once on `edges`. Claude used
it twice in 137 answered cells, qwen zero times - the same behaviour § 14ab
found in Claude and § 14ac found in qwen, unchanged by a prompt that names the
escape hatch and a schema that lists it. **Claude's whole `viewpoint` deficit is
there: 1/8 on the human's `unclear` and 0/3 on `three-quarter`, against 11/12
on `flat / no projection`.** A second answerer that never says "I cannot tell"
cannot expand the key on the rows the key is hardest on.

**And the instrument already on the corpus beats both arms where they are
good.** Same 60 cards:

| instrument | on these cards | claude | qwen |
|---|---|---|---|
| `stats.dither >= 0.02` | 0.966 (recall 0.941, 1 false positive in 42) | 0.966 | 0.729 |
| `outline` probe (§ 14af, cov 0.60) | 19/21 = 0.905 [0.696, 0.988] on the 21 it answers | 23/30 | 15/30 |

AUC of the free `dither` score on the same rows is **0.938**. Read the
comparison as paired and not as a corpus rate - these cards come from a deck
that is itself stratified on the score - but paired is what the decision needs:
on `dither` a 0.145s/image arithmetic column matches a VLM read of the picture,
and on `outline` a logistic regression over stored vectors beats one.

**Claude's two `dither` misses are both false positives on texture**, and both
have a measured score of ~0.001: an opengameart nugget whose cluster shading was
read as stipple, and an lpc sprite whose speckled hair was read as a checker.
That is the § 14ab error with the sign flipped - the same boundary, missed in
the other direction - and it is exactly what `RULES` warns about ("ordinary
texture and noise are not dithering"). The human and the score agree against
the model on both.

**What this buys.** Not a labelling pass: at 0.950 on `dither` Claude is at
inter-annotator agreement (0.86, § 14ab) but has no throughput story, and the
column it would fill is already filled better and for free. The use that
survives is the **check**: 60 cards is one bulk read, it disagreed with the key
on 3 cells, and all three were the model's error rather than the key's -
which is itself the result, because a key that survives a blind second
annotator at 137/137 minus the model's own known failure mode is a key
worth building probes on. qwen is not that check on any attribute: at 2/17 on
the class it is being asked about, a disagreement carries no information.

Throughput, for the record: qwen ran 60 images in 17.8s = **202 img/min** at
`PARALLEL = 6`, so a corpus pass is 85.6h - unchanged from § 14ac and still
moot at this accuracy.

Repro (the qwen arm needs the card):

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/blind.py
systemctl --user stop pad-pipeline.scope
env PYTHONPATH=$PWD .venv/bin/python probes/blind_qwen.py && ./run-all.sh
env PYTHONPATH=$PWD .venv/bin/python probes/blind_score.py
```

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

## 14ay. The "corrupted download" was reddit's preview, and the axis that finds the real thing is channel independence (2026-09-08)

Three outliers (538150, 487193, 639583, later 618033) looked like ingest damage:
heavy RGB speckle over the drawing, against a clean image on the reddit page.
Ingest is not involved. `seen.url` is the original `i.redd.it/<id>.png` in every
case, a fresh download of 487193 is **byte-identical to the stored sha256**, and
`derived/<id>.png` is `maxdiff == 0` against the original. What the reddit page
serves is `preview.redd.it`: downscaled *and* lossily re-encoded. Simulating
only that on our own file - 1920 -> 1080 Lanczos, then WebP q80 - takes the same
dark patch from median-abs-residual **12 to 5 to 3**, and the second step is the
one that matters. Random per-channel noise is the first thing a lossy codec
discards, so the clean-looking version is strictly the lossier one.

**The noise axis.** `outliers.measure` now records `noise`: the median distance
from a pixel to its own 3x3 median. Pixel art is flat between its edges, so this
is **0 at the corpus p95 and 1 at the p99** (300 random images, max 5) while the
four read 18, 12, 8, 3. Nine 192x192 windows and not the frame: **7.7ms an image
against 120**, 1.8 CPU-hours corpus-wide against 28, and one centre window is not
enough - 618033 is two Steam capsules side by side and its centre lands on the
clean seam (1 against 7 over the frame). The 40 most-dithered images in the
corpus (`stats.dither > 0.79`) all read **noise = 0**, so ordered dither is not a
false positive: it is two colours, and the 3x3 median lands on one of them.

**`clean.detect_scale` is blinded by it.** 487193 is a 128x128 drawing upscaled
15x, and `detect_scale` returns **1** at every safe tolerance (1 at tol<=16, then
64 at tol=32 - the knob has no working setting). An FFT of the per-column edge
energy finds the grid at **period 14.99, SNR 246 and 287** on the two axes,
because white noise is flat in frequency and a grid is a spike.

**The repair gate is not "the noise number went down".** Block-median at the true
grid restores 487193 exactly - and the result still measures noise 8, because the
artist's horizontal scanlines are real content that alternates row to row. What
separates a repair from a failure is what separated the grain from the drawing in
the first place: the grain is independent per channel (R-G correlation of the
residual **0.002**, lag-1 -0.15) and every real structure is not (0.38 to 1.0
over random corpus images, 0.565 for the restored 487193). Down the ladder that
correlation climbs monotonically as the grain is averaged away - 487193 reads
0.00, 0.04, 0.18, 0.22, 0.53 - while the residual *size* lies: 618033 at box /2
measures 1, which looks repaired and is entirely grain (rg +0.05).

So `probes/denoise.py` gates both ends on that correlation. Below 0.15 raw the
image is carrying injected grain and is ours; above it the high-frequency content
is the artist's and it is left alone - which is what correctly spares 538150, a
deliberate CRT filter that reads **0.48**. Above 0.50 on a candidate the grain is
out. Results: 487193 -> **grid 15, 128x128, exact and at the artist's own
resolution**; 639583 -> box /6, 320x399; 618033 -> box /6, 634x360; 538150 ->
left alone.

**The census, over all 1,032,153 measured rows.** 3,535 images sit at noise>=2,
and **3,393 of them - 96% - decline as the artist's own structure**: CRT
filters, deliberate grain, film effects. Only **142 carry injected grain**, and
91 of those are repairable: **16 exactly, on a grid, at the resolution the
artist drew at**, 75 by a lossy box downscale that keeps a median of 11% of the
pixels, 35 that nothing on the ladder cleans, and 16 already below 64px. That is
0.009% of the corpus, and it reprices the repair: the axis was the result, not
the fix. Note the interim reading was **0.606% at 434,550 rows against 0.34%
at the end** - the backfill runs in ingest order and the slice is
source-clustered, so an interim prevalence off this pass is not a prevalence.

**A grid that is not square is the content's periodicity, not the pixel grid.**
The first census reported 28 exact restorations and **11 of them were wrong**:
3x42 on an 800x800, 60x32 and 36x3 on 1920-wide screenshots, 2x3, 6x5. They pass
the chroma gate for a reason that has nothing to do with being right - averaging
over *any* block kills white noise - so the gate cannot catch them and neither
can a reconstruction check: 487193 is a true 15x upscale and still refits at
error 10, because the artist's scanlines vary inside every block. The test is
the constraint that is true of pixel art and false of a sprite sheet's rows:
**the pixels are square**, so the two axis periods must agree before rounding.
With it the 28 become 16 and the 11 fall through to the box ladder (63 -> 75).
Caught in the census, before anything was written.

**The repair is declined, and nothing has been written to `clean_path`.** A
repair changes width, height, `n_colors` and `pixel_scale` and invalidates that
row's embeddings, stats and captions, so 91 rows - 0.009% - do not pay for the
cascade, and the 75 lossy ones would be trading a real image for a judgement
call. The images stay as they are on the reading that they are not damage in any
sense that costs us: a grain overlay is a training augmentation that arrived
pre-applied, and as something to look at it is a style. What this work produced
is the axis, not the fix - `stats.noise` names the 3,393 images whose
high-frequency content **is** the artist's, which were previously scoring in the
outlier view on `n_colors` and `entropy` and were indistinguishable there from an
ordinary painting. `probes/denoise.py` stays as the evidence and as the method if
a larger class of these ever arrives.

## 14az. The v3 `edges` key made the vectors work and killed the split that motivated it (2026-09-08)

The worklist served the 182 `edges@v2` re-asks and 176 came back, so the key is
**287 answers, 251 usable**: 105 `soft shading only`, 74 `hard pixels`, 72
`anti-aliased`, 36 `unclear`. Two things it settles run opposite ways.

**§ 14ar's split does not exist.** The v3 card was written so `iso` (blend runs
of 1-2 px, a boundary) would own `anti-aliased` and `ramp` (long runs, an
interior) would own `soft shading only`. Neither does, one-vs-rest over 251:

| class | `iso` | `ramp` | `stats.aa` (their union) |
|---|---|---|---|
| `anti-aliased` | 0.732 [0.664, 0.791] | 0.750 [0.685, 0.808] | **0.797 [0.737, 0.856]** |
| `soft shading only` | 0.514 [0.437, 0.587] | 0.615 [0.547, 0.683] | 0.562 [0.489, 0.633] |
| `hard pixels` | 0.256 [0.190, 0.325] | 0.120 [0.079, 0.165] | 0.135 [0.084, 0.190] |

`ramp` scores `anti-aliased` at least as well as `iso` does, and the union beats
both. Nothing scores the class the split was invented for: `soft shading only`
is 0.615 at best and `iso` is exactly chance on it. **The eye and the detector
are not on the same quantity after all** — a person calls a long tonal run
"shading" and a short one "anti-aliasing", and `iso`/`ramp` measure run length
and agree with neither. No `iso` or `ramp` column should be added
(`probes/edges_v3.py`).

**And the negative tail shipped under a name it no longer owns.** § 14ap's
`aa <= 0.0033 -> hard pixels` was 0.957 [0.781, 0.999] on the two-value key.
On the v3 key, same cut, same corpus:

| statement at `aa <= 0.0033` (n=42, cov 0.17) | precision |
|---|---|
| `hard pixels` | 0.786 [0.645, 0.888] |
| **not `anti-aliased`** | **0.976 [0.894, 0.997]** |

Eight of the nine misses are `soft shading only`. The tail was never evidence
about the interior — zero blend pixels proves no edge blend and says nothing
about a gradient — and under a two-value question those were the same sentence.
A threshold that ships as a class name inherits every later change to what the
name means; this one has to ship as `edges != anti-aliased` or be re-fitted.

**The vectors are not below chance any more; the old question was.** Entry 30
recorded `edges` as below chance on all four backbones. Three-class,
out-of-fold, grouped by variant family, over the same 251 rows:

| features | accuracy | McNemar vs majority |
|---|---|---|
| majority (`soft shading only`) | 0.418 | — |
| `iso`+`ramp`+`aa` | 0.586 [0.522, 0.647] | 97/55 p=0.001 |
| siglip2 | 0.657 [0.595, 0.716] | 95/35 p<0.001 |
| **siglip2, C picked on inner folds** (`facets._fit`) | **0.681 [0.620, 0.738]** | — |
| siglip2 + `image_tags` (90) | 0.713 [0.653, 0.768] | 104/30 p<0.001 |
| siglip2 + `iso`/`ramp`/`aa` | 0.665 [0.603, 0.723] | 97/35 p<0.001 |

Adding `iso`/`ramp`/`aa` to siglip2 is *below* siglip2 alone. The embedding was
never invariant to this: the v2 class was 61% a mixture of two phenomena
(§ 14ar), and a probe cannot fit a label that means two things. **Rewriting the
question was worth more than any model or feature tried on it** - the same
vectors, the same images, a different card.

**It still does not ship, and the tags are not the way in.** Precision at a
coverage on the corpus (`facets.probe edges --dry`, siglip2, 1,037,304 rows):

| cov | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 | 1.00 |
|---|---|---|---|---|---|---|---|
| precision | 0.860 | 0.825 | 0.827 | **0.830** [0.742, 0.898] | 0.810 | 0.801 | 0.681 |

Flat from 0.20 to 0.60 - a plateau, not a peak, so no coverage is being missed -
and it sits *at* the 0.86 bar (§ 14ab) with the CI straddling it, where
`outline` shipped at 0.830 [0.702, 0.919]. What it answers is healthy, which is
the check `viewpoint` failed (§ 14ai): at cov 0.40 the corpus comes back
`soft shading only` 0.604, `hard pixels` 0.303, `anti-aliased` 0.094, three
live values rather than a constant.

The +0.03 from `image_tags` does not close that gap and could not be shipped if
it did. Split by whether the feature exists corpus-wide:

| features | accuracy | on how many images |
|---|---|---|
| `source` tags only (47) | 0.673 [0.611, 0.731] | 306,699 |
| attrs-derived only (43: `style`, `perspective`, `objects`…) | 0.510 [0.446, 0.573] | **5,062** |
| siglip2 + `source` only | 0.677 [0.616, 0.735] | — |

**Half the lift's features exist on 0.5% of the corpus**, because `image_tags`
is `source` plus qwen3-vl's `attrs` read of the same image, and every labelled
row has attrs by construction - the deck draws from families that have been
through it. Every accuracy in both tables overlaps every other; on the number
that decides shipping there is one candidate, siglip2, and it is 0.03 short.

**So the limit is the key again, exactly as § 14ae said for `outline`.** n=251
with a 12-point CI, and **77% of it is the re-asks**, drawn aa-high: the probe
scores 0.742 on those (majority 0.392) and 0.614 on the 57 § 14av rows
(majority 0.509). Neither half is unbiased - every row this deck writes is a
stratum row - but only one of them is enriched *on the axis being measured*,
and n=57 is not a number to ship on either way. What buys this column is fresh
§ 14av cards - not a model, a feature, or a second labeller (§ 14aw).
**Yardstick: precision at cov 0.40 with a CI whose lower bound clears 0.86.**
`probes/edges_v3.py` is the whole measurement and re-runs in three minutes.

**The next 400 are in `worklist.tsv`** (2026-09-08), taken from
`label_queue("attrs", "edges")` rather than from `stats.aa`, and the difference
is the point:

| | n | median `aa` | p75 | share `aa` > 0.1 | sources |
|---|---|---|---|---|---|
| the key so far | 287 | 0.3543 | 0.4051 | 0.54 | — |
| **the new deck** | 400 | 0.0163 | 0.0304 | **0.02** | 8 |
| corpus (3,072 hash sample) | 3,072 | 0.0141 | 0.0295 | 0.02 | — |

The old list was built aa-high to find the missing `anti-aliased` class and it
worked - 6 answers to 72. This one is drawn on the AXES deficit instead, so it
tracks the corpus on `aa` and spreads over `hf:opengameart` and `hf:lpc-4view`,
the two § 14au named as under-labelled. Expect a *slower* `anti-aliased` fill
rate than the last 182: that is the cost of a key whose precision at a coverage
means something about the corpus, and it is the number the column is short of.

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

## 14bd. The cleaner was destroying one image in five, and the rule that did it was a quantile over the canvas (2026-09-08)

`/outliers` is where it showed: the top of `brightness`, `luma_range`,
`cast_rg`, `cast_yb` and the first pages of `dom_share` are, over and over, an
image whose derived PNG is nearly blank next to an original with a drawing in
it. It is not the outlier scoring - the scores are right about the file they
were given. `clean.restore` had thrown the artwork away before `stats` ever
measured it.

**The mechanism, exactly.** `detect_scale` accepts a grid `k` when
`quantile(per-block deviation, FLAT_Q=0.9) <= tol`, i.e. when **at most 10% of
the blocks disagree**, and it tries the largest `k` first. A block of empty
canvas agrees at every `k`. So any image whose canvas is more than 90%
background - one sprite in the middle, a sheet of small assets, a wide banner -
passes at a `k` far coarser than its real pixel grid, and `downscale`'s block
median then averages the whole sprite into a few squares. Image 174686 is a
100x150 PNG of a keychain on flat blue: **91.3% of its 10x10 blocks are exactly
flat**, so k=10 passed with every block of the actual drawing misaligned, and
316 colours became 5. 201692 (1152x768, k=48) and 249765 (8192x8192, k=8) are
the same arithmetic.

The `tol` argument was not the guard it looks like. `restore` already passed
`tol=0.0` for lossless files *because* tolerance invents grids - but FLAT_Q
still let a tenth of the blocks be wrong by any amount, so a lossless file got
a tolerant answer anyway. The exact detector next door,
`features.pixel_scale`, returns 1 for all three of those images.

**Blast radius: 206,508 rows, 20% of the corpus.** That is the lossless count
where the stored grid is strictly coarser than `features.pixel_scale`
(`was_lossy=0 AND width/native_w > pixel_scale`); 182,552 of them lost colours
outright. 41,323 more lossy rows are downscaled and cannot be checked against
an exact detector at all. Everything measured off those pixels is measured off
the damage: `stats` (hence the whole outlier ranking), `emb_image`, `align`,
and 458,779 caption rows.

**The fix is two lines and one of them is a name.** A lossless file gets
`features.pixel_scale` - the exact detector, not the tolerant one with its
tolerance set to zero. A lossy file keeps the tolerant search, but the quantile
is taken over the blocks that hold **content** (any pixel further than `tol`
from the image's most common colour) instead of over the canvas, so an empty
background can no longer outvote the drawing. On JPEGs the background is not
one colour any more, which is why the content test is `> tol` and not `!= bg`.

**On lossy files it is strictly more conservative, and that costs something
real.** 250 random lossy rows: **183 unchanged, 67 smaller**, never larger.
Three checked by eye were all cases where the old answer was destruction -
550141 is a running horse at k=6 and a five-pixel blob at k=60, 606152 a demon
head sharp at k=2 and mush at k=12, 508993 a tile sheet whose deviation profile
has a clean minimum at 14 and which the old rule cleaned at 56. But 579750 is
the other direction: a genuine 8x (or 16x) upscale of four sprites whose JPEG
ringing puts >10% of its content blocks past `tol` at k=8, so the new rule
returns 1 and leaves the file uncleaned. Under-restoring is a file we still
have; over-restoring is a file we do not.

**The repair is `pad clean --redo --where ...`,** which nulls `clean_path` for
the rows named and lets the ordinary stage re-clean them. Two things had to
change for that to be safe. The invalidation test was `was_lossy or scale > 1`,
which is exactly false for a row re-cleaned from k=10 back to k=1 - lossless,
scale 1 - so the stale vector, stats and align rows would have survived a
repair of the pixels underneath them; it now also fires when `native_w` moves.
And `--redo` with no `--where` is refused, because the corpus-wide form of it
is days of CPU and a re-embed of 1.03M images.

**Rate: 1,986 rows in 31s wall on 6 workers (64 img/s), so the 247,831 rows
that need it are ~65 minutes of CPU** - these were small files, so read it as a
floor, not a promise. 2,186 rows are repaired already (the `id % 97 = 3` slice,
run as the timing sample); their `k` now equals `pixel_scale` and their colour
counts survive the pass unchanged (19 -> 19). What the repair does *not* fix is
downstream: the captions of a destroyed image describe the damage, and nothing
drops them.

`probes/clean_grid.py` reproduces both halves: `--id 174686` prints the
flat-block fraction at the k the old rule chose, and with no arguments it runs
the old rule against the new one over a random lossy sample.
`tests/test_clean.py::test_sprite_on_a_big_canvas` is the offline regression -
a sprite on a 91%-flat canvas keeps its grid, and the same picture genuinely
upscaled 5x is still found to be 5x, because "never downscale" would pass the
first half on its own.

## 14be. `notpix` is nearly blind to what the hand-rejects actually are, and the neighbour ranking cannot be read until the cleaner's damage is out of the vectors (2026-09-08)

486 `manual_review` rejects, embedded from their own files on the E-cores with
the pipeline up (~25 minutes for 486, because a dozen of them are 100-150 Mpx
originals and `caption.prepare` decodes before it caps). `ingest.retire` drops
a rejected image's vectors and must, so this is the only way to have them.

**What they are.** The 195 rejected within one hour today are one visual class:
fractal noise, glitch dumps, per-pixel colour mush, dithered gradients with no
subject. Nothing in `features.reject` can see it - that rule fires only on
`sha256` placeholders, `< 16px`, fully transparent and one-colour images, all
of which are "no content at all" by construction.

**`notpix` is not the instrument for it either.** Scored from the same vectors
against 8,000 kept images the cleaner never touched, the column separates these
rejects at **AUC 0.6594**; against the 50,000 stored `stats.notpix` scores that
survive the repair it is **0.7326** (0.6693 when first measured, against a
sample that still contained the damaged rows - the number will move again when
the GPU re-scores the 222,804). The same column scores 0.92-0.95 on
photographs, 3D screenshots and digital paintings (§ 4e). At the queue's own
cutoff of 0.000 it flags **18.9% of the rejects against 7.6% of the corpus** - a
factor of two and a half, not a filter; at `FLOOR`, 0.8% against 0.51%. The
prompt list enumerates fifteen kinds of negative and none of them is "noise",
which is what an open-set list looks like when the set it missed shows up.

**Teaching it the class is worth 0.04 and is not worth doing.** Seven candidate
phrases - "random colourful noise", "a fractal", "an abstract texture", "glitch
art", "a dense field of coloured dots with no subject", "a colourful gradient
with no subject", "a photograph of a knitted or woven fabric" - added
individually move AUC from 0.6594 to between 0.6600 and 0.6824; all seven
together reach **0.7007**, and take the fraction of the corpus above 0.000 from
13.84% to 14.36% with them. That is not enough to be worth invalidating 1.03M
stored scores and the operating point entry 13 is collecting labels against.
Ruled out, with the bound.

**And a third of what this "class" is, is our own bug.** Of the 200 most
recently hand-rejected images, **137 were shown to the reviewer as the old
cleaner's output rather than as themselves** (old grid k > new k). It is visible
in the axes: the 200 are *low* on entropy (p50 1.00 against the corpus 2.55),
colourfulness and saturation and high on `dom_share` (AUC 0.7878, the only axis
above 0.65) - the profile of a near-empty canvas, not of the colourful noise the
newest ones plainly are. `pad restore --reason manual_review` puts all 486 back
to be judged on the repaired files; nothing here decides that for the reviewer.

**The neighbour ranking is built and cannot be evaluated yet.** `pad
reject-like` scores every kept image by cosine to the nearest rejected one.
Two things came out of the first run. The cosine does not transfer: the corpus
sits at p50 **0.827**, p99 0.966 against these 486, so a 0.85 "cutoff" names
403,376 images and 0.95 names 47,030 - the command therefore keeps a **count**
of the ranking, not a threshold. And the top of the ranking is not the class at
all: the first two dozen are `true_colors = 1` rows - **10,177 images in the
corpus are a single colour after cleaning, and every one of them had more than
one colour at ingest** (§ 14bd). They are blank, their vectors are
interchangeable, and one blank reject pulls all of them to cos 0.9998. Reading
this ranking before entry 34's repair and the re-embed behind it would be
reading the cleaning bug.

The measurement to make afterwards is entry 35's: precision of the first 100
candidates, which is also the number entry 13 never got for `notpix`.

`probes/reject_class.py` (`--notpix`, `--prompts`, `--axes`, `--damaged`).

## 14bf. The repair ran, and the captions of the destroyed images were retired with it (2026-09-08)

The pass § 14bd prescribed, run on the E-cores with the pipeline stopped for a
`finetune --image` run holding the card. `pad clean --redo` over
`was_lossy=0 AND width/native_w > pixel_scale`: **204,322 rows, all rewritten,
0 failed, ~50 minutes** (8 workers, `taskset -c 8-19`). The lossy half
(`was_lossy=1 AND native_w < width`): **41,323 rows, 0 failed, ~1h50m** - those
are 2000-6000px JPEGs, ~6 rows/s against the lossless half's ~68.

**The two yardsticks the entry named, both met.** Lossless rows whose stored
grid is coarser than the exact detector: **206,508 -> 0**. Images that are a
single colour after cleaning: **10,177 -> 8**.

**What actually changed, exactly.** The 04:38 nightly backup is a pre-repair
copy of the same corpus, so the changed set is a join and not an estimate:
`i.native_w <> o.native_w OR i.native_h <> o.native_h` names **222,804
images**: the 204,322 lossless, the 2,186-row timing sample, and **14,590 of
the 41,323 lossy rows** - the other 26,733 lossy rows came back with the grid
they already had. That set - not "every row the pass touched" - is what the
rest of the repair is keyed on, and on the lossy half it is a third of it.

**518,374 captions were written from pixels that no longer exist, and they are
now out of the table** (`pad retire-captions --ids <file> --apply`, run twice -
once after each half): wd-tagger 222,804, florence2 222,804, merged 36,229,
qwen3-vl 36,299, neighbours 194, joycaption 44. They are moved, not deleted -
`<store>/retired-captions-20260908-1356.db`, a plain sqlite file that
`ATTACH ... ; INSERT OR IGNORE INTO captions SELECT * FROM bak.captions;` puts
back. Two models are exempt and stayed: **`gt-%`** (43 rows), hand-typed in
/label - the same exemption `ingest.retire` makes and for the same reason - and
**`dataset`** (1 row), the text the source shipped with the image, which
describes the artwork rather than our derived PNG and which no stage will ever
write again. Their pending sets are queries over `captions`, so the captioners
simply see 222,804 images with work to do.

**What is still stale on those rows, in numbers** (measured on the 208,214
known after the first half). `attrs` had reached only **48** of them, so the facet columns are almost untouched. **167,888** are in a
variant family and their `pix_sha`/`shape_sha` are now NULL (clean.run drops
them), so `pad variants` + `pad variants --group` re-signs and re-groups.
**All 208,214** carry a `sheet` score computed from the damaged pixels, of
which 1,670 say "sheet" - that one is deliberately *not* reset here, because
`groups.run` cuts cells into new rows and re-running it on an already-cut sheet
is not idempotent. It is a separate question with a real risk attached.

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

## 14bh. The two labelling queues were quoting point estimates as results, and one of them could not score a class it emits (2026-09-08)

Entries 14, 16 and 30 are all "a person labels things", so the thing that
decides their cost is not the deck, it is the readout that says when to stop.
Both readouts were wrong, in the same direction, and neither was a hard bug.
Nothing on disk changed; this is a correction to what was being *reported* off
rows that were already there.

**Entry 16's yardstick, read for the first time.** 108 pairs judged in `/pairs`
(the entry was written at 11), against `variants.relation()`:

| the test said | copy | recolour | frame | different | agrees | at worst | cards left |
|---|---|---|---|---|---|---|---|
| `copy` | 32 | | | | 1.000 | **0.891** | 151 |
| `recolour` | | 20 | | | 1.000 | **0.832** | 163 |
| `recolour-merged` | | 3 | | | 1.000 | **0.292** | 180 |
| `undecided` | 21 | 13 | 11 | 8 | – | – | – |

**The classifier has not been wrong once in 55 proved judgements**, and that is
also why the entry is still open: 32 of 32 is a point estimate of 1.000 and an
exact lower bound of 0.891, against a bar of 0.98. On a clean run the bound is
`0.025 ** (1/n)` and nothing else, so 0.98 is **183 cards** — arithmetic, not
luck, and not a thing that gets there faster by being right more often. `/pairs`
now prints the bound and the remaining count above the deck rather than leaving
a binomial to be done in the reviewer's head.

**A perfect run is the case where a bare point estimate misleads most, and it is
the case a labelling queue spends most of its life in.** This is the same rule
CLAUDE.md states for a null result, in the other direction: a difference of zero
and a precision of one are both unreadable without a bound, and both had been
sitting on a page for weeks looking like answers.

**`agreement()` could not score a class `relation()` emits.** Each `auto` value
was scored against its own name — `cells.get((a, a))`. `relation()` returns
`recolour-merged` when the colour map is a function but not injective, i.e. a
recolour that merged two shades. There is no such button in `/pairs`, and there
should not be: what that answer *claims to a reviewer* is "recolour". So the
class could never be right, its three correct answers were reported as an
unscored row, and the corpus's `recolour` denominator was 20 when it was 23.
Fixed with a `CLAIM` map from what the classifier answers to what it is
claiming. `"different canvas"` maps to nothing on purpose: `relation()` says in
as many words that it may still be a rescaled copy, so it is a non-claim and is
counted without being scored, like `undecided`.

**`bench.verdicts` was quoting a Wald half-width, which is identically zero at 0
and at 1.** `1.96 * sqrt(p(1-p)/n)` at p=0 is 0.000 whatever n is, so
`qwen3-vl-noun` — which has gone **0 for 3** — printed `0.000 ± 0.000` in
`/label`'s tally and sorted as the best-measured captioner on the page. On the
exact interval it is ±0.354. Every row moved:

| model | n | was (Wald) | is (exact) | verdicts to ±0.022 |
|---|---|---|---|---|
| florence2 | 60 | 0.900 ± 0.076 | 0.900 ± 0.084 | +810 |
| merged | 52 | 0.904 ± 0.080 | 0.904 ± 0.089 | +803 |
| wd-tagger | 54 | 0.852 ± 0.095 | 0.852 ± 0.103 | +1119 |
| qwen3-vl | 51 | 0.843 ± 0.100 | 0.843 ± 0.108 | +1174 |
| joycaption | 51 | 0.824 ± 0.105 | 0.824 ± 0.112 | +1280 |
| title | 44 | 0.727 ± 0.132 | 0.727 ± 0.139 | +1717 |
| qwen3-vl-noun | 3 | 0.000 ± **0.000** | 0.000 ± **0.354** | +773 |

**And that table is the real reading of entry 14, which the entry did not have.**
The headline count is 1,805 verdicts over 415 images, up from the 784/116 the
entry was written on — but `bench.verdicts` excludes `is_pixel_art`, `tag:%` and
`dupe:%` by name, and almost all the growth was tags. **The caption ruler is
~50 rows per model**, so the widths are ±0.084 to ±0.139 and **no two captioner
arms in this table are separable**. `n` is per model and does not pool, so
±0.022 is ~800 more verdicts on the best-placed arm and ~1,200 on the worst.
That is a materially larger bill than "1,200 more labels" and it is a different
bill from the `gt-opus` half (866 subjects), which is unchanged. The count is
now printed beside each row, so the entry's cost is on the page it is worked
from.

**What this does not touch.** § 14bg's finding that `pair_verdicts` cannot be a
*vector* instrument — 108 pairs, 3 with both sides live (*that count is
wrong; see § 14bj*) — is about scoring
embeddings, and does not reach entry 16: the confusion matrix is computed from
the files by `variants.relation()`, and `pair_queue` reconstructs the retired
half from `rejects`, whose files are still on disk. The 498 unjudged pairs in
the deck are all scoreable this way.

## 14bj. § 14bg's "3 of 108" was a join bug: 82 of 166 pairs have both sides live, and 23 of them are `frame`/`different` (2026-09-08)

**Corrects § 14bg.** That section concluded `pair_verdicts` "can never be an
instrument of this kind" from a count of 3 pairs with both sides live. The
count was wrong and the conclusion with it.

A `pair_verdicts` row is keyed by the path `/pairs` *displayed*, which is
`coalesce(clean_path, path)` - the derived file for a live image, the original
for a retired one. Joining on `images.path` alone therefore misses every live
image that has been cleaned, which is nearly all of them.

| kind | both sides live | judged |
|---|---|---|
| copy | 15 | 84 |
| recolour | 44 | 49 |
| frame | **16** | 17 |
| different | **7** | 16 |
| **total** | **82** | **166** |

All 163 distinct images in those 82 pairs have an `emb_image` vector - 163 of
163, no attrition at all. Confirmed three ways: a path->id map built in one
pass over `images` (both columns), a direct `i.path=v.a OR i.clean_path=v.a`
join, and a temp table, all agreeing.

**The half of § 14bg that survives.** A GIF is one `images` row, so an
animation-frame pair still cannot be derived from the columns; `frame` exists
only where a pack shipped the frames as separate files, and `pair_verdicts` is
the only place it is written down. That was the reason the class was missing
from § 14bg's two populations, and it stands.

**The half that does not.** "A labelled pair has a retired member by
construction" is true of `copy` and only of `copy` - 15 of 84 - because
judging a copy is the act that retires one side. `recolour` is kept on purpose
(CLAUDE.md: a recolour is a second answer to the colour half of `attrs`), and
`frame` and `different` are 16 of 17 and 7 of 16, so the hand labels are a
small but usable vector population, including the one class nothing else has.

23 `frame`/`different` pairs is a tiny arm and any AUC off it needs the
interval quoted beside it, per § 14bg's own third correction. But "tiny" is a
different claim from "impossible", and § 14bg made the second one.

Found by the session working entry 16, which is also scoring those 23 pairs
(`probes/pairs_sep.py`, reusing `dupes_sep`'s `stored`/`fresh`/`cosines`/`auc`
so the numbers are comparable to § 14bg's). `probes/dupes_sep.py`'s docstring
is corrected in place - it is code, not the log.

## 14bk. Neither tower can tell an animation frame from a different sprite, and the labels' real yield is a retirement audit (2026-09-08)

**Asked before booking a labelling pass, not after** - the kill-gate rule. Entry
16's deck has agreed with `variants.relation()` 79 times out of 79, so the only
classes left in it are the two no exact test reaches: a `frame` and a
`different` sprite from the same pack. § 13 found those inseparable, but on the
base model only, and the image tower has since moved the duplicate cosine
0.4505 -> 0.8393 (§ 14bg). If a tower separates them at all, more cards buy a
threshold; if neither does, no number of cards makes an embedding do it.

Population: the hand labels themselves, 82 pairs over 163 images, all with
`emb_image` rows (§ 14bj). `pixel_img` vectors computed fresh on cores 8-19,
50 seconds, pipeline untouched. `probes/pairs_sep.py`, reusing `dupes_sep`'s
instruments so these read against § 14bg's.

| class | n | `emb_image` p50 | `pixel_img` p50 |
|---|---|---|---|
| copy | 15 | 0.99021 | 0.98444 |
| recolour | 44 | 0.98985 | 0.99248 |
| frame | 16 | 0.99005 | 0.97577 |
| different | 7 | 0.99006 | 0.98056 |

| AUC | `emb_image` | `pixel_img` |
|---|---|---|
| exact relation vs not (59 v 7) | 0.4722 [0.2591, 0.6877] | **0.8208 [0.6901, 0.9274]** |
| copy vs recolour | 0.6970 [0.5364, 0.8424] | 0.2394 [0.1288, 0.3682] |
| **frame vs different (16 v 7)** | 0.536 [0.268, 0.804] | **0.429 [0.188, 0.679]** |

**The frame answer is no, from both towers.** Base is chance with a wide
interval, which is § 13 again on a population § 13 did not use - hand labels
rather than the dhash band, so the flatness is not an artefact of selecting on
the old cosine. The fine-tuned tower is chance too, and its point estimate sits
*below* 0.5: a frame pair is if anything further apart than two different
sprites. That is the opposite of the hypothesis and it has a reason - the
fine-tune's positives were proved copies and recolours (§ 14bc), so it learned
"same drawing, different palette", and an animation frame is the case where the
palette holds and the *drawing* moves. Nothing in its objective ever asked it
to keep those together.

Read the interval, not the estimate: 16 against 7 cannot show that the AUC is
0.5. What it does do is bound the ceiling - `pixel_img`'s interval tops out at
0.679, so a usable separator is already excluded there, and the base model's
0.804 is excluded by its own point estimate of 0.536 being where it is. Neither
arm is near the degenerate case `dupes_sep.auc`'s docstring warns about.

**The one thing that did reproduce is § 14bg.** `pixel_img` takes
exact-relation-vs-not to 0.8208 [0.6901, 0.9274] where the base model is 0.4722
- corroboration of § 14bg's 0.4505 -> 0.8393 on a population selected by *hand*
rather than by the old model's own cosine, which is the selection § 14bg had to
argue around. (*Corroboration, not an independent reading: only 3 of these 59
positives have both sides outside the families the fine-tune trained on, so
held out this arm is unreadable. See § 14bl.*) Entry 37's stage-level evidence is
stronger than it was this morning.

**One anomaly, flagged and not chased.** `pixel_img` puts copies *below*
recolours (0.2394 [0.1288, 0.3682], inverted from the base model's 0.6970). The
plausible cause is what survives in this table: judging a copy retires a side,
so the 15 `copy` pairs still live are the ones the automatic pass did *not*
take, i.e. rescaled or cropped copies, while `recolour` was the fine-tune's
explicit positive class. That is a guess about a selection effect and belongs to
entry 36, not here.

**What the labels actually bought, which is not what entry 16 asked for.** 83 of
the 166 judged pairs sit on a row that `dupes.dedupe` retired automatically
(`rejects.reason LIKE 'duplicate of %'`, written at `dupes.py:415`; a human
click writes `manual_review` instead). By policy only a `copy` is a retirable
duplicate - a recolour is kept deliberately, see `variants.py` and
`dupes.calibration`. Those 83 break down 69 `copy`, 4 `recolour`, 9
`different`, 1 `frame`:

| | k / 83 | rate | 95% |
|---|---|---|---|
| policy-correct (`copy`) | 69 | 0.831 | [0.733, 0.905] |
| retired but not a copy | 14 | 0.169 | [0.095, 0.267] |
| **retired and not a duplicate at all** | 10 | 0.120 | [0.059, 0.210] |

**This is not a corpus-wide error rate and must not be quoted as one.**
`pair_queue` draws deliberately from *both sides of the retirement boundary*
(`browse.py`, `PAIR_N`), so the sample is the region where the cut-off is
weakest by construction, and 12% is the disagreement rate there, not over the
retirements as a whole. It is also fully reversible: `ingest.retire` keeps
everything, `rejects.reason` names the keeper, and `pad restore --relation`
exists. But it is the first measured false-positive rate the 0.99 veto has ever
had, and it came out of a deck that was pointed at something else.

**Consequence for entry 16.** Its labelling question is answered and its
remaining cards are worth less than the entry claims: `copy`/`recolour` are
proved predicates that 79 hand cards have already agreed with, so the cheap
instrument for the residual doubt is a unit test on synthetic pairs rather than
235 more clicks at a binomial bound (*and those tests already exist:
`tests/test_variants.py` pins `copy`, `recolour`, `recolour-merged`, `different
canvas` and the rescaled case, so the cards would buy a second copy of an
answer we have*); and `frame`/`different` cannot be handed to
an embedding at any n. What is left is the boundary audit above, which wants a
different denominator - retirements sampled uniformly rather than near the cut -
and is a much smaller ask.

## 14bl. Why § 14bk's copies invert, and the caveat on its replication: 0 of 15 copy pairs are training positives, 32 of 44 recolours are (2026-09-08)

§ 14bk flagged `pixel_img` scoring the hand-labelled `copy` pairs *below* the
recolours (0.2394 against a base 0.6970) and left the cause as a guess about
entry 36's training set. It is checkable from the columns, and the guess holds:

| hand label | n | same `shape_sha` | same `variant_id` | both sides held out |
|---|---|---|---|---|
| copy | 15 | **0** | **0** | 1 |
| recolour | 44 | 32 | 32 | 2 |

**None of the 15 live `copy` pairs were ever a training positive.** `variants`
did not group a single one - no shared signature, no shared family - so the
fine-tune never saw them, while 32 of the 44 recolours are exactly the class it
was trained to pull together. The inversion is not the model preferring
recolours to copies; it is the automatic prover having already taken every copy
it could prove, so the ones a person still had to judge are the residue it
could not - all 15 at identical native dimensions but a different silhouette
hash. `/pairs` is the queue for what the exact test cannot answer, which is
what makes this set interesting and also what makes it unrepresentative of
"copies".

**The caveat this puts on § 14bk's replication.** Its 0.4722 -> 0.8208 is on
59 positives of which only 3 have both sides outside the fine-tune's families.
It is a valuable second reading - the population is selected by a person rather
than by the old model's own cosine, which is the selection § 14bg had to argue
around - but it is *corroboration on a differently-selected population, not an
independent held-out one*, and § 14bg's 0.4505 -> 0.8393 remains the number
entry 37 should be quoted on. Held out, § 14bk's arm is 3 pairs and cannot be
read at all.


## 14bm. The first group that clears § 14au's bar: LPC's `edges` answer is settled (2026-09-08)

§ 14au asked whether a group's few labels can stand in for the group and
answered "almost never": a clean sweep certifies far less than it reads, and 19
of the 20 sources cannot beat the corpus rate they would be replacing. The one
worked example there - `hf:lpc-4view` is 13 of 13 `no dithering` - was *worse*
than saying "no dithering" everywhere (lb 0.79 against a 0.94 base).

The same group on `edges` is the opposite case, and it is the first one in the
store. `probes/groupprop.py`, unchanged:

```
######## edges: 323 unbiased labels {hard pixels: 104, anti-aliased: 77,
                                     soft shading only: 142}  corpus rate 0.440
-- source: 14 groups with >= 5 labels, 1 differs at p < 0.01
   hf:lpc-4view    44/44 = 1.00 'soft shading o'  lb 0.93  p 0.0000  corpus 248798
```

**0.93 against 0.440** is the whole argument: the bar is not "the rule is true",
it is "the rule beats the majority answer on the same rows", and this clears it
by more than 2x. `dataset` names the same group and reads the same; the only
other sweeps that clear it are one opengameart author and the sheet that
contains them (`andi` / `sheet208404` / `g124415`, 39/39, lb 0.93) - which is
221 corpus images, so the certificate is real and the payoff is not.

**The sample is not the deck's aa-high tail.** The `edges` worklist was refilled
aa-high (§ 14az), so the 44 could have been the group's most anti-aliased rows -
which would make the sweep evidence *against* itself. They are not: the 44
labelled LPC rows sit at mean `stats.aa` **0.0321** against **0.0312** over all
248,798. A representative draw, and 44/44 on a tail-weighted one would have been
stronger still.

**What it buys.** 132 of the 410 cards in the `edges` deck were LPC, plus 145 of
the 587 worklist overrides - so a third of that labelling was re-confirming a
number already paid for. `facets.SETTLED` now removes the question: the deck's
answered-count threshold drops by the group's settled attributes (under a focus
that is `0 < 1 - 1`, which excludes the group outright), the card filters them
out of its shuffle, and `label_save` subtracts them from what "done" means -
without that last one a settled row can never enter `JUDGED` and the cached 400
hand back the same twelve images, which is that bug's fourth door.

**Nothing is written to `attributes`.** The propagated answer is a rule about a
group, not a human's look at an image, and the answer key is what every probe on
`edges` is scored against - 248,798 synthetic `soft shading only` rows would
make the next AUC a measurement of this paragraph. The rule lives in one dict
and the labels stay 323.

`hf:lpc-4view` keeps its place in the joint draw: it is settled on `edges` and
on nothing else, and dropping the source would spend three attributes to buy
one.

**Read against the corrected base rate.** The 0.440 above is the pooled rate on
the 323 answers this was measured on, and the next session moved it: at 528 the
pooled rate for `soft shading only` is 0.390 and the *source-weighted* corpus
rate is **0.549** (§ 14bn). The certificate is unaffected - lb 0.93 clears both -
but the honest comparison for any future group is the source-weighted number,
which is a much higher bar than the deck's own majority.


## 14bn. 241 more `edges` answers: the probe is reading provenance, and the corpus is soft (2026-09-08)

One labelling session took the key from 330 to **571 answers (528 decided)** -
the first sitting with `hf:lpc-4view` out of the deck (§ 14bm), so the draw
spent itself on r/PixelArt and opengameart instead. Four things fell out, and
the first one changes what entry 4 is for.

**The probe is a source lookup with extra steps.** `probes/edges_v3.py`, new
block at the bottom:

| | acc |
|---|---|
| majority class (`hard pixels`) | 0.392 |
| `images.source` alone, leave-one-out majority | **0.574** |
| siglip2 + tags, 5-fold grouped | 0.634 [0.592, 0.676] |

Six points over a column we already have. Split by source, the six points are
in the wrong place:

| source | corpus | n | probe | within-source majority |
|---|---|---|---|---|
| `reddit:PixelArt` | 253,139 | 241 | **0.440** | **0.568** |
| `hf:opengameart` | 412,710 | 140 | 0.907 | 0.564 |
| `hf:lpc-4view` | 248,798 | 44 | 1.000 | 1.000 |
| `freepixel` | 14,703 | 20 | 0.400 | 0.500 |

**Inside the one big source whose answer is not nearly a constant, the probe is
worse than saying `hard pixels`.** It wins on opengameart, and it is free on
LPC, which § 14bm settles with a lookup. The precision-at-coverage row entry 4
is scored on says the same thing once the slice is broken out: at cov 0.20 the
confident 105 are 54 opengameart and 21 r/PixelArt, against a key that is 27%
and 46% of those. **The yardstick was measuring deck composition**, which is
§ 14au's lesson for the third time and the first time it has hit a shipping
decision.

**So the bar moves.** Entry 4 asked for precision 0.86 (lower bound) at cov
0.40; the pooled read is now 0.844 [0.790, 0.888], and no number of labels
fixes a *point estimate* below the bar. The replacement is the within-source
one: beat 0.568 inside r/PixelArt, where 253,139 images and all of the real
variance are.

**The corpus is soft-shaded and the deck says it is not.** Pooled, the key
reads 0.392 `hard pixels` / 0.218 `anti-aliased` / 0.390 `soft shading only`.
Reweighting each source's own rate by its corpus share (99.8% of the corpus has
>= 5 labels now, so this is the § 14au correction with real coverage):

| | pooled | source-weighted |
|---|---|---|
| `hard pixels` | 0.392 | **0.228** |
| `anti-aliased` | 0.218 | **0.223** |
| `soft shading only` | 0.390 | **0.549** |

Any baseline quoted for `edges` corpus-wide is 0.549, not 0.392. A probe that
answers `soft shading only` everywhere beats the one we have (0.634) on the
corpus, and loses to it on the deck.

**"All of opengameart is soft shading only" is false, and the true version is
worth less.** 140 decided answers: 79 `soft shading only`, 53 `anti-aliased`,
8 `hard pixels`.

* as `soft shading only`: 0.564, lb 0.49 against a 0.390 corpus rate - does not
  settle anything.
* as **not `hard pixels`**: 132/140 = **0.943, lb 0.90** against 0.608. That one
  clears, and it is the claim the group actually supports.

The 53 `anti-aliased` are not a wandering boundary between sittings, which was
the first suspicion: they are a different population. The 09-08 early cards are
`andi`, `Amon` and `Carlos Alface` (median `stats.aa` 0.37-0.41, `ramp` 0.34)
and split 52/52 soft/anti-aliased; the evening cards are LPC-derived sheets by
other authors (median `aa` **0.0121**, `ramp` 0.0010) and went 27 of 34 soft. A
30x gap in the instrument between two batches of one source is a mixture, not
drift - and `groupprop` finds the seams: `andi` 39/39, `Amon` 28/28 and
`Carlos Alface` 19/19 never `hard pixels`, over 730 images between them.

**The next settled group is `pixelgpt`**: 9 of 9 `hard pixels`, lb 0.72 against
0.392, over 19,964 images. It clears already; ~20 more cards would take it to
29/29 and lb 0.90, which is what `hf:lpc-4view` has. `pixel_scale = x5` is
11/11 (13,135 images) and is probably the same fact - a nearest-neighbour
upscale cannot have in-between tones.

## 14bo. `images.sheet` is stale on all three of its values, and the group entry 38 called free is the one that costs 184,000 rows (2026-09-09)

Entry 38's sample, with the control it did not ask for. `probes/sheet_redo.py`
replays `groups.verdict` - the decision `run()` acts on, factored out of it so
a sample does not have to pay the pass's writes - over 1,000 rows drawn from
each verdict class of the 222,800 images the § 14bd re-clean rewrote, and then
over 1,000 drawn the same way from rows the repair did **not** touch. The
second arm is the whole point: a flip is only the repair's if the detector
would not have flipped anyway, and `_plausible`, `_weak` and `SHEETNESS_MIN`
have all moved since these verdicts were written.

**The detector reproduces itself on pixels that did not change.**

| class (control, n=1000) | unchanged | -> sheet | -> suspected | -> not |
|---|---|---|---|---|
| `sheet` (71,778) | **1.000** [0.996, 1.000] | - | 0 | 0 |
| `suspected` (2,320) | 0.909 [0.889, 0.926] | 0.074 [0.059, 0.092] | - | 0.017 |
| `not` (360,033) | 0.996 [0.990, 0.999] | **0** (ub 0.004) | 0.004 | - |

**On the repaired rows it does not.** Same code, same seed, same sample size;
the `sheet` sample is 58% of that whole group:

| class (repaired, n=1000) | unchanged | -> sheet | -> suspected | -> not |
|---|---|---|---|---|
| `sheet` (1,728) | 0.721 [0.692, 0.749] | - | 0 | **0.279** [0.251, 0.308] |
| `suspected` (5,602) | 0.026 [0.017, 0.038] | **0.448** [0.417, 0.479] | - | 0.526 [0.495, 0.557] |
| `not` (64,520) | 0.845 [0.821, 0.867] | **0.147** [0.126, 0.170] | 0.008 | - |

Every cell that matters is outside its control interval by an order of
magnitude, so the column is stale in all three directions, not just the one the
entry expected. The negatives are the entry's hypothesis confirmed with a
bound: a canvas quantised to one colour has no lattice to find, and 14.7%
[0.126, 0.170] of the repaired negatives have one now against 0/1000 on
untouched pixels.

**The entry's arithmetic on the group sizes was off by the cells.** Its
215,470 negatives are 150,949 cells and 64,520 top-level images; `redo`
excludes cells by parentage, so only the 64,520 are ever examined. `sheet` and
`suspected` are unchanged at 1,728 and 5,602. (406 rows in the control are
*cells* carrying `sheet > 0`; parentage excludes them too, and they are not
this entry's problem.)

**And the cost is inverted.** Entry 38 booked its bill against the 1,728
positives - 22,360 cells to retire, ~26,880 to re-create - and called the other
two passes free because "they cut nothing unless their verdict flips". They
flip:

| pass | rows | flip to sheet | raw grid cells implied |
|---|---|---|---|
| `not` | 64,520 | ~9,485 | **~183,700** |
| `suspected` | 5,602 | ~2,510 | ~80,400 |
| `sheet` | 1,728 | 482 *unsplit* (~6,400 cells retired, none created) | ~16,000 re-cut |

~264,000 raw grid cells is an upper bound - `split()` drops blank and repeated
cells before writing - but even at half yield this is **+13% rows on a
1,037,103-image corpus, every one of them re-pending `embed-image`, both
captioners, the merge and `attrs`**. The 22,360 cells the entry was weighing
are the small number in the table.

**What the positives' re-cut actually buys is mostly nothing.** Of the 721
sampled sheets that are still sheets, 508 cut on the same grid dimensions and
213 on different ones - but the same measure reads 871/129 on the *control*,
where the pixels did not move, because the yardstick is `max(row)+1` over the
cells on disk and a dropped trailing blank row reads as a smaller grid. Real
re-grids are the 29.5% against that 12.9% floor, so roughly one sampled sheet
in six genuinely cuts differently and the rest would be retired and re-created
identically, losing their captions and vectors for it.

**The new sheets are not being decided by geometry alone, which was the
worry.** `embed-image` has refilled far enough that **0 of the 595 sampled
flips-to-sheet had no vector** - so `sheetness()` voted wherever it was asked.
It is asked on the weak lattices, and those are 53 of 147 (36%) in the
negatives group and 5 of 448 in the suspects. A 1xN or 2x2 lattice passed on a
0.02 zero-shot margin is exactly the shape `_plausible`'s docstring lists as
the detector's remaining failure mode (a banner, a comic strip, a poster
collage), and 36% of a 9,485-row pass is ~3,400 sheets riding on it. **That
precision is unmeasured and it is the only thing between this pass and a
five-figure count of cut-up artworks**, which the module's own trade calls
worse than every sheet it misses.

**So the order flips too.** The 482 positives that stop being sheets are pure
subtraction - cells cut from a parent that is not a sheet, retired through
`ingest.retire`, nothing ingested - and they are the one part of this that is
cheap, reversible and unambiguously right. Everything that *creates* rows waits
on a hand-checked precision estimate for the flips to `sheet`. Naming the exact
rows costs one dry pass: `verdict` over all 222,800 at the sampled rate
(4s/1000 on `sheet`, 11s/1000 on `not`) is **~15 minutes of one core** and
turns `--redo --where` from a class-wide sweep into a list of ids.

## 14bp. The census confirms the sample to within a point, and the subtraction is booked: 483 sheets, 7,528 cells retired (2026-09-09)

§ 14bo priced entry 38 from three 1,000-row samples. `probes/sheet_dry.py` then
ran `groups.verdict` over **every** repaired top-level row - 71,850 of them,
not the 222,800 the entry quoted, because 150,954 of the repaired rows are
cells and `redo` excludes those by parentage - and wrote the flips to a csv.
**453 seconds of one core with 8 decode threads**, half the 15 minutes the
sample's rate implied.

| was | becomes | rows | census | sampled (§ 14bo) |
|---|---|---:|---:|---:|
| `sheet` (1,728) | not a sheet | 482 | 27.9% | 27.9% |
| | `SUSPECT` | 1 | 0.1% | - |
| | still a sheet | 1,245 | 72.0% | 72.1% |
| `suspected` (5,602) | a sheet | 2,401 | 42.9% | 44.8% |
| | not a sheet | 3,078 | 54.9% | 52.6% |
| `not` (64,520) | a sheet | 9,426 | 14.6% | 14.7% |
| | `SUSPECT` | 625 | 1.0% | - |

Every class lands inside its sampled interval, which is what a correct sample
is supposed to do and is worth recording: the three exact intervals in § 14bo
were not wide, and the decision they gated was the right one to take on 3,000
rows rather than 71,850.

**The subtraction is done.** `pad split --redo` over the 483 ids that stop
being sheets: **7,528 cells retired** through `ingest.retire`, taking 15,659
captions with them, corpus 1,037,094 -> 1,029,566. Nothing was created and
nothing was deleted - `pad restore` reverses all of it. 482 rows are now
`sheet=0` and one is `SUSPECT`.

**The re-cut is 388 rows and most of that is measurement floor.**
`probes/sheet_regrid.py` compares each surviving sheet's proposed grid against
the cut on disk: of the 1,245 that stay sheets, **857 propose the grid they
already have and 388 propose a different one**. The control sample put the
floor of that comparison at 129/1000 (`dims()` reads the cut from surviving
cells, so a cell `split()` dropped as blank reads as a smaller grid), so ~163
of the 388 are that artefact and the real re-cut is **~225 rows**. Booking all
388 costs the cells of ~163 sheets their captions and vectors for a cut that
would come back identical.

**What is still unmeasured is unchanged by the census**: the *precision* of the
11,827 flips to `sheet`, 9,426 of which come from the negatives group where 36%
of the sampled new sheets are `_weak` lattices decided on a 0.02 `sheetness`
margin. A flip rate confirmed to a tenth of a point is still not evidence that
a flip is right, and this pass would cut ~264,000 raw cells out of artworks on
the strength of it.

## 14bq. Entry 38's gate has an instrument: `/cuts` asks the precision question one image at a time (2026-09-09)

§ 14bp left the entry gated on a number nothing could produce: the *precision*
of the 11,827 flips to `sheet`. `/cuts` is that instrument. It is a queue over
the census csv (`probes/sheet_dry.py` now writes it into the store beside
`prerepair.db`, because a judging queue that lives in `scratchpad/` is one `rm
-rf` from an empty page), one image per card, with the proposed cut drawn where
the detector found it by `groups.overlay` - a strip of frames and a banner are
the same picture until the gutters are drawn on them.

**No new DDL.** The answers go into `attributes` under `sheet_cut`, which is
already the human answer key and is counted everywhere `WHERE attr IN
(facets.ASKED)`, so a foreign attr changes no other deck. A migration here
would have been minutes of exclusive lock over 1.03M rows to store 100 answers.

The page reports, per group, precision with its **exact binomial lower bound**
and then the number the decision is actually made on: **(1 - bound) x the group
size**, how many artworks a booked pass would cut into cells if the true rate is
as bad as the sample still allows. `unclear` is recorded and excluded from the
denominator - it is the reviewer saying the question was not answerable, and
counting it either way answers for them.

What the queue already says without a single answer in it, from the census:

| flips from | rows | raw cells | weak lattices |
|---|---:|---:|---:|
| `suspected` | 2,401 | 78,878 | 31 (1.3%) |
| `not a sheet` | 9,426 | 189,037 | 3,222 (34.2%) |

267,915 cells against the ~264,000 estimated from the sample, and the weak
share confirms the sampled 5/448 and 53/147 on the full set. The two groups are
different questions and the cheap one is visibly the suspects.

## 14br. The gate is answered: 261 hand-judged cuts, zero artworks, and the weak lattices are 62/62 (2026-09-09)

Entry 38's yardstick, asked in `/cuts` (§ 14bq) and read off `attributes.sheet_cut`:

| flips from | judged | this is the cut | wrong lattice | an artwork | precision | 95% lower | rows wrong | artworks cut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `suspected` | 54 | 53 | 1 | 0 | 0.981 | 0.901 | <= 237 of 2,401 | **<= 159** |
| `not a sheet` | 207 | 207 | 0 | 0 | 1.000 | 0.982 | <= 166 of 9,426 | **<= 166** |
| pooled | 261 | 260 | 1 | 0 | 0.996 | 0.986 | | **<= 166 of 11,827** |

**Not one of the 261 was a drawing.** The single miss is #2122786 - really a
sheet, proposed 6x13, cells holding more than one sprite - which the fourth
answer exists to separate, because junk cells are a re-cut and a drawing cut
into 78 pieces is not.

The stratification is the part worth quoting. Entry 38 named the risk as the
`_weak` lattices - 1xN strips and 2x2s that pass on a 0.02 `sheetness` margin
rather than on geometry, 34.2% of the negatives group - and the hash-ordered
queue drew 62 of them (60 negatives, 2 suspects) at a rate matching the
population's. **All 62 were sheets.** The embedding veto is doing the job the
detector's design assigns it, and the weak share is not a reason to hold the
negatives back.

So the trade the module is built on - a missed sheet is recoverable, an artwork
cut into 30 strips is garbage forever - is priced at **at most 166 artworks in
11,827 rows, and the point estimate is zero**. What remains against booking is
not precision: it is that 267,915 cells re-pend `embed-image`, both captioners,
the merge and `attrs`, on a backlog already 41h deep on `attrs` alone.

The 261 answers do not expire with the entry. They are the first human answer
key for sheet detection itself, on rows the detector's own uncertainty
selected, and any change to `_grid`, `_weak` or `SHEETNESS_MIN` can be scored
against them for free.

**Booked the same day.** `pad split --redo` over the 11,827 ids: **11,826 cut
into 150,664 sprites**, 0 left suspect, one row the recomputed verdict no
longer calls a sheet. The census' 267,915 was the raw lattice count and
`split()` drops the blank and repeated cells, so **the real yield is 56% of
it** - the number to use for the next estimate. Corpus 1,029,566 -> 1,180,230
(+14.6%, not the +26% the entry priced), cells 523,585 -> 674,249. Six minutes
of one core with the pipeline stopped; reversible by `pad restore`.

## 14bs. The re-grid queue is an instrument, and scoping it right took it from 5,842 rows to 388 (2026-09-09)

Entry 38's remainder needed a question `/cuts` could not ask: not "is this a
sheet" but "is the proposed cut better than the one already on disk", which is
two grids and not one. `/cuts?q=regrid` is that deck - the cells as they exist
laid back out at their own `(row, col)` beside `groups.overlay`'s proposal,
one answer per image into `attributes` under `sheet_regrid`, and the readout
is `wasted re-cuts` (the share landing on the grid already there) against
`worth cutting` (its exact lower bound over the queue).

**The cut on disk cannot be drawn as a grid, so it is drawn as its cells.**
`split()` stores `meta.cell` and never the boxes it cut on, and the pixels that
grid was computed from were overwritten by the § 14bd re-clean - so there is no
"old grid" to overlay. The cells themselves are the honest half anyway: they
are exactly what a re-cut retires, and a gap in the mosaic is a cell `split()`
dropped as blank or repeated, which is the same floor `dims()` reads too small.

**Re-running the probe against the corpus the re-cut had just changed said
5,842 rows, and 5,454 of them were an artefact of asking.** `probes/sheet_regrid.py`
compares every still-a-sheet row whose pixels the repair changed - and after
§ 14br that set includes the **11,826 sheets `pad split --redo` had just cut**.
This detector cut those from these pixels minutes earlier, so a proposed grid
differing from `dims()` there is the dropped-blank floor by construction and
nothing else. Excluding them reproduces § 14br's population exactly: **1,245
still sheets, 857 proposing the grid they have, 388 proposing another one**,
7,795 cells at risk. The scoping predicate is now in the probe, with the count
it costs to omit.

## 14bt. `/pairs` can now draw uniformly, which is the only draw entry 16's rate can be read off (2026-09-09)

The 12% of automatic retirements that were not duplicates at all (§ 14bk) was
measured on a deck that draws *at* the veto by construction: the strongest
surviving pairs interleaved with one retirement per keeper. That is the rate
where the threshold is weakest, and quoting it as the pass's rate is the
mistake. `/pairs?draw=uniform` draws every retirement in a fixed permutation -
one row per retired *image*, not one per keeper - and the page reports "not a
copy" and "not a duplicate at all" over that draw with exact intervals, beside
the boundary numbers to compare against.

A fixed permutation of `rejects.rowid` rather than `ORDER BY random()`: an
audit accumulates over days and restarts, and a fresh random draw each time
makes the sample the process's rather than the corpus's. The two decks share
`pair_items`, `agreement()` and the verdict table, so the audit costs the
population and nothing else; it starts at n=0 because none of the 166 stored
verdicts was drawn this way.

## 14bu. Entry 41's tall fact table is 20.3M rows, 0.5 GB and one minute of insert (2026-09-09)

The entry proposes `image_facts` for the four shapes "what is true about this
image" lives in, and its scariest input had never been priced: wd-tagger's tags
are a comma list on 1.03M `captions` rows, so "the tag table falls out for free
as `attr='tag'`" is a claim about tens of millions of rows.
`probes/facts_sizing.py` puts 20,000 images through the entry's own DDL in a
scratch file and weighs the result.

| source | rows / 20k images | corpus-wide |
|---|---|---|
| wd-tagger (`attr='tag'`) | 279,606 | 16.5M |
| `stats.dither` / `aa` / `notpix` | 53,839 | 3.1M |
| siglip2 (`image_probes`) | 10,523 | 0.6M |
| `attrs` columns | 600 | 0.04M |
| human (`attributes`) | 55 | 0.003M |

**20.3M rows, 0.5 GB, and the insert alone is one minute** - against a 31 GB
store, so the storage objection to the tall form does not survive being
measured. Every read the new shape has to serve takes an index on
`(attr, value, image_id)` or the primary key, checked with `EXPLAIN QUERY PLAN`
before any DDL runs on the store (§ 13c is what skipping that costs): one
image's facts is a primary-key search, a stage's pending predicate and a single
tag's images are covering-index searches, and the **tag histogram `image_tags`
cannot express at all today is 2 ms over 279,606 tag rows**.

**The sampling constant matters and that is a finding in itself.** Drawn with
`(id * 2654435761) % 1000003` - the permutation `/label`, `/pairs` and `/cuts`
all draw from - a 1.7% sample carried **1,667 of the corpus's 2,564 human
answers**, because the labelled images *are* the small-hash head of that
permutation. Any probe sampling this corpus for something the decks have
touched needs a different constant, or it prices the labelled fraction 40x too
high.

## 14bv. One call does not replace four stages: it is 12 points of subject worse, twice (2026-09-09)

Entry 40 proposed collapsing `caption-florence2` + `caption-joycaption` +
`artist-focus` + the merge into one sighted qwen3-vl call, on the argument that
`attrs` exists to reconcile describers that disagree and qwen3-vl already
outranks all of them (§ 2d). `probes/onecall.py` is the kill-gate the entry
shipped with: three arms on the same images, scored with `bench.subject_hit` at
BUDGET=12 against the 866 hand-written `gt-opus` subjects, read as the *paired*
bootstrap difference.

| arm | n=100 | n=300 |
|---|---|---|
| `merged` (the incumbent, no calls) | 0.4600 [0.3600, 0.5600] | **0.4633 [0.4067, 0.5200]** |
| `onecall` (sighted) | 0.3500 [0.2600, 0.4500] | 0.3400 [0.2867, 0.3933] |
| `blind` (no artist text) | 0.3500 [0.2600, 0.4400] | 0.3933 [0.3367, 0.4500] |
| **`onecall - merged`** | -0.1100 [-0.2200, +0.0000] | **-0.1233 [-0.1833, -0.0633]** |
| `onecall - blind` | +0.0000 [-0.1000, +0.1000] | -0.0533 [-0.1067, +0.0033] |

**The gate is resolved and it says no.** The paired difference is below zero on
both runs and its whole interval is below zero at n=300: the collapsed stage
loses **12.3 points of subject hit rate**, which is a quarter of what the
incumbent scores and eight times the ±0.015-scale differences the same
instrument was asked to resolve elsewhere. The pilot at n=100 already had the
sign and the magnitude - 40 minutes of card total for both, against the day of
building plus a corpus re-caption pass the entry was gated on. The four stages
stay.

**And the artist's text did not help inside the single call.** `onecall - blind`
is -0.0533 [-0.1067, +0.0033] - if anything the *sighted* arm is worse, and the
interval excludes any gain above +0.003. `attrs.ARTIST_FIRST` earns its keep
above the align gate (§ 2f), where a scored phrase is either trusted or
demoted; pasted into a describer's prompt with nothing checking it, it is at
best free. That is also the answer to the entry's second question, stage 11:
whatever `artist-focus` is worth, it is not worth it *inside* a collapsed call.

## 14bw. 15,623 cells were cut from pixels that no longer exist, and the grid queue only covers a third of the sheets they sit under (2026-09-09)

`groups.run` cuts a sheet from the **parent's `clean_path`** (`pad/groups.py:513`)
and writes each cell as its own PNG. So the old cleaner's damage is baked into
the cell file, and the cell's own clean stage — which runs on that file, not on
the parent — cannot undo it. A cell cut before its parent was repaired by the
§ 14bd re-clean is stale *in the pixels*, and the caption and vectors computed
from it are stale with it. This was found by hand at `/cuts?q=regrid`: cells
that were blurred past recognition next to a parent that reads clean.

`probes/cells_stale.py` dates every cell file against its parent's
`clean_path` — mtime, not the grid, because the question is "were these pixels
overwritten after the cut", which is exactly what an mtime comparison is:

| | cells |
|---|---|
| cells in the corpus | 595,312 |
| **cut before the parent was repaired** | **15,623** (2.6%) |
| cut after | 579,689 |
| file missing | 0 |

They sit under **1,318 sheets**, and everything derived from them is derived
from the damaged pixels: 15,623 captions, 15,623 image vectors, 12,995 of them
placed in a variant family, 7 `attributes` answers.

The reason this matters to entry 38 is the overlap, which is lopsided:

* **378 of the 388** rows in the re-grid queue have at least one stale cell.
  Grid disagreement and pixel staleness are nearly the same rows *in that
  direction* — unsurprising, since `dims()` reads the grid back off cells the
  damaged clean produced.
* But those 378 sheets hold only **1,808** of the 15,623 stale cells. The
  other **940 sheets** are stale in the pixels and *agree* on the grid, so
  nothing in `/cuts?q=regrid` will ever propose them.

So the entry-38 pass, gated on grid precision, repairs at most a third of the
sheets that need repairing, and the yardstick it is gated on does not measure
the larger half. The two are separate passes: a lattice fix, and a re-cut of
every sheet in `cells_stale.csv` regardless of grid.

The cheap repair — overwrite the cell PNGs in place, keeping the rows, since
`split()` writes a deterministic `{id}_{r}_{c}.png` and `ingest.add` returns
`None` for a path it already holds — **does not apply here.** The damage is not
cosmetic; the affected cells are unrecognisable, so their captions and vectors
are answers about different pictures and have to go. That is `--redo`'s retire
path, and the 15,623 captions and vectors above are its bill.

## 14bx. The re-cut is done: 1,328 sheets, 15,623 stale cells retired, 18,970 cut from the repaired pixels (2026-09-10)

The pass § 14bw asked for, run over the union of both problems rather than
either alone — every sheet with a stale cell (1,318) plus every row of the
re-grid queue (388), which overlap to **1,328**. Deliberately over-inclusive:
the 331 re-grid rows nobody had judged are in, and so are the 4 judged **keep**
— all four are stale in the pixels, so the lattice verdict does not spare them.

`pad split --redo` over that list, pipeline stopped, 4 minutes:

```
1328 examined, 1327 sheets cut into 18970 sprites, 1 suspected sheets left whole
```

| | |
|---|---|
| cells before | 15,623 |
| cells after | 18,970 |
| corpus | 1,180,230 → 1,183,577 |
| stale cells remaining (`probes/cells_stale.py`) | **0** of 598,659 |

The new cells carry **new ids** (2,598,754–2,617,723) and are empty: 0 captions,
0 vectors, 0 cleaned. That is the point of doing it through `--redo` rather
than overwriting the cell files in place — the old captions and vectors were
answers about blurred, unrecognisable pictures, and re-using the row would have
kept them. The 15,623 old rows are out of `images` and in `rejects` under
`unsplit: parent is not a sheet`, files intact, `pad restore` away.

**The hand-judged lattice bound, at the point the pass was run:** 57 answers,
**53 recut / 4 keep** = 0.930, exact 95% lower bound **0.830**. The ~40% waste
§ 14br predicted from `dims()`' dropped-blank floor did not appear — the floor
exists, but it is not what drives this queue, and re-cutting all 388 was the
right call even priced on the lattice alone.

One wrinkle worth knowing: `rejects.path` is the primary key and these paths
had been retired once before (the 2026-09-09 `--redo`), so a re-retired cell
keeps its **first** `at` and meta. Counting "what did this pass retire" off
`rejects.at` gives 33, not 15,623; count it off `images` instead.

## 14by. The uniform draw is worse than the boundary, not flatter: a third of the retirements are not copies (2026-09-10)

Entry 16's yardstick, off 113 hand cards drawn by `/pairs?draw=uniform` — one
row per retired *image*, in a fixed permutation of `rejects.rowid`, over all
417,268 automatic retirements rather than the ones sitting on the veto.

| draw | n | not a copy | not a duplicate at all |
|---|---|---|---|
| uniform (the pass) | 113 | **0.327** [0.242, 0.422] | **0.159** [0.097, 0.240] |
| boundary (§ 14bk) | 92 | 0.152 [0.086, 0.242] | 0.109 [0.053, 0.191] |

The entry expected the uniform rate to come in flat or lower — the boundary is
where a threshold is weakest by construction. It is **twice** the boundary rate
on "not a copy", and the intervals only touch (uniform lower bound 0.242,
boundary upper bound 0.242). So the veto's misses are not a boundary effect,
and § 14bk's 12% was an *under*-statement of the pass rather than an
over-statement of it. Counts behind the uniform row: 76 `copy`, 19 `recolour`,
14 `different`, 4 `frame`.

**`rejects.relation` — what `variants.audit` proved about each retirement — is
the axis that sorts them.** The same 113 cards, split by it:

| `relation` | rows in corpus | cards | not a duplicate at all |
|---|---|---|---|
| `copy` | 126,830 | 44 | **0.000**, 44 of 44 copies |
| `moved …` (no exact answer) | 189,794 | 62 | 0.226 [0.129, 0.348] |
| `different canvas` | 12,930 | 7 | 0.571 [0.184, 0.901] |
| NULL (keeper itself retired) | 87,714 | 0 | unauditable |

The proved half of the audit is exactly right and the unprovable half is where
everything went wrong. `agreement()` says the same from the other side: 99 of
99 `copy` and 38 of 38 `recolour` cards agree with `variants.relation()` (lower
bounds 0.963 and 0.907, both still short of `dupes.BAR`), and the only
off-diagonal on a proved class is one `recolour-merged` card answered `copy` -
which the code has proved is impossible, so it is a slip of the mouse, not a
bug.

## 14bz. The retirements were the old cleaner's: unrelated drawings at cosine 1.0000, 0.8673 once cleaned properly (2026-09-10)

`different canvas` retirements do not look like near-misses when you open
them - they are two unrelated pictures. 80 sampled pairs sit a **median 26
phash bits** apart, against 0 for the `copy` class and 2 for `moved`; 71% are
12 bits or more, which is two images drawn at random.

The cause is not the veto. `pad dupes --apply` ran once, on **2026-08-31**, and
every one of its 417,268 retirements was decided by a cosine over `derived/`
PNGs written by the `detect_scale` of § 14bd - the flat-block quantile that
wiped the artwork out of a fifth of the corpus. Two unrelated drawings whose
cleaned files are both blank are one vector. `probes/dupes_reclean.py` cleans
both originals of a sampled pair with each cleaner in turn (the old one loaded
out of git at `3872431^`, not paraphrased) and embeds on the CPU:

| `relation` | n | cleaner of 2026-08-31 | today's cleaner |
|---|---|---|---|
| `different canvas` | 60 | median **1.0000**, 98.3% ≥ VETO | median **0.8673**, **13.3%** ≥ VETO |
| `moved …` | 80 | median 0.9951, 95.0% ≥ VETO | median 0.9919, **60.0%** ≥ VETO |
| `copy` (control) | 60 | — | median 1.0000, 100% ≥ VETO |

Median 1.0000 between pictures 26 phash bits apart is the whole finding: the
old cleaner did not merely blur them, it rendered both sides to the *same*
image. The `copy` control is what makes the probe readable - 60 of 60 still at
1.0000 says the instrument separates the classes rather than disliking
everything it is shown.

**What that prices.** Of the 329,554 audited retirements, today's pixels would
spare 0.867 [0.753, 0.941] of the `different canvas` rows and 0.400 [0.293,
0.515] of the `moved` ones: **~87,000 images, 26% of the audited pass**, on top
of which the 87,714 NULL rows cannot be measured at all because their keeper
has since been retired too.

**The live table still holds those cosines.** `clean.run` drops the vector,
`stats`, `align` and the variant signatures when it rewrites an image's
pixels - but `dupes.cos` is a dot product of that dropped vector, and
`veto`'s pending set is `cos IS NULL`, so nothing ever recomputed it. A
`pad dupes --apply` run today would repeat 2026-08-31 out of the stale column.
Fixed in `clean.run` (one `UPDATE dupes SET cos=NULL WHERE a=? OR b=?`, two
index seeks per rewritten row, `tests/test_clean.py::test_pool_run`), which
covers every future re-clean; the rows re-cleaned *before* the fix still carry
their stale cosine and want one `--veto` pass before anything reads the column
again.

## 14ca. The repair ran: 12,930 images back, 10,241,811 cosines re-scored on today's pixels (2026-09-10)

Both halves of entry 16's step 1 and 2, with the pipeline left running - neither
touches the card.

**The restore.** `pad restore --reason 'duplicate of %' --relation 'different
canvas'`, 12,930 rows, ~8 minutes at 26 rows/s (`ingest.add` re-extracts
features per file). **12,930 restored, 0 still rejected** - not one of them is
something today's ingest filter rejects on its own account. The corpus is
1,183,574 -> **1,196,504**, and the restored rows pend the whole derived chain
behind them. What the restore costs to reverse is worth knowing: `ingest.restore`
deletes the `rejects` row, so the `relation` the audit wrote and the keeper the
reason named are gone from those 12,930 rows - re-retiring them is possible,
recovering *which* keeper displaced them is not.

**The re-score.** The whole `cos` column, not a scoped subset: nothing records
which rows were re-cleaned before `clean.run` learned to null it, and the
current `emb_image` is entirely post-re-clean (embed-image pending was 0), so
re-scoring everything is the only reading that is uniformly correct.

| | |
|---|---|
| pairs | 10,241,811 |
| null out, chunked at 200k | 7s |
| load the 1.19M x 1152 fp16 matrix (CPU) | 56s |
| score | 207s |
| `cos IS NULL` after | 0 |
| `cos = -2` (no vector to compare) after | 0 |

Priced on a 200k slice first, as a kill-gate should be: 60s for the slice of
which 56s was the one-time vector load, so the marginal rate is ~50k pairs/s
and the whole table is minutes, not the hours the row count suggests.

**What the fixed pixels now propose: 25,569 pairs at or above VETO** (12,546
`dhash`, 12,774 `phash`, 249 `sha256` - the last are duplicates by definition).
Every one of them is a pair the *old* cosine put below the cut, because
`dedupe` deletes the rows of everything it takes. **No `--apply` was run**: by
§ 14by the `moved` class wants judging on the re-scored table first, and the
12,930 restored images carry no `dupes` rows at all until a hash pass proposes
them again.

## 14cb. The offline suite grabbed the card again, one line below where that was fixed (2026-09-10)

`test_ingest_and_dupes` died of `CUDA error: out of memory` during the entry 16
work, with the card at 11.6 GB of 12.3 — the same failure `dupes.vectors` and
`chunk_sim` were written for, and the same rule broken: the offline suite must
run while a caption job is up, because that is when the dev loop is needed.

The guard was around the matmul only. Both callers then ran a `topk` over the
3.4GB fp16 result *one line outside the try* - and `outliers.knn_mean` a
`.float()` before it, doubling the matrix - so the allocation that actually
failed was never guarded. `chunk_sim` now takes what to do with the matrix and
runs it inside the retry; both callers pass their post-step. 200 tests pass
with the card at 11.6 GB.

The lesson is the one § 14bd's fix also carries: a guard belongs around the
*peak*, and the peak of a similarity pass is not the matmul that produces the
matrix but the reduction that reads it.

## 14cc. The stack was updated end to end, and neither half paid: llama.cpp is 2.7% slower, the venv is flat (2026-09-10)

Two upgrades priced on the same card window, both with a fallback kept: 76
commits of llama.cpp, and every Python dependency to its newest release.

**The serving build was never the 299-behind one.** `git rev-list --count` in
`/home/juli/llama.cpp` says 299 because that repo was retired at § 14q;
`scripts/llama-server-logged.sh` has pointed at `/home/juli/llama.cpp-head`
since, which was 427291b and **76** behind. It also already carries the
`qwen3.8` arch — `qwen-heavy` serves a Qwen3.8-27B with an mmproj today — so
nothing was blocked on a rebuild for architecture support.

**The rebuild is a regression.** `build-new` at e5a8d43 (build 376) against
`build` at 427291b (build 300), same flags, 300 rows of `pad attrs` each
through a hand-started `llama-server` on 8091 with the config's own qwen3-vl
flags (`-ngl 99 -np 6 --kv-unified -c 12288 --cache-ram 0`, `taskset -c 0-7`):

| | prompt t/s (median) | gen t/s (median) | wall |
|---|---|---|---|
| 427291b | 2772.6 | **26.44** | 300 rows in 124s = 145.2 rows/min |
| e5a8d43 | 2755.5 | **25.72** | 300 rows in 131s = 137.4 rows/min |

Generation is **-2.7% [-4.3%, -0.8%]**, bootstrapped over the 300 per-request
`print_timing` lines, and the CI excludes zero. The wall-clock gap is larger
than that because the two draws differ in prompt length (median 394 vs 420
tokens), so it is read within bands instead: **-3.2% in 350-450 tokens**, which
is 75% of attrs traffic, and +0.8% in the 600+ tail, where n is 50.

So the live binary stays 427291b. `build-new` is left in place, built and
tested, because the switch is one line in the wrapper the day an architecture
we want lands upstream — and because a rebuild is 40 minutes that nobody should
pay twice. The only build failure was the optional web-UI tarball (`dist.tar.gz
from b376`), which the API path does not use.

**The dependency upgrade is free and it is also nothing.** torch 2.13.0 ->
2.14.0, transformers 5.15.1 -> 5.17.0, triton 3.7.1 -> 3.8.0, torchvision,
accelerate, timm, huggingface-hub, numpy and the whole `nvidia-*` set. 184
offline tests pass. `probes/embedrate.py`, two runs per stack:

| stack | `embed-image` | full re-embed |
|---|---|---|
| torch 2.13.0 / transformers 5.15.1 | 56.9, 56.7 img/s | 5.79 h |
| torch 2.14.0 / transformers 5.17.0 | 57.1, 57.0 img/s | 5.76 h |

**+0.4%, against a within-stack spread of 0.2%** — three minutes off a 5.8-hour
pass, i.e. nothing, and a seventh of what a *wrong* llama-swap flag was worth on
the caption server on this same scale (85 -> 200 img/min, § 14f). The card sat
at 88% and 173-174 W in every run, so this is a rate with its utilisation
beside it and not a hidden CPU stall. The first reading of the old stack was
56.1 and it was the cold one; two runs per stack is what made the 1.8% it
implied disappear.

The upgrade is kept anyway, because it is **vector-identical**, which is the
only thing that could have made it expensive. `probes/depshift.py` re-encodes
256 corpus images through SigLIP2 on each stack and compares:
**min cosine 1.000000** over 256 images, p50 1.000000. Had it moved, five
thresholds calibrated on `emb_image` (`notpix`, `dupes`, the outlier scores,
sheetness, `align.GATE`) would have moved with it, silently, with no error
anywhere — which is why that probe runs before the decision and not after.

Fallbacks, both kept: `/home/juli/llama.cpp-head/build` is the live 427291b
build (its `RUNPATH` is an absolute path into `build/bin`, so a *copy* of that
directory is not a fallback — it would load whatever libraries end up at the
original path, and one was made and deleted for exactly that reason), and
`/home/juli/.venv-pad-bak-torch213` is a working torch-2.13 venv that runs
in place (`/home/juli/.venv-pad-bak-torch213/bin/python probes/embedrate.py`)
without being moved back over `.venv`.

## 14cd. Five candidates measured on their own task: one tie that is a size flip, four losses, and a block that was already lifted (2026-09-10)

Every model in docs/model-research.md's two live lists, run on the slot it was
proposed for rather than argued about from its card. Nothing here is a new
metric: slot 1 is `pad bench embed`, slot 4/5 is `pad bench caption --set opus`
and `merged` through `attrs.run(blind=True)`, slot 7 is `pad verify`'s negative
control on the same 200 `opus` rows SAM3 was gated on.

**The headline is the one that is not a rejection.** Eagle2.5-8B ties the
incumbent captioner pooled and **beats it by +0.114 [+0.023, +0.205] on sprites
drawn below 32px**, which is the slice `attrs.rank()` exists for - and loses by
the same margin above it. § 2d's size flip, on a fifth model.

### What each one scored

Slot 1, `pad bench embed`, 500 pixelgpt sprites and the 154-sprite asset set,
cat@1 (GPU, pipeline stopped):

| | pixelgpt | assets | img/s | card | corpus pass |
|---|---|---|---|---|---|
| `siglip2` | **0.188** | **0.870** | 30.1 | 59%, 112 W | 11.2 h |
| `wemm` (WeMM-Embedding-2B) | 0.128 | 0.851 | 19.5 | 66%, 135 W | 17.3 h |
| `siglip2+wemm` | 0.172 | 0.909 | - | - | two passes |

Slot 4, subject accuracy at the 12-word budget on 200 `opus` rows (189 of them
carry a scorable subject), paired against the incumbent by
`probes/capgate.py`:

| | subj@12 | d vs `qwen3-vl` | <32px | >=32px | img/min | card |
|---|---|---|---|---|---|---|
| `qwen3-vl` (8B Q8, llama-swap) | **0.376** | - | 0.227 | **0.505** | ~200 (§ 14f) | - |
| `eagle2.5-8b` | 0.365 | -0.011 [-0.079, +0.058] | **0.341** | 0.386 | 67.7 | 89%, 178 W |
| `joycaption` | 0.296 | -0.079 [-0.153, -0.005] | 0.170 | 0.406 | 251.8 | 62%, 123 W |
| `qwen3.8-27b` (IQ2_XS) | 0.275 | -0.101 [-0.175, -0.026] | 0.205 | 0.337 | 40.8 | 87%, 182 W |
| `florence2` | 0.243 | -0.132 [-0.201, -0.069] | 0.170 | 0.307 | ~600 | - |

Slot 5, the same 200 rows merged blind, incumbent re-run on them afterwards so
the store keeps its own text:

| reconciler | subj | subj@12 | rows/min |
|---|---|---|---|
| `qwen3-vl` (incumbent, 6 in flight) | **0.487** | **0.444** | 117.3 |
| `qwen3.8-27b` IQ2_XS (1 in flight) | 0.487 | 0.365 | 22.9 |
| `spark-x2.5-4b` Q8_0 (1 in flight) | 0.381 | 0.259 | 82.4 |

Slot 7, `pad verify ... -n 200`, true subject against one stolen from another
image:

| scorer | AUC | 95% CI | pairs | decided |
|---|---|---|---|---|
| `cosine` (incumbent) | **0.8966** | [0.868, 0.923] | 200 | 1.000 |
| `cosine:siglip2` | 0.8917 | [0.863, 0.919] | 200 | 1.000 |
| `locate` (LocateAnything-3B presence) | 0.5025 | [0.500, 0.507] | 200 | **0.005** |
| `locate:area` | 0.5005 | [0.453, 0.547] | 200 | 0.875 |

### The five readings

**WeMM-Embedding-2B loses at slot 1, and the *reason* the ledger gave for
doubting it was wrong.** The entry priced it at "~5-7x so400m's per-image
cost"; measured on the same 500 images through the same batched path it is
**1.55x** (19.5 against 30.1 img/s), which would have been affordable - and
that is its *slow* path, since neither `causal_conv1d` nor
`flash-linear-attention` is installed and this is a hybrid-attention model
that says so on load, so 1.55x is a ceiling on its cost, not a floor. What
kills it is the score. Paired over items by `probes/embgate.py` (fp32 on the
E-cores, which reproduces the GPU run to a point - 0.186/0.130 against
0.188/0.128): **-0.056 [-0.090, -0.024] on pixelgpt**, an interval clear of
zero, and **-0.006 [-0.058, +0.045] on the asset set**, a tie with a
half-width of 0.05. It is beaten where the set is large enough to say so and
level where it is not. The concatenation is § 2b's shape for the third time -
**0.909 on assets (+0.026 [-0.019, +0.071]) and 0.166 on pixelgpt
(-0.020 [-0.048, +0.008]), i.e. never better than `siglip2` alone by more than
noise on one set and worse on the other** - so it is not a stack worth a
second corpus pass either. A VLM embedder needed two functions rather than a
branch: `embed.ADAPTERS` wraps the image in a chat template and reads
`.embedding()`, and everything else - the threaded prefetch, the nearest-
neighbour upscale, the bench - is the same code the incumbents run.

**Eagle2.5-8B is a tie pooled and a size flip underneath.** -0.011 pooled with
a minimum detectable difference of +-0.069 at these n, so pooled it says
nothing; inside the bands both intervals exclude zero. Below 32px it is
**0.341 against `qwen3-vl`'s 0.227 and `florence2`'s 0.170** - the slice where
the corpus's own captioner ranking is size-conditional, and where the whole
open question has been since § 2d. Above 32px it is -0.119 [-0.208, -0.030].
Cost: 67.7 img/min at 89% util and 178 W - saturating, not stalled - which is
299 h over the corpus and **10.0 h over the 40,498 rows that are actually
below 32px (3.3%)**. Two things it arrives with: NSCLv1, research/
non-commercial only, and it **cannot share this venv**.

**It took a sidecar venv to run at all, and that is a finding about the
checkpoint, not about us.** `nvidia/Eagle2.5-8B` is written against
transformers 4.57.1 and breaks four ways on 5.17: its `auto_map` names only
`AutoModel` (the ITT factory does not know its config); its own code pins the
SigLIP tower to `flash_attention_2` in the line that builds it, and flash-attn
publishes an sdist only; it never calls `post_init()`, so the loader finds no
`all_tied_weights_keys`; and its image processor imports
`DefaultFastImageProcessorKwargs`, which transformers 5 renamed to
`ImagesKwargs`. The first three are three lines in `caption.eagle`; the fourth
is not reachable from outside the import (the alias is set and the from-import
still misses it), so the model runs in `.venv-eagle` - `python -m venv` plus
`transformers==4.57.1`, with a `.pth` pointing at the main venv's
site-packages, so torch and everything else is shared and only transformers is
shadowed. `.venv-eagle/bin/python -m pad bench caption eagle2.5-8b --set opus`
is the whole invocation.

**One bug this found is not Eagle's.** `caption._hf_chat` decoded
`out[0][input_len:]`, and a remote-code `generate` may return **only** the
completion - Eagle's does. Every caption came back `''`, which reads exactly
like a model that captions nothing. Fixed in the function: slice only when the
output is longer than the prompt.

**Qwen3.8-27B-GSQ-RCO at IQ2_XS fits, stays coherent, and is the worst of the
three at both jobs it was proposed for.** 11.3 GB with the BF16 mmproj at
`-ngl 99 -c 8192`, all on the card, and the captions are well-formed English
("A snowflake. The image is a front-facing, pixel-art rendering dominated by
light cyan and black...") - so this is not a quantisation casualty. It is
-0.101 [-0.175, -0.026] behind an 8B at captioning and **0.365 against 0.444**
at merging, at a fifth of the merge rate. The corpus's size lesson holds on the
model axis too: the biggest model on the list is behind the smallest at the
job the smallest already does.

**Spark-X2.5-4B was never blocked.** The ledger says "blocked on `spark2_5` in
upstream llama.cpp"; that arch landed **2026-09-06** and § 14cc's `build-new`
(e5a8d43, 2026-09-10) already contains it - 39 hits for the string in
`libllama.so`. A fourth build of the same commit was started before that was
checked and thrown away: **40 minutes for a directory that already existed**,
which is what `docs/measured.md` is for. The model then serves and answers, and
loses: 0.259 subj@12 at the merge against the incumbent's 0.444, and 0.381
against 0.487 unbudgeted, so the gap is not the "The image is a..." preamble
alone. It is a reasoning model - with `enable_thinking` unset it puts the whole
answer in `reasoning_content` and returns empty `content` - and `attrs.ask`
already sends that switch, which is the only reason this measured anything.

**LocateAnything-3B is SAM3's result again, harder.** It returns a box for
**100% of true prompts and 99.5% of false ones**, mean area 0.51 of the image,
so its presence signal separates 0.005 of the pairs: AUC 0.5025 against the
whole-image cosine's 0.8966 on the same rows. Localisation carries nothing on
sprites - third instrument, same answer - and this one does not even carry
abstention. It shares Eagle's environment problem (it overrides
`_check_and_adjust_attn_implementation`, whose signature changed in
transformers 5) and ran in the same sidecar. 59.9 calls/min at 93% util, and
one verified tag is two calls.

### What was added to run this, and what it is worth afterwards

* `embed.ADAPTERS` - a challenger whose vector is not a dual tower's
  `get_image_features` registers a prep and a forward, and runs under the same
  prefetch. Two functions, no branch in `image_batches`.
* `caption.gguf` + `probes/serve-gguf.sh` - a GGUF challenger is served on
  :8099 by a llama-server the bench starts, so scoring one does **not** restart
  the llama-swap entry three live stages share.
* `pad bench` now prints **the rate and the card beside every score**
  (`bench.card`, `bench.rate`), because a score with no per-image cost cannot
  be acted on and a rate with no utilisation is not a measurement (§ 14f).
* `probes/capgate.py` - paired bootstrap of subj@12 against the incumbent, the
  minimum detectable difference at that n, and the split at 32px. It is what
  turned "Eagle ties" into "Eagle wins one band and loses the other".
* `probes/embgate.py` - the same, one slot up, over items.
* `verify.replay` - the SAM3 json-replay generalised, so `locate` and
  `locate:area` cost nothing to re-rank.

Four packages were installed for the candidates' own remote code and are
deliberately **not** in `pyproject.toml`, so `uv sync` drops them again:
`uv pip install decord requests` (Eagle's processor imports them, and
transformers checks the imports statically before it loads a line) and
`uv pip install opencv-python-headless lmdb` (LocateAnything's). Nothing in
`pad/` imports any of them.
