# The captioners, the merge, and the ruler they are scored on

Part of the measurement log; [the index](README.md) maps every section to its file. Append new sections at the end of the file whose question they answer, under the next free id, and correct an old one with a new one rather than editing it.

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
which is what `docs/measured/README.md` is for. The model then serves and answers, and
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

## 14ch. Eagle2.5's sub-32px lead holds at n=500 and mostly washes out in the merge: +0.037 [-0.005, +0.079] (2026-09-11)

TODO entry 42's two yardsticks, pipeline stopped. `pad bench caption` wrote
the 300 missing `eagle2.5-8b` captions and 19 `qwen3-vl` ones for the 500-row
`opus` draw, then `probes/capgate.py -n 500` paired them.

| | subj@12 | d vs `qwen3-vl` | <32px | >=32px |
|---|---|---|---|---|
| `qwen3-vl` | **0.396** | - | 0.257 | **0.510** |
| `eagle2.5-8b` | 0.388 | -0.008 [-0.052, +0.036] | **0.360** | 0.411 |
| `florence2` | 0.287 | -0.109 [-0.153, -0.063] | 0.210 | 0.350 |
| `joycaption` | 0.287 | -0.109 [-0.153, -0.067] | 0.154 | 0.395 |

477 scorable rows: 214 below 32px native, 263 at or above. Pooled, Eagle is a
tie inside a ±0.045 minimum detectable difference; **below 32px it is +0.103
[+0.037, +0.168]** and above it -0.099 [-0.156, -0.038] - § 14cd's split, at
2.4x the rows and with both intervals still clear of zero. Eagle wrote its 300
at **113.1 img/min, card at 90%, 178 W, 8.6 GB peak** (the bench's own line),
so the 40,498 rows below 32px are **6.0 h**, not § 14cd's 10.0.

**But the ensemble is what ships, and the merge takes most of it back.**
`probes/eagle_merge.py` re-merges the same 214 small rows blind twice - Eagle
left out (`PAD_ATTRS_SKIP`, what the pipeline runs everywhere else) and Eagle
ranked first in `attrs.SMALL_FIRST` with a description of what capgate
measured - and pairs `merged`'s subj@12:

| `merged` on 214 rows below 32px | subj@12 |
|---|---|
| Eagle ranked first | 0.369 |
| without Eagle | 0.332 |
| **paired difference** | **+0.037 [-0.005, +0.079]**, minimum detectable ±0.042 |

3m19s of card at 78-100%. The store was left holding the without-Eagle arm,
merged blind - as `pad bench caption merged` leaves every row it scores, not the
sighted merge the pipeline writes.
A +0.103 lead in the best single caption is a +0.037 lead after the
reconciler, and that is inside what 214 rows can resolve: **the most it can be
worth is +0.079 subject on the 3.3% of the corpus drawn below 32px**. That is
the number the stage-packaging cost - a second interpreter for transformers
4.57, or a GGUF nobody has made - has to be weighed against.

**Declined as a stage** (2026-09-11). The interval does not clear zero, and its
top is +0.003 corpus-wide. That does not buy ~5h of Eagle plus a re-merge of
every already-merged small row. Re-open it only with a merge difference whose
lower bound clears zero, which needs more hand-labelled sprites below 32px, not
more card.

## 14di. Entry 4: neighbour keywords lose to the merge wherever the quorum lets them speak (2026-09-15)

`probes/neighbours_gate.py`, the stage's own path in memory - `neighbors.topk`
(k=16, CPU) -> `texts` -> `keywords`, one text-only qwen3-vl call - on the 648
hand-written `opus` subjects; nothing written. 549 (0.85) have
>= `QUORUM` neighbour texts and reach the call; 457 come back with keywords.
584 calls/min at 94% of the card and 190W, 0 errors.

| where | n | keywords on | neighbours | qwen3-vl | florence2 | merged | neighbours - merged |
|---|---|---|---|---|---|---|---|
| all | 648 | 457 (0.71) | 0.416 | 0.453 | 0.357 | 0.580 | **-0.164 [-0.217, -0.114]** |
| at or above `align.GATE` | 647 | 456 | 0.414 | 0.452 | 0.355 | 0.579 | -0.164 [-0.217, -0.112] |
| below `GATE` (fires today) | 1 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | - |

subj@12 on the images that got keywords. **Promoting the source everywhere** -
keywords where the quorum agrees, `merged` elsewhere - is **-0.116
[-0.154, -0.079]** against `merged` alone.

* **As a primary source it is ruled out**: the whole interval sits below zero,
  and even qwen3-vl alone out-names it (0.453 against 0.416), so § 2g's 44.9%
  material is not reaching the extraction.
* **Where it fires today the probe is blind**: 1 of 648 `opus` subjects is
  below `GATE`, because the hand-written set was drawn from images the other
  sources describe. The last-resort role is neither confirmed nor refuted here;
  it stays as it is.
* **Cost** had it been promoted: 0.85 of images reach the call, 16.7h
  corpus-wide at this rate.

## 14dk. Entry 2: `<CAPTION>` names the subject as often at 1.6x the rate, and scores higher on align for being short (2026-09-15)

`probes/florence_task.py`: both task tokens over the 648 `opus` subjects with a
decodable file and a vector, in memory, 32 warm-up images unscored; subj@12
and the align cosine (`align.MODEL`'s text tower on the stored image vector)
paired by image against `<MORE_DETAILED_CAPTION>`.

| caption | subj@12 | align cos | words | ms/img | card |
|---|---|---|---|---|---|
| stored `florence2` | 0.330 | 0.1444 | 86 | - | - |
| `<MORE_DETAILED_CAPTION>` (today) | 0.330 | 0.1445 | 86 | 97 | 96% 185W |
| `<CAPTION>` | 0.330 | **0.1618** | 11 | **61** | 95% 193W |

The fresh detailed arm reproduces the stored captions exactly (subj +0.000,
cos -0.0000 [-0.0005, +0.0003]), so the corpus holds what this code writes.

* **Subject: equivalent within +-0.037** ([-0.036, +0.037]) - a third of what
  the merge earns on tier 0 (+0.111, § 12b). Not an equivalence at the
  merge's resolution.
* **The align cosine rises +0.0174 [+0.0144, +0.0205], and it is not evidence
  of a better caption**: the text tower reads 64 tokens, so an 86-word caption
  is truncated and diluted where an 11-word one is all subject. A switch would
  move every florence2 row's align score by about a sixth of `GATE` (0.109) -
  more rows would clear the gate for the same words - which is a recalibration,
  not a gain.
* **Rate**: 97 -> 61 ms/img, 1.6x. Corpus-wide that is 18.6h -> 11.7h, but the
  corpus already holds its florence2 captions, so the only saving on existing
  rows is none; a switch is a re-caption plus `align` and `embed-text` behind it.
* **The unmeasured half is the merge.** `attrs` reads the 86 words; whether it
  names subjects or colours worse from 11 is the yardstick a switch needs, and
  this probe does not ask it. Nothing changed.

## 14do. Entry 2: the merge names fewer subjects from `<CAPTION>`, -0.026 [-0.046, -0.008]; the detailed token stays (2026-09-15)

`probes/florence_merge.py`: the 648 `opus` subjects with a florence2 row, the
shipped `attrs.PROMPT` built blind, then the same prompt with its one
`[florence2]` caption swapped for a fresh `<CAPTION>` (86 -> 11 words), every
other source untouched; `attrs_arms.arm`, paired by image.

| arm | subj@12 | vs base | merged words | calls/min | card | prompt tok/call |
|---|---|---|---|---|---|---|
| base (today) | 0.551 | - | 46 | 141.3 | 95% 194W | 495 |
| `<CAPTION>` into the merge | 0.525 | **-0.026 [-0.046, -0.008]** | 44 | 157.0 | 94% 194W | 405 |

base reproduces § 14dj's order arm (0.552, 141.3 calls/min, 502 tokens), so it
is today's stage.

* **The short caption loses in the merge** although it tied on its own (§ 14dk,
  +-0.037): the 75 words it drops carry subject evidence the merge uses, and the
  interval excludes zero.
* The shorter prompt makes the merge 1.11x faster and Florence is 1.6x; neither
  buys back a subject, and on existing rows a switch is still 11.7h of re-caption.
* Entry 2 closes: `<MORE_DETAILED_CAPTION>` stays.
