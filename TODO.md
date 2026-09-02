# TODO

What to do next, best first. "Best" is expected value, not effort: an entry
that lifts every stage outranks one that polishes a single one.

Keep this file current. Finish something, delete its entry; learn something
that changes an entry's worth, move it. A rejected idea leaves the list and
becomes a measurement in [docs/measured.md](docs/measured.md), so
nothing is re-litigated from memory.

Each entry says why it is worth doing, what decides whether it worked, and what
it costs. An entry with no yardstick is not ready to be worked on.

Numbers are stable identifiers, not positions — the file is ordered best-first
and entries are cited by number from `docs/` and the code, so a promoted entry
moves up the file and keeps its number.

---

## 0. Recaption the corpus with `qwen3-vl`, best slices first

The ruler is fixed (docs/measured.md § 2c: 826 hand-labelled subjects, a judge
that matches the subject word instead of asking a text embedder, and a 12-word
budget
so an 89-word caption cannot name the subject by accident). Measured on it,
**qwen3-vl beats the captioner 96% of the corpus has by 0.131, CI [+0.086,
+0.177]**, against a 2σ floor of 0.041. joycaption sits between them at 0.370.

That is the largest measured gain available anywhere in this file, and it needs
no training run — the model is configured, the backend is written, and
`caption.run` is already resumable.

**Not uniformly, though.** The per-source table says the gain is concentrated:

| slice | images | qwen3-vl | florence2 |
|---|---|---|---|
| `hf:lpc-4view` | 56,581 | 0.80 | 0.38 |
| `pxart` | — | 0.45 | 0.17 |
| `reddit:PixelArt` | — | 0.61 | 0.39 |
| `searx:pixel art` | — | 0.40 | 0.23 |
| `pixelgpt`, `sprites-5class`, NSFW | — | tie | tie |
| `hf:opengameart` | 264,378 | 0.08 | 0.04 |

So: run it over the slices where it wins, and **do not run it over
opengameart at all** (entry 8). **Nor over `hf:lpc-4view`** — that slice looked
like the best buy until the reason it contributes nothing to the fine-tune
pairs turned out to be a filter, not missing data: all 56,581 rows carry a
per-image generated caption in `meta.text` (49,784 distinct, naming body, skin,
every garment, hair and weapon), richer than anything a captioner would write,
and nothing read it. They are now `dataset` captions, which is what that model
name means, and every stage picks them up with no new code. An audit of every
source's `meta` says this was the only such field: everything else unread is a
url, a page, a licence or a hash.

The order that is left, cheapest ratio first: `pxart` (5,326 images, no source
text at all, 0.17 → 0.45, ~2h), `sprites-5class` (1,722, no source text, but
only 0.23 → 0.25), then `reddit:PixelArt` (252,867, 0.39 → 0.61, ~108h) in
chunks — those rows at least have titles, so they are the least starved.

**Yardstick:** subj@12 on the `opus` eval set, per source, before and after.
**Cost:** GPU days, spent a slice at a time, interruptible by construction.

**It has to be a caption pass, not a facet pass.** Asking qwen3-vl for the
whole `attrs.SCHEMA` from the image in one call - which would collapse the two
LLM passes over the corpus into one - runs at **11.2 img/min against 42-97 for
a plain caption, and scores no better on subject** (0.459 against 0.527 on the
same 150 images, subj@12). The JSON grammar spends the budget on eleven fields
and the schema-constrained decode is the slow part; 694k rows at 11.2/min is 43
days. Measured 2026-09-02, `max_tokens` 1500 - at 600 the JSON is truncated
mid-string and every row fails to parse.

**`attrs.rank()` has been re-asked and updated** (docs/measured.md § 2d):
qwen3-vl goes to the top of both lists, and the size condition survives at the
big end (joycaption over florence2 by +0.068, CI [+0.021, +0.117]) while the
small end stays unresolved. `pipeline.py`'s rejection of `qwen3-vl:8b` is still
untested against the new ruler, but it measured the ollama Q4 path, so it says
nothing about the deployment we have.

## 1b. Migrate `align` to `emb_pixel` — every number is measured, nothing is switched

Split out of entry 1 because it is now a defined piece of work rather than a
question. `emb_pixel`'s text tower is a better verifier on every split measured
(docs/measured.md § 4b, § 4c), and because `--freeze-image` left the vision
tower bit-identical it lands in the same space as the 694k stored vectors — no
re-embed, no invalidated `dupes`/`outliers`/`sheetness` thresholds.

| | base siglip2 | `emb_pixel` |
|---|---|---|
| right-vs-wrong caption, pixelgpt | AUC 0.9732 | **0.9950** |
| right-vs-wrong caption, knownworld | AUC 0.9014 | **0.9238** |
| does the caption name the subject (florence2) | AUC 0.6469 | **0.7054** |
| `align.GATE` optimum | 0.068 | **0.109** |
| `attrs.ARTIST_GATE` optimum | 0.0968 | **0.148** |

**It is one commit and it has four parts, all or none.** `align.MODEL` →
`"pixel"`; `align.GATE` → 0.109; `attrs.ARTIST_GATE` → 0.148; and `pad align
--redo` over the corpus, because every stored cosine was computed with the
other tower and `neighbours`, `attrs` and entry 8 all read them. Half of this
is worse than none of it.

**`notpix` is now measured and it is excluded, permanently.** On `emb_pixel`
its screenshot-vs-sprite ranking is 0.4820 — below chance, against 0.6519 on
the base tower — and the certainly-pixel-art slice drifts towards "photograph"
(docs/measured.md § 4d). Every training pair was pixel art, so the tower had no
reason to keep "a photograph" apart from "a pixel art sprite". `notpix` stays
on base SigLIP2 and that is not a temporary state.

The rule this leaves is per question, not per stage: `emb_pixel` where the
question is *which pixel art is this*, base SigLIP2 where it is *is this pixel
art at all*.

**The yardstick is already met** (§ 4c): § 1's overlap-vs-null bands are
monotone on the new cosines — 0.077, 0.132, 0.223, 0.385 against a null of
0.029 — and 0.109 is where the curve leaves the floor, the same shape that put
`GATE` at 0.068.

**So this entry is ready to execute and is waiting only on a free card.** The
`--redo` is the only real cost: align is a text forward per distinct phrase
against stored image vectors, on the order of an hour, and it must not be split
across two towers, so it wants an uninterrupted run.

## 8. Tier the corpus by evidence, and let it abstain on subject

Coverage is not the goal; honest conditioning is. An image whose subject cannot
be determined is still useful — size, palette, colour count, medium and
perspective are reliable — and forcing a subject onto it poisons the training
condition, while abstaining costs one facet. `attrs` already has escape hatches
on every enum; extend the principle to the subject itself, and stop captioning
all 694k images to one standard. This also dissolves most of entry 4's cost.

**Now measured, which is why it moved up.** Hand-labelling a stratified 560
(docs/measured.md § 2c), **40% of the `hf:opengameart` sample had no
determinable subject** — for a human, on a 128px upscale, with no time limit —
against 0-5% on every other source but `itch` (15%). That slice is 38% of the
corpus. Forcing a subject onto it is not a small error rate, it is a quarter of
a million rows of invented conditioning, and § 2c shows every captioner we have
scores under 0.10 there.

**The rule is found and the yardstick is met** (docs/measured.md § 2e).
Agreement between captioners — do two of them share a content word — separates
0.544 from 0.226 around an overall 0.389, and costs nothing: the captions are
stored and the test is a set intersection. Independence is what buys it, not
quality; wd-tagger's agreement is worth as much as florence2's while scoring
0.129 alone. `bench.agreement` is written and tested.

What is left is the stage that stores it, and it **waits on entry 0**: only 3%
of images have a second opinion from qwen3-vl, so today the rule has nothing to
corroborate against on 97% of the corpus.

**Then:** a `subject_agreement` column written by a pass that costs no GPU, a
tier boundary at ≥2 corroborating sources, and `attrs` dropping the subject
rather than inventing one below it. **Cost:** a column, a rule, and one CPU
pass. Predicting *unlabelability* from stored columns is the weaker half and
mostly reduces to the source: 40% for `hf:opengameart`, 21% for
`searx:pixel art`, ≤7% everywhere else, with colour count the only continuous
signal worth anything (≤19 colours abstains at 9% against 1% above).

## 1. Fine-tune the embedder on our own pairs → `emb_pixel`

**Why it is first.** Every judgement here is a dot product against
`emb_image`: `notpix`, `dupes`, `outliers`, `groups.sheetness`, `align`,
`neighbours`, `pad search`. One model improved is eleven stages improved. And
in a propose-then-verify pipeline, accepted precision is bounded by the
verifier, never by the proposers — a better captioner just produces candidates
the same judge cannot adjudicate.

SigLIP2 is trained on photographs and web alt-text. Measured in-domain it is
strong at coarse grain (right-vs-wrong caption AUC 0.978) and weak at fine
grain (single tag AUC 0.68-0.76). That gap is the domain gap.

**Built** (`pad/finetune.py`, `pad finetune`): 194,937 pairs from 146,711
distinct texts, LoRA r=16 over both towers' attention (8.0M of 1.14B params),
SigLIP's own sigmoid loss, batch 48 at 6.5 GiB, ~4.5s/step, ~5h for one epoch
over the pairs. The merged model is a plain directory, so `emb_pixel` needed
one line in `embed.IMAGE_MODELS` and no branch anywhere else.

**Evaluated: the gain is real, the regression is real, and they are in
different towers.** Caption AUC 0.9609 -> 0.9984 (pixelgpt) and 0.9739 ->
0.9915 (knownworld); retrieval cat@1 0.188 -> 0.230, fam@1 0.314 -> 0.358. And
single-tag AUC 0.6247 -> 0.6065, CI [-0.0244, -0.0115] over 9,557 held-out
pairs. Crossing the towers isolates it: **base image tower + adapted text
tower** scores 0.6226 on tags (CI [-0.0055, +0.0012] - indistinguishable from
base) and still lifts caption AUC to 0.9885 / 0.9880. Tables and the mechanism
in [docs/measured.md](docs/measured.md) § 4.

**`--freeze-image` is done and it worked** (docs/measured.md § 4b). Caption AUC
0.9612 → 0.9926 and **fine grain 0.8761 → 0.9156** on the same held-out set —
the regression is not avoided but reversed, which confirms § 4's reading that
it was the image tower drifting. The vision tensors are bit-identical to the
base (max abs diff 0.000e+00, verified rather than assumed), so the 694k stored
`emb_image` vectors are valid and no re-embed is owed.

**It is also a better verifier, measured** (§ 4c): separating a caption that
names the subject from one that does not, AUC 0.6469 → 0.7054 on florence2 and
0.6525 → 0.6828 on qwen3-vl. That is the fine-grained job `align`, `notpix` and
entry 5 all do, and raising it is this entry's whole purpose.

**What is left before it is deployed:** every text-side threshold moves with
the tower. `ARTIST_GATE` is done — 0.0968 on the base tower (an independent
confirmation of the 0.10 set in § 2f) and 0.1484 on `emb_pixel`, noted in the
constant's comment. Still owed: `align.GATE`, which answers a different
question (is this caption about this image at all, AUC 0.978) and needs § 1's
own right-vs-wrong measurement re-run on the new tower rather than the
subject-naming split; then `notpix`'s cutoff and `pad search`. Yardstick: the
overlap-vs-null curve stays monotone and `GATE` lands where it leaves the
floor.

**Then the pairs it has not seen.** `hf:lpc-4view`'s 56,581 per-image captions
were added to the store after this run trained (entry 11), so a second
`--freeze-image` epoch has 29% more data on the slice that had none.

**Then, and only then, the image tower.** It needs supervision as fine as the
detail it must keep (wd-tagger's per-image tags, 694k images at ~12 each), a
drift penalty anchoring image embeddings to the frozen base, and a lower LR on
the image side. Yardstick: tag AUC no worse than 0.6247 with the caption gain
intact.

**The eval is thinner than it should be.** attrs facets exist on 319 images
corpus-wide, which is what made the first read of this (-0.070) four times the
size of the wd-tagger read (-0.018). The pipeline is filling attrs now; recheck
against both once it has run, and treat neither alone as the yardstick.

**Never overwrite `siglip2`.** Changing that repo silently invalidates 694k
stored vectors. Whether `emb_pixel` earns the wider cutover (notpix, dupes,
outliers and sheetness all have thresholds calibrated against siglip2 cosines)
is a separate decision, to be taken on the numbers.
## 2. Which Florence-2 task token?

`caption.PROMPT` never reaches Florence-2 — it is task-token driven and
`florence()` sends `<MORE_DETAILED_CAPTION>` and nothing else, so the prompt
tuning the docs credit (subject accuracy 0.32 → 0.40) applies only to the
ollama and HF-chat backends, not to the captioner 96% of the corpus has.

The knob that does exist is the token. On the 150 hardest images `<CAPTION>`
beat `<MORE_DETAILED_CAPTION>` at half the cost (74ms vs 145ms, lift over null
0.026 vs 0.014, word overlap 0.024 vs 0.011). Possibly throughput *and*
accuracy for free — but measured on failures only, so measure it on a random
sample scored by `align` before changing anything. Hours.

## 3. Demote the LLM to phrasing (the arbitration half is ruled out)

`attrs` is the pipeline's bottleneck: one 9GB-model call per image at
`PARALLEL=1`, ~694k rows pending, on the order of two weeks.

**The original plan does not work.** It was to have `align` pick the winning
source and leave the LLM to write it up. Measured (docs/measured.md § 2h),
picking by `align.cos` scores 0.290 against 0.397 for the fixed order, and
head-to-head on the pair align actually scores it loses by −0.026, CI [−0.042,
−0.009]. Picking the most-corroborated caption instead scores 0.320. `align` is
a good absolute filter and a poor comparator, which is § 1's AUC 0.68-0.76
showing up as a ranking failure.

**What is left is the real question:** the order is now fixed and measured
(§ 2d), the artist is gated (§ 2f), so the model is not deciding anything a
table could not. Does it need to be 35B to write two sentences and fill eleven
enum fields? Measure a 0.6-4B model against the current merge on the `opus`
set, `blind=True` as `bench` already does it. Yardstick: subject accuracy no
worse, at a stated calls/min. That is the whole two weeks.

## 4. Promote `neighbours` from last resort to a primary source

It is the only source that works where the vision models cannot read the image
— human words propagated by embedding proximity — and it runs on 1.7% of the
corpus, only where everything else has already failed.

**The material is there and it is better than any captioner** (docs/measured.md
§ 2g): at k=16, 44.9% of images have a neighbour whose own human text names
their subject, against qwen3-vl's 38.9%, and 89% have a neighbour who wrote
anything at all. 22.2% have `QUORUM`=3 neighbours naming it.

**The extraction is what is hard.** A vote over shared content words, no model,
tops out at 0.412 precision on 31.5% of images (quorum 5) and 0.315 on 60%
(quorum 3) — nowhere better than captioning the image. So the LLM call is doing
the work, not adding overhead, and a cheaper `keywords()` has to be measured
against 0.449 rather than against nothing.

**Yardstick:** subject accuracy on the `opus` set for the images the stage
fires on, against 0.389 for captioning them instead, at a stated cost per
image. Do it after entry 1 *if* entry 1 reaches the image tower — the ceiling
above is a property of `emb_image`, and a `--freeze-image` run does not move
it. Keep `QUORUM`; it is what stops it inventing subjects.

## 5. `verify-tags`: score the facets, not just the captions

`align` runs at stage 9 and scores the captioners' *input*. `attrs` emits
`objects`, `characters`, `items`, `scenery` at stage 13 and nothing ever scores
those against the image — a tag can reach the training conditioning because one
LLM inferred it from a sentence that scored 0.05.

Same trick one stage later: a `tag_align` row per (image, tag), one dot product
against a stored vector plus one text forward per *distinct* tag. Minutes
corpus-wide.

It is a **ranking, not a gate**. Measured tag-level AUC is 0.68–0.76, and at a
1%-false-positive cutoff only 25% of true tags survive — the proposal's
98–99% precision target is not reachable with this verifier. Two soft cutoffs
over a stored z: loose for browse, strict for the export. Per-tag calibration
against a corpus sample is worth its table only on the long tail (AUC 0.767 vs
0.743 on tags appearing in ≤2 images; 0.681 vs 0.676 overall). Revisit after
entry 1, which raises the AUC this stage inherits.

## 7. CapFilt round two: fine-tune the captioner

Once `emb_pixel` sharpens the filter, mine (image, caption) pairs at scale and
fine-tune Florence-2 on them. Deliberately second: filtering with an
out-of-domain judge would bake today's errors into the next model. Each round
is measurable on a held-out GT slice.

## 9. Why does llama-swap's `qwen-daily` keep dying under `attrs`?

9 `upstream process exited unexpectedly` in six hours, and recovery is a flat
2m02s every time. `attrs` is already the pipeline's bottleneck at ~694k rows,
so a stall that long, often enough, is a material share of the two weeks.

Not yet a diagnosis: several of those crashes fall inside windows where a
development job held the card, which is the contention CLAUDE.md already warns
about and is expected. At least two (20:03:42, 20:13:05 on 2026-09-01) do not
— the pipeline was running and nothing else was on the GPU. Measure it
properly before theorising: run `attrs` alone with nothing else touching the
card and count crashes per hour. If it is zero, this is only a
stop-the-pipeline discipline problem and the entry dies.

## 11. The biggest slice of the corpus is the one with no usable text

`hf:opengameart` is 264,378 images — 38% of the corpus — and contributes 5,426
of the 194,937 fine-tune pairs (2.8%). Not a bug in the filter: the text on
those rows is a pack blurb, one string stamped across every sprite in the pack,
so the rank filter drops it and `TEXT_CAP` truncates what survives.

`hf:lpc-4view` (56,581 images) was in this entry for the same reason and should
not have been. Its text was there all along, per-image and detailed, in a
`meta.text` field nothing read; only the filter was missing. They are `dataset`
captions now, and an audit says no other source has an unread text field.

So a fine-tune trained on titles from `reddit:PixelArt` (52% of pairs) helps
least on the images there are most of, and the eval slice is pixelgpt, which
says nothing about either. Worth a per-source breakdown of whatever entry 1's
eval measures before deciding `emb_pixel` replaces `emb_image` anywhere.

The text is not missing, and adding it would not help. `meta` already carries
`tags` and `description` on every row, neither of which `finetune.SOURCES`
reads — but 264,378 rows hold **1,089 distinct tag strings and 1,143 distinct
descriptions**, roughly 240 images per pack. At `TEXT_CAP` 8 that is a ceiling
of ~9k pairs from each field, and uncapped it is the artist_text failure again
in a bigger form: one string describing a sheet of 240 things, pointed at one.
No field on these rows is per-image, so no scraper change reaches them either.

**Generating the text will not work either, and that is now measured.** On the
hand-labelled set (docs/measured.md § 2c) `hf:opengameart` scores 0.08 for
qwen3-vl and 0.04 for florence2 — the worst of fourteen sources by a factor of
three — and **40% of the sampled images had no determinable subject at all**,
for a human looking at a 128px upscale. They are fragments, near-empty tiles
and sheets of 240 tiny things. The text on this slice is not missing because
nobody wrote it; there is nothing to write. Pointing entry 7 at these 264k rows
would generate 264k wrong captions and feed them to the fine-tune.

What is left is entry 8: let this slice abstain on subject and contribute the
facets that *are* reliable. That is most of the corpus's 38%, so the decision
is worth more than any captioner change.

## 12. wd-tagger is not usable as labels, and two things leaned on it

`caption.tagger` runs `wd-eva02-large-tagger-v3` at `thresh=0.35` over 694,338
images and stores the surviving tag *names* only - the confidences are dropped,
so nothing downstream can filter by them. It is a booru/anime tagger applied to
pixel art: one sprite is labelled `frog, lizard, bulbasaur, lapras, elephant`,
and roughly half of a hand-checked sample carries at least one wrong tag.

Two things leaned on it and no longer do. `finetune.valset` scored fine grain
on those tags and now uses content words from the human `dataset` captions
instead (fewer pairs, 692 against 9,557, but human). The entry-1 write-up now
reads its wd-tagger numbers as attenuated floors.

**Now measured, and the verdict is split.** On the 809 hand-labelled subjects
wd-tagger names the subject 0.129 of the time, against qwen3-vl's 0.389 - last
of four, as expected. But its *agreement* is worth as much as florence2's:
qwen3-vl is right 0.520 [0.464, 0.576] when wd-tagger corroborates it, against
0.516 for florence2, which scores 0.299 alone (docs/measured.md § 2e). Being
wrong in a different way is the whole value of an independent source, and it
is a reason to keep the stage rather than retire it.

So: (a) re-run the tagger storing confidences, in a new column, and measure
precision against the hand-labelled subjects before trusting any threshold;
(b) if it is salvageable only above some high confidence, say so with the
number. What is settled is (c): `image_tags` must not surface these as
evidence about the subject - 0.129 - while `bench.agreement` may keep counting
them as corroboration.

---


**Ruled out, with numbers** — all in [docs/measured.md](docs/measured.md):

* multi-hypothesis re-rolls (beams, sampling, other task tokens), `<OD>` as a
  candidate proposer, retry loops with exclusion lists, adding a fourth
  captioner, wd-tagger or joycaption as label sources (§ 1, § 2).
* `bench.score_captions` as the fine-grained ruler: it resolves nothing below
  0.057 and inverts the human read (§ 2b, § 2c). It is now behind `--cosine`.
  Its judge is Qwen3-Embedding-0.6B, not SigLIP2 — § 2b said otherwise for a
  day, which is why the correction is recorded rather than quietly edited.
* one LLM pass emitting the whole facet schema from the image: 11.2 img/min
  against 42-97 for a caption, and no better on subject (entry 0).
* `align.cos` as an arbitrator between captioners, and agreement as a
  selector: 0.290 and 0.320 against the fixed order's 0.397 (§ 2h).
* captioning `hf:opengameart` at all: 0.08, and 40% of it has no subject a
  human can name (§ 2c, entry 11).
* a model-free vote over neighbour texts: 0.412 precision on a third of
  images at best, worse than captioning them (§ 2g).
