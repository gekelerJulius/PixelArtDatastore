# TODO

What to do next, best first. "Best" is expected value, not effort: an entry
that lifts every stage outranks one that polishes a single one.

Keep this file current. Finish something, delete its entry; learn something
that changes an entry's worth, move it. A rejected idea leaves the list and
becomes a measurement in [docs/measured.md](docs/measured.md), so
nothing is re-litigated from memory.

Each entry says why it is worth doing, what decides whether it worked, and what
it costs. An entry with no yardstick is not ready to be worked on.

---

## 0. Fix the ruler: a ground-truth set the evals can actually see with

Everything below is decided by a measurement, and the fine-grained measurement
is `bench.score_captions` over 144 knownworld sprites, judged by SigLIP2's text
tower. Bootstrapped, that set cannot call a difference smaller than **0.057**,
and it disagrees with a human read on 5 of 20 — while the decisions it feeds
turn on margins of 0.007 and 0.026 (`attrs.rank()`'s size-conditional order,
and the rejection of qwen3-vl:8b). It also ranks florence2 *above* qwen3-vl,
which the blind protocol puts at 7-right/12-wrong against 11/4.

It is first because it is the multiplier on every other entry: entry 1's next
training run, entry 2's task token, entry 3's routing, entry 5's tag scores and
entry 7's CapFilt filter are all scored with this ruler, and none of them can
be believed at the margins they will actually move.

**Two independent faults, two separate fixes.**

*The judge.* Score subject correctness against the ground-truth noun directly —
string plus a synonym list — instead of through a SigLIP2 cosine. The current
design asks a model we already measured at fine-grain AUC 0.68-0.76 to grade
its own replacements, and worse, to grade the captions that would be mined to
fine-tune it. Keep the cosine score alongside; it is the right metric for
coarse grain, where it reads 0.978.

*The size.* 144 images is too few for anything. `qwen3-vl` proposes subjects at
239 img/min with the bare-noun prompt, so a few thousand candidates cost
minutes of GPU; the cost is human confirmation, which is why it should be a
stratified sample across source and sprite size rather than a random one, and
why it should be reviewed subject-only rather than as prose.

**Yardstick:** a 0.03 difference is 2σ, i.e. n ≈ 1000 confirmed subjects, and
the new judge agrees with a human read on ≥19 of 20 spot-checks.

**Cost:** GPU minutes, plus the human pass. Nothing else in this file needs to
wait for it *except* being believed — entry 1's `--freeze-image` run can start
now, since it is scored after it finishes, not during.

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

**Next run is `pad finetune --freeze-image`, and it is nearly free of risk.**
The image tower is the only one `emb_image` stores, so freezing it means no
re-embed of 694k, no invalidated vectors, and no image-to-image threshold to
recalibrate (`dupes`, `outliers`, `groups.sheetness` never see the change).
Only align, notpix and search move, and only through the text side. Same 4.5h.
`train()` now validates on held-out caption AUC *and* tag AUC every 250 steps,
checkpoints the adapter (32MB, not the 2.2GB merge), early-stops on patience
and merges the best step by fine grain rather than the last - the first run had
none of that and cannot say at which step it went wrong.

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

## 3. Let `align` arbitrate, and demote the LLM to phrasing

`attrs` is the pipeline's bottleneck: one 9GB-model call per image at
`PARALLEL=1`, ~694k rows pending, on the order of two weeks. It spends that
budget asking a text model to decide *which source to trust* — a question there
is already a measured answer to (`align.cos` per source), asked of a model that
cannot see the image.

Invert it: `align` picks the winning source, and the LLM only writes the winner
up into the facet schema. That is a job a 0.6–4B model does, several times
faster, and it is more correct because trust becomes evidence rather than a
hunch. Yardstick: facets from the routed version against the current merge on
the ground-truth slice, `blind=True` as `bench` already does it.

There is now a second, independent lever on the same bottleneck: `qwen3-vl`
(Qwen3-VL-8B) captions at 97 img/min against `qwen-daily`'s 56, scores better
blind (11/20 vs 8/20) and — unlike `qwen-daily`, which returned `high` on all
20 — has confidence that tracks its accuracy. Measure it emitting the real
facet schema before switching `attrs.MODEL`; the 97 is for a short caption.

## 4. Promote `neighbours` from last resort to a primary source

It is the only source that works where the vision models cannot read the image
— human words propagated by embedding proximity — and it runs on 1.7% of the
corpus, only where everything else has already failed. With 551k human texts in
the store, kNN label propagation deserves a much larger share. Do it after
entry 1: its whole mechanism *is* the embedding, so it gains the most from an
in-domain one. Keep `QUORUM`; it is what stops it inventing subjects.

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

## 6. Read the artist's own align score

`attrs` trusts `artist_text` above all four models unconditionally. `align`
scores source `artist` (23,787 rows) and nobody reads it — *Candle in the
Clouds* is the failure the docstring already names. Below `GATE`, demote the
artist below the models rather than dropping it: the measurement that put it on
top is real, and a 64-token text tower cannot tell a terse-but-correct title
from a misleading one. One condition in `prompt_for`, mirroring the
`neighbours` gate three lines above it. Needs its own eval on the GT slice.

## 7. CapFilt round two: fine-tune the captioner

Once `emb_pixel` sharpens the filter, mine (image, caption) pairs at scale and
fine-tune Florence-2 on them. Deliberately second: filtering with an
out-of-domain judge would bake today's errors into the next model. Each round
is measurable on a held-out GT slice.

## 8. Tier the corpus by evidence, and let it abstain on subject

Coverage is not the goal; honest conditioning is. An image whose subject cannot
be determined is still useful — size, palette, colour count, medium and
perspective are reliable — and forcing a subject onto it poisons the training
condition, while abstaining costs one facet. `attrs` already has escape hatches
on every enum; extend the principle to the subject itself, and stop captioning
all 694k images to one standard. This also dissolves most of entry 4's cost.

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

## 10. `artist_text` on pixelgpt carries a meta key, not the artist's words

`attrs.focus` wrote `caption_normalized: seed pod line up` into `artist_text`
on 19,969 rows: `raw_text` labels each field with its own key, and for this
source the key is not a word a human wrote. Harmless to the LLM prompt, wrong
for anything reading `artist_text` as text — it is also a duplicate of the
`dataset` caption that is already stored properly, which is why
`finetune.SOURCES` excludes it by name. Fix the label, then heal the rows.

## 11. The biggest slice of the corpus is the one with no usable text

`hf:opengameart` is 264,378 images — 38% of the corpus — and contributes 5,426
of the 194,937 fine-tune pairs (2.8%). Not a bug in the filter: the text on
those rows is a pack blurb, one string stamped across every sprite in the pack,
so the rank filter drops it and `TEXT_CAP` truncates what survives. Same shape
on `hf:lpc-4view` (56,581 images, absent entirely).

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

What would: the per-image text these rows lack has to be *generated*, which is
entry 7 (CapFilt on the captioner) pointed at this slice rather than a new
source. That cost is now measured, not hypothetical: `qwen3-vl` at 97 img/min
is 45 hours over the 264k, 5 days over the whole corpus, at roughly Sonnet's
blind accuracy. Still wants entry 1's verdict first, because the filter that
decides which generated captions survive is the embedding.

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

Worth doing, in order: (a) re-run the tagger storing confidences, in a new
column, and measure precision against the 144 knownworld sprites whose subject
is known before trusting any threshold; (b) if it is salvageable only above
some high confidence, say so with the number; (c) if it is not, `image_tags`
should stop surfacing its output as if it were evidence.

---


**Ruled out, with numbers:** multi-hypothesis re-rolls (beams, sampling, other
task tokens), `<OD>` as a candidate proposer, retry loops with exclusion lists,
adding a fourth captioner, and wd-tagger or joycaption as label sources. See
[docs/measured.md](docs/measured.md).
