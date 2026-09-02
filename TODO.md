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

## Where this stands (2026-09-02)

**The verifier is done and deployed.** `emb_pixel` (`--freeze-image`) beat base
SigLIP2 on every in-domain test, left the image tower bit-identical so no
re-embed was owed, and `align` runs on it corpus-wide at `GATE` 0.109. Entry 1's
thesis — one model improved is eleven stages improved — was the right bet and
is now collected. What is left of entry 1 is a second epoch, not a decision.

**The binding constraint is LLM throughput, and it is worse than this file
said.** `attrs` is 693,498 rows at a measured 7.1 calls/min: **68 days**, not
two weeks (docs/measured.md § 9). Entry 3's escape - a small model to write the
same JSON - is now ruled out on the full `opus` set: `qwen3:1.7b` is 8.2x the
rate and -0.040 subject accuracy, CI [-0.074, -0.006], with 2% of rows
unparseable, and routing by source agreement does not find a stratum where it
is safe. So the levers left on `attrs` are **fewer rows** (entry 8, now second) and
**a cheaper call for the rows that keep it** — which is not the same question
as entry 3's and is not answered: entry 15 splits the schema decode from the
model size, the split that turned out to matter on the vision side.

The vision captioner went the other way: it was running at 44% of its rate
(§ 8), four requests in flight instead of one, and entry 0's slices got
cheaper. `pxart` and `sprites-5class` are collected; `reddit:PixelArt` (252,867
images, 38h at 111 img/min) is running now, and it is also what unblocks entry 8 - the tier
rule needs a second opinion to corroborate against, and today only 1% of the
corpus has one.

**Four experiments in a row were wrong about their inputs, not their models**
(docs/measured.md § 2b, § 4d, § 4e): a judge that was a different model than
documented, negatives that were themselves pixel art, and an AUC of 1.0000 that
measured JPEG-vs-PNG provenance — and then § 7's first reading, where the arm
that "passed" was probed with a synthetic prompt while every failing arm used
real corpus text, so the variable under test was not the one that differed.
Every one was caught by asking where the inputs came from. The rules are in
§ 5, and no number on this list should be trusted before they have been asked
of it.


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

**The rate doubled first, which is what makes the rest of this affordable**
(docs/measured.md § 8). `caption.llamaswap` sent one request at a time on an
assumption imported from `attrs` — a 35B MoE with its experts on the CPU. This
is a dense 8B on the card and it batches: 46.3 img/min at one request in
flight, **105.6 at four**, and 116.3 sustained over the whole `pxart` pass.
Four is llama-swap's `concurrencyLimit`, not the card.

`pxart` is **done**: 5,326/5,326, 45.4 minutes, 0.175 → 0.450 subj@12 on its 40
labelled rows. `sprites-5class` is **done** too: 1,722 in 15 minutes, 0.263 →
0.287 — the marginal slice, as predicted, and worth having only because it cost
a quarter of an hour.

A second measurement doubled it again for the big slice: this model's vision
tokens scale with the image, so `caption.LLM_MAX_PX` caps its input at 768
instead of `prepare()`'s 2048 — 87.3 → 132.1 img/min on the labelled
`reddit:PixelArt` rows for the same subject accuracy (0.444 either way; 512
loses it, at 0.389).

What is left is `reddit:PixelArt` (252,867, 0.39 → 0.61), **running since
17:57 at a measured 111 img/min, eta 38h** rather than 108 — those rows at least have titles, so they are the least
starved. It is still the largest block of card time on this list after `attrs`,
which is why entry 3 is measured before it starts.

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

What is left is the stage that stores it, and it **waits on entry 0**, which is
now delivering: `pxart` and `sprites-5class` are done and `reddit:PixelArt`
(252,867 images, 36h) is running, which takes the corpus from 1% second
opinions to 37%. It is second on this list rather than fourth because § 9 made
it the only remaining lever on `attrs`'s 68 days: dropping `hf:opengameart`'s
264,378 rows from the subject question is 38% of that bill.

**Then:** a `subject_agreement` column written by a pass that costs no GPU, a
tier boundary at ≥2 corroborating sources, and `attrs` dropping the subject
rather than inventing one below it. **Cost:** a column, a rule, and one CPU
pass. Predicting *unlabelability* from stored columns is the weaker half and
mostly reduces to the source: 40% for `hf:opengameart`, 21% for
`searx:pixel art`, ≤7% everywhere else, with colour count the only continuous
signal worth anything (≤19 colours abstains at 9% against 1% above).

## 15. Re-ask what a merge call has to cost, once entry 8 has cut the rows

Entry 3 asked whether a *smaller model* could write the merge and the answer is
no (§ 9). It never asked the other half: **what the call is actually paying
for**. `qwen-daily` takes 8.4s per row, and entry 0 already found the analogous
answer on the vision side — the schema-constrained decode, not the model, was
the slow part there (11.2 img/min for eleven JSON fields against 42-97 for a
sentence). Nothing has separated those two costs on the text side.

Three arms, on the row set entry 8 leaves behind rather than on all 694k:
an intermediate size (9-14B, and `qwen3:14b` is already pulled); the same
35B with the facet schema split off from the caption, so the sentence is not
paid for at grammar-constrained rates; and the same 35B at a shorter prompt
(the eleven `DESCRIBERS` blurbs and the facts block are re-sent per row).

**Yardstick:** subj@12 on the `opus` set, paired against 0.414, at a stated
calls/min — the same paired design as § 9 (re-run `attrs.run` per arm
over the same ids with `blind=True`, bootstrap the difference). **Cost:** ~2h of card per arm, and it decides whether
the remaining rows are days or weeks.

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

**It is deployed.** `align` runs on `emb_pixel` as of the 1b migration:
`GATE` 0.109, `ARTIST_GATE` 0.148, all 694,338 images rescored, and the bands
measured on the stored cosines match the prediction (§ 4c). `notpix` is
excluded permanently (§ 4d). `pad search` still runs the base text tower
against the same image vectors and is the one consumer not yet re-decided —
it wants a retrieval measurement, not a threshold.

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

## 14. The ruler is now the limiting instrument, not the models

Every decision on this list is a difference of 0.02-0.05 subject accuracy, and
every one is measured on the same 826 hand-labelled subjects (809 scorable).
That set gives a 95% CI of about ±0.035 on one arm and ±0.035 on a paired
difference — which is exactly the size of the effects being argued about. § 9
is the illustration: at n=200 the small merge model looked indistinguishable
(-0.021, CI [-0.086, +0.043]) and at n=809 it was a real loss. Two of the last
five experiments were re-run for this reason.

Labelling scales with a person, not the card, so it is the one improvement that
costs no GPU while the corpus passes run. 1,200 more labels (~2,000 total)
halves the CI to ±0.022 and would settle entry 2, entry 4 and the small-end
half of § 2d, none of which is resolvable today.

**Yardstick:** CI width on a paired subj@12 difference. **Cost:** human hours,
in parallel with everything else on this list, and `browse.py` already has the
labelling view.

## 13. `notpix`'s cutoff is an order of magnitude too high

Measured, not suspected (docs/measured.md § 4e). Three subreddits were scraped
as honest negatives — `reddit:itookapicture`, `reddit:DigitalArt`,
`reddit:blender`, one per contaminating class — and scored against
`reddit:PixelArt` rather than the clean dataset slices, because against
pristine 16x16 PNGs even `pixel_scale` + `n_colors` returns AUC 1.0000 and that
is provenance, not pixel-art-ness.

**The ranking is good and the prompt list should stay.** Zero-shot `notpix`
scores AUC 0.92-0.95 on every class. A logistic probe over `emb_image` beats it
under 5-fold CV and *loses* on two of four classes when the whole class is held
out (0.8585 vs 0.9195 on digital painting, 0.8554 vs 0.9447 on screenshots) —
`NOT_PIXEL` enumerates fifteen kinds of negative and stays open-set, a probe
trained on three subreddits knows three. Ruled out; the scrape is a yardstick,
not a train set. `tests/test_notpix.py` now guards the prompt lists at AUC 0.85.

**What is left is the operating point.** `FLOOR` (+0.049) catches **17%** of
real negatives; the 4,621 images above it are a small fraction of what is
there. r/PixelArt sits at p50 −0.045 / p95 +0.002, so a queue built at 0.000
catches 77% of negatives while flagging 6% of that source — about 15,000
images. `FLOOR` itself is not wrong: it is documented as a floor, never a
cutoff, and the mistake is that nothing ever built the cutoff above it.

Next, in cost order: extend `NOT_PIXEL` with the classes the scrape exposed and
re-run the yardstick; build the review queue at ~0.000 in the browser and label
a few hundred of it to get precision rather than recall; only then write a
retirement rule. Note the bar for retiring: `rejects` keeps `path`, `sha256`,
`source`, `reason`, `meta`, `at` and **no `id`**, so a retired image loses its
`emb_image` row and a reversal costs a re-ingest and a re-embed. Adding `id` to
`rejects` may be the cheaper prerequisite.

## 9. Report the llama.cpp abort upstream (the lane itself is fixed)

**Diagnosed and unblocked on 2026-09-02** (docs/measured.md § 7). This entry
was "why does `qwen-daily` keep dying under `attrs`"; the answer is that it
dies on **two near-identical long lines in one prompt**, reproducibly:
`ggml-cuda.cu:106: CUDA error: an illegal memory access was encountered` during
prompt processing. Not the length (filler at the same 445 tokens is fine), not
flash-attn, KV quantisation, the mmproj, the MoE split, context size or `-np` —
it aborts identically under all of them, so the config comment blaming `-np`
and `-c 8192` was reading a coincidence.

**68% of the focus queue had that shape**: most scrapers stamp `description`
with the `title` verbatim. `attrs.raw_text` now keeps each value once — right
on its own terms, since the second copy adds nothing and costs tokens — and
`focus` went from 0 rows in 90 minutes to **60 written, 0 failed, in 14s**.
`pipeline._drain` is the second half: an outage now costs the lane ~16 minutes
instead of nine hours.

**The margin is erratic, so the routing-around is not airtight.** A single
digit of difference (`095` / `096`) still aborts, while an appended character
or a replaced word does not - so exact de-duplication is not a proof, and
`pipeline._drain` is load-bearing rather than a nicety. `neighbours` collapses
above a 0.9 similarity ratio for the same reason.

**What is left is one report.** A repeated line is a legal prompt and aborting
on it is an upstream bug; we are only routing around it. Minimal repro: the
`FOCUS_PROMPT` with any long line duplicated, against
`Qwen3.6-35B-A3B-UD-Q5_K_M` on build `b1-dc72703`. Worth ten minutes to file,
and worth re-testing on the next llama.cpp bump before anyone trusts the
`-np` note again.

**Also worth fixing while here:** llama-swap forwards upstream stderr neither
to the journal nor to `/logs`, which is why this entry sat undiagnosed for a
day — every symptom was visible and the one error message was not. A
`logLevel`/capture change in the locag config would have paid for itself.
**Cost:** an hour, most of it writing the report.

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

**One number moved under it on 2026-09-02.** Neighbour texts are now collapsed
above a 0.9 similarity ratio rather than exact-matched, because near-duplicate
images from one sprite pack were voting once per sprite - and because two
near-identical long lines in a prompt abort llama.cpp (entry 9). `QUORUM`
counts *independent* agreement, so this is a correction, not a regression, but
the 44.9%/22.2% coverage figures above were measured before it and want
re-measuring on the collapsed sets.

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

## 7. CapFilt round two: fine-tune the captioner

Once `emb_pixel` sharpens the filter, mine (image, caption) pairs at scale and
fine-tune Florence-2 on them. Deliberately second: filtering with an
out-of-domain judge would bake today's errors into the next model. Each round
is measurable on a held-out GT slice.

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

## 3. `attrs` is 68 days and no smaller model fixes it — RULED OUT, see entry 8

Kept as a number, not a plan (docs/measured.md § 9). The arbitration half died
first (§ 2h: `align.cos` picks worse than the fixed order). The phrasing half
died on 2026-09-02: over all 809 scorable `opus` subjects, `qwen3:1.7b` scores
0.375 against `qwen-daily`'s 0.414 — paired **-0.040, CI [-0.074, -0.006]** —
at 58.6 calls/min against 7.1, and 2.0% of its answers are truncated JSON that
would sit pending forever. `qwen3:4b` is worse *and* slower than the 1.7B.
Agreement-based routing finds no safe stratum (-0.040 where >=2 captioners
corroborate, -0.037 where one does).

What is left of this entry is arithmetic that belongs to entry 8: 693,498 rows
x 8.4s is 68 days of card, so the question is which rows deserve the call, not
which model makes it. An intermediate size (9-14B) is the one untested arm; it
would have to close a 5.8x gap to matter, and both smaller arms lost accuracy
monotonically with size, so it is a measurement to make *after* entry 8 has cut
the row count, not before.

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
* a 0.6-4B model in place of the 35B merge: -0.040 subject accuracy,
  CI [-0.074, -0.006], for 8.2x the rate, and 2% unparseable (§ 9, entry 3).
* a model-free vote over neighbour texts: 0.412 precision on a third of
  images at best, worse than captioning them (§ 2g).
