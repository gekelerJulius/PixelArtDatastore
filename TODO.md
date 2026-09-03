# TODO

What to do next, best first. "Best" is **expected value per hour of work**: an
entry that lifts every stage outranks one that polishes a single one, and a
half-hour fix that stops the corpus losing data outranks a research question
worth more and costing three days of card. The four lines under each heading
are what makes that ratio comparable across entries without reading either in
full:

* **Status quo** — what happens today, in numbers wherever there are numbers.
* **Improvement** — what changes, and the yardstick that decides whether it
  did. An entry with no yardstick is not ready to be worked on.
* **Code ready** — yes / partial / no / n/a, and specifically what exists and
  what does not. This is half the denominator: an entry whose code is written
  and whose cost is a measurement is cheap however big its question.
* **Time** — in the unit that actually binds, which is human hours for some
  entries and hours of card for others. They do not compete for the same
  resource, which is why entry 14 sits high with an open-ended cost.

Keep this file current. Finish something, delete its entry; learn something
that changes an entry's worth, move it — including up or down the order when
its cost changes, not only when its value does. A rejected idea leaves the list
and becomes a measurement in [docs/measured.md](docs/measured.md), so nothing is
re-litigated from memory.

Numbers are stable identifiers, not positions — the file is ordered by value
per hour and entries are cited by number from `docs/` and the code, so a
promoted entry moves up the file and keeps its number.

---

## Where this stands (2026-09-03)

**A quarter of the corpus is a recolour of another row, and `attrs` was paying
for every one.** The duplicate cosine cannot tell a recolour from a copy - all
four relations sit at cos p50 0.98980 - but a palette bijection can be *proved*,
so `pad variants` decides copies and recolours exactly and groups them. 26.6% of
the signed corpus is a redundant member, which is ~18 days off `attrs`' 68 and
the largest single lever anyone has found on it. Facets are inherited through
the `image_facets` view rather than copied, so "attrs computed this" stays
distinguishable from "a sibling did". Entries 16 and 17; docs/measured.md
§ 13, § 13b.

**Nothing is retired for it, and the retirement rule that was is now auditable.**
`pad dupes --apply` removed 508,922 images against a threshold that could only
ever choose how much to cut, never what; the audit says roughly two recolours
went for every true copy. `pad variants --audit` names each one and
`pad restore --relation` can bring back a class of them.

**The verifier is done and deployed.** `emb_pixel` (`--freeze-image`) beat base
SigLIP2 on every in-domain test, left the image tower bit-identical so no
re-embed was owed, and `align` runs on it corpus-wide at `GATE` 0.109. Entry 1's
thesis — one model improved is eleven stages improved — was the right bet and
is now collected. What is left of entry 1 is a second epoch, not a decision.

**Entry 8's cut was pointed at the wrong half of the corpus.** The agreement
tier is real and measured on the captions every row has - 0.244 uncorroborated
against 0.513 (docs/measured.md § 12), 381,068 images below the line, and it
never needed entry 0 the way this file said. But `attrs` does not write that
caption, it writes the merged one, and the merge earns its 8.4s **only** on the
uncorroborated rows: +0.111 [+0.065, +0.155] there against +0.023 [-0.034,
+0.079] above the line, and largest of all where there is no artist text to
paraphrase (§ 12b). So the 30 days to cut are on tier >=1, not the 37 on tier 0.
An abstention was built on the first half of that and reverted on the second.

**The binding constraint is LLM throughput, and it is worse than this file
said.** `attrs` is 693,498 rows at a measured 7.1 calls/min: **68 days**, not
two weeks (docs/measured.md § 9). Entry 3's escape - a small model to write the
same JSON - is now ruled out on the full `opus` set: `qwen3:1.7b` is 8.2x the
rate and -0.040 subject accuracy, CI [-0.074, -0.006], with 2% of rows
unparseable, and routing by source agreement does not find a stratum where it
is safe. So the levers left on `attrs` are **fewer rows** (entry 8) and **a
cheaper call for the rows that keep it** — which is not the same question as
entry 3's and is not answered: entry 15 splits the schema decode from the model
size, the split that turned out to matter on the vision side. § 12b moved both:
the rows to drop are the corroborated ones, where the merge measurably does
nothing, and the rows that keep the call are the ones a cheaper model would
have to be good at reconciling.

The vision captioner went the other way: it was running at 44% of its rate
(§ 8), four requests in flight instead of one, and entry 0's slices got
cheaper. `pxart` and `sprites-5class` are collected and
`reddit:PixelArt` is **running again**. What it buys entry 8 is now specific
rather than a blocker: a third opinion moves the tier boundary to 2 and takes
tier 0 from 0.244 to 0.191, which is a constant and a re-run, not a
prerequisite.

**Four experiments in a row were wrong about their inputs, not their models**
(docs/measured.md § 2b, § 4d, § 4e): a judge that was a different model than
documented, negatives that were themselves pixel art, and an AUC of 1.0000 that
measured JPEG-vs-PNG provenance — and then § 7's first reading, where the arm
that "passed" was probed with a synthetic prompt while every failing arm used
real corpus text, so the variable under test was not the one that differed.
Every one was caught by asking where the inputs came from. The rules are in
§ 5, and no number on this list should be trusted before they have been asked
of it.

**The bookkeeping was audited on 2026-09-03, and four ways a row could never
leave a pending set came out of it** (docs/measured.md § 10): an `align` row
orphaned by `retire` that `neighbours` could never answer, `neighbours`
skipping those same rows from the other side, two stages scheduled on one row
set while their runner worked another, and `connect()` taking the write lock in
every process. All
fixed and tested. Three tempting optimisations died on the numbers in the same
pass - `stats` is already 0 pending, `emb_text` is already built, and a stage
reorder buys one model load - which is the § 5 rule biting again: the question
was never which change is cleverest, it was which one has any rows waiting on
it.

**Both of the audit's leftovers are now closed** (docs/measured.md § 11). The
hand-labelled set no longer leaks: `retire` keeps `gt-%` captions for the same
reason it already kept `verdicts`, so the /label view's own type-then-reject
flow cannot destroy the ruler entry 14 is built on. The 22 orphan `align` rows
are deleted. `align`'s chunk is 8x, worth **15 minutes per corpus pass**, from a
pending query that costs a fixed 0.36s however many rows it returns. A re-clean
now invalidates `stats` and `align` beside the vectors. And `dhash` is
**kept**: regenerating both candidate sets says it proposes 374,391 pairs at
cosine >= 0.95 that phash never offers, which is not the "near zero" that would
have retired the method.

What is left of the audit is entry 9, and it moved the wrong way: the abort's
repro no longer fires, so there is nothing to file and nothing to work on. It
is at the bottom of this file now - not because it is worth little, but because
its numerator is unreachable until something crashes again. The capture that
would make that crash answerable is in place, which is the whole of what can be
done in advance.

## 14. The ruler is now the limiting instrument, not the models

* **Status quo** — 826 hand-labelled subjects (809 scorable) give a 95% CI of
  about +/-0.035, which is exactly the size of every difference this list
  argues about. Two of the last five experiments were re-run for that reason.
* **Improvement** — 1,200 more labels (~2,000 total) halve the CI to +/-0.022
  and settle entry 2, entry 4 and the small-sprite half of § 2d, none of which
  is resolvable today. **Yardstick:** CI width on a paired difference, read
  from `verdicts` directly rather than estimated by a word match.
* **Code ready** — yes. `/label` is built, works from a phone, and writes to
  the two places `bench` already reads (`verdicts`, `captions.model='gt-human'`).
* **Time** — human hours, in parallel with everything else here: it is the one
  task on this list that needs no card, so it costs nothing that any other
  entry wants.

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

**The tool is built: `pad browse` → `/label`.** One image at a time, every
caption anyone wrote about it on the right, and the keystroke is on the
*wrong* ones — digits mark, `enter` accepts the rest — because most proposals
are right and the cheap direction should be the common one. Marking all of
them wrong is the only case that asks for typing, and it insists on it, so no
image leaves the queue unlabelled.

**It works from a phone**, which is the point: labelling is the one task on
this list that does not need the machine, so it should be doable from the sofa
while the card is busy. Swipe right to accept, swipe left for all-wrong, thumb
buttons for the rest, the image sticky at the top while the captions scroll.
`./browse.py 8800 0.0.0.0` for the LAN — read `serve()`'s warning first, it
serves files by path and has no auth.

**That changes the ruler as well as its length.** A verdict is per (image,
caption) and stored in `verdicts`, so a captioner's subject accuracy is now
read *directly* from a human rather than estimated by `subject_hit`'s word
match against a written label — which also removes the length effect that
`BUDGET` exists to control, since a person reading 89 words is not fooled by
them. `bench.verdicts()` reports it with a CI. Typed subjects go to
`captions.model='gt-human'` and pool with `gt-opus` in `evalset`, because a
*future* captioner cannot be scored against verdicts on today's ones.

The queue is the § 2c hash draw, round-robin over sources, restricted to
images with a third caption beyond the two everything has — 89k rows today,
growing with entry 0's pass. `n` records "not pixel art" as a verdict rather
than retiring the row, which is the labelled sample entry 13 needs and keeps
the id and the embedding a precision measurement is computed from.

**Yardstick:** CI width on a paired difference — now from `verdicts` directly,
and from subj@12 for anything that was not on screen. **Cost:** human hours,
in parallel with everything else on this list.

## 0. Recaption the corpus with `qwen3-vl`, best slices first

* **Status quo** — 96% of the corpus carries florence2 and nothing else.
  `pxart` and `sprites-5class` are recaptioned; `reddit:PixelArt` is **47,073
  of 252,866 (18.6%) and not running** — the job was stopped deliberately at
  01:07 on 2026-09-03, not lost. 205,793 rows left, 30h at the measured
  113 img/min.
* **Improvement** — the largest measured gain anywhere on this list: qwen3-vl
  beats florence2 by **+0.131, CI [+0.086, +0.177]** against a 2-sigma floor of
  0.041, concentrated in known slices. It also retunes entry 8's tier boundary,
  taking the corpus from 1% second opinions to 37% - a constant and a re-run,
  not the prerequisite this file called it. **Yardstick:** subj@12 on the
  `opus` set, per source, before and after.
* **Code ready** — yes. Backend written, model configured, `caption.run`
  resumable (it resumes at 47,073 with no argument but the same `--where`),
  slices chosen and two of them collected.
* **Time** — 30h of card to finish the slice, days for the rest, spent a slice
  at a time and interruptible by construction. It wants the card to itself:
  restarting it means stopping `pad run` first.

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

What is left is `reddit:PixelArt` (0.39 → 0.61) at **113 img/min measured**
rather than 108 — those rows at least have titles, so they are the least
starved. 47,073 of them are done and the remaining 205,793 are 30 hours.
Nothing is lost by it being down; `caption.run` is resumable, and the only
mistake is leaving it down while the card is idle.

**It died once at 10,334 images and the cause was ours, not the model's.** The
upstream llama.cpp under llama-swap exited (19:21:58, `<qwen3-vl> upstream
process exited unexpectedly`); llama-swap 502s the in-flight requests and
restarts the model on the next one, so this was recoverable — but the 502 retry
lived in `attrs._ask` and `caption.llamaswap` called `urlopen` directly, so one
transient error threw through `tmap` and took 91 minutes of unattended pass with
it. It is now `util.urlopen_retry`, used by both, with two waits instead of
one. **Why the upstream died is still unknown, and entry 9's stderr-capture
note is the reason** — nothing on this machine recorded it. It is still the largest block of card time on this list after `attrs`,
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

## 16. Run `attrs` once per recolour family, not once per image

* **Status quo** — `attrs` is 8.4s a call and 68 days for its 693,498 pending
  rows, and **26.6%** of the signed corpus is a recolour of another row it
  would answer identically (docs/measured.md § 13b). The duplicate rule's
  response to that was to retire them, which is how 508,922 images left the
  corpus with roughly two recolours taken for every true copy.
* **Improvement** — the family, not the image, is the unit of expensive work.
  `groups.rep` names the member `attrs` runs on; every other member reads the
  colour-independent facets through the `image_facets` view. **Yardstick:**
  `attrs` pending before and after `pad variants --group`, and the confusion
  matrix in `/pairs` for whether the classifier that built the families is
  right. At 26.6% the cut is ~18 days, and it composes with both halves of
  entry 8 rather than competing with them.
* **Code ready** — **built and wired**: `pad variants` (signatures, families,
  representative), `image_facets` + a rebuilt `image_tags`, the
  `variants.not_inherited()` clause in `pipeline.STAGES` and `attrs.run`,
  `pad variants --audit`, `/pairs`, and `pad restore --relation`. What is not
  built: nothing that retires, and nothing that writes a facet twice.
* **Time** — the passes are CPU and run beside anything. What is left is the
  judging in `/pairs` and one decision about restoring the retired recolours.

**Why keep them at all.** A recolour is a second (image, facets) pair with a
different answer to the colour half of what `attrs` conditions on, the best
positive pair entry 1's embedder fine-tune will ever get, and - across a family
- an exact segmentation of the drawing into parts (`variants.parts()`), since
colours that change as a set are a part. The over-weighting it causes is a
*sampling* problem: draw one member per family per epoch, and a different one
each epoch, which keeps the colour diversity. That is fixable at training time;
a retirement is not.

**The restore.** ~24% of the 508,922 were recolours. With facets shared they
cost clean + stats + embed + the two cheap captioners to bring back, and
`attrs` nothing, which is hours of card rather than the weeks it looked like
before the family mechanism existed. Waiting on the audit to finish.

## 17. Can the merged caption be shared too? Probably not, and here is the test

* **Status quo** — with facets shared, a non-representative member gets no
  `attrs` call at all, so it has no `merged` caption. It still has its own
  `florence2` and `wd-tagger` captions, which are per-image and name the right
  colours, and its own exact `palette`. So the question is not "how do we share
  a caption" but "does a member need a merged one".
* **Improvement** — answer it without a card. Score, on the hand-labelled set,
  a conditioning string built from *the family's* facets plus *the member's*
  palette and cheap captions, against one built from a per-member merged
  caption. **Yardstick:** subj@12 and `bench` R@1 on the same rows, paired
  bootstrap. If the difference is inside the interval, members never need the
  call and entry 16's saving is the whole story.
* **Code ready** — partial. `bench` already scores conditioning strings and the
  hand-labelled set is the ruler; what is missing is the string builder and the
  arm that reads through `image_facets`.
* **Time** — an afternoon, no card.

**Making the captioners stop naming colours is the wrong end of it.**
`florence2` and `wd-tagger` are fixed weights - one has task tokens, the other a
fixed tag vocabulary that *includes* colour tags - so it is not possible for
two of the three, and they are the cheap ones anyway. Only the prompted
`qwen3-vl` and the merge could be told, which is where the whole cost is, and
three things go wrong there:

* `align` scores a caption against the image in SigLIP2 space, which is
  colour-sensitive, and `GATE` (0.109) was calibrated on captions that name
  colours. Colour-free captions score lower, so the gate moves and
  `neighbours` fires more often. Measurable, not free.
* Colour-defined subjects collapse. A red mushroom and a brown mushroom are
  different game assets; so are a gold and a silver coin. Dropping colour
  merges content, not just style.
* An instruction not to mention colour leaks, and a leak is worse than a gap:
  a shared caption that asserts the wrong colour is a confident wrong label,
  which is the one thing the facet schema is nullable to avoid.

Substituting colour words through the known palette map was considered and
dropped: the map is exact but the words are not ("crimson", "warm tones"), so
it trades a missing value for a wrong one.

## 8. Cut the 68 days on the rows where the merge does nothing

* **Status quo** — `attrs` runs on all 693,498 rows at 8.4s: 68 days. The tier
  rule is measured (docs/measured.md § 12) and says the top-ranked caption names
  the subject 0.244 uncorroborated against 0.513 corroborated, corpus-wide
  381,068 rows (54.9%) below the line.
* **Improvement** — **on tier >=1 the merge is a no-op**: +0.023 [-0.034,
  +0.079] over simply taking the top-ranked caption, against +0.111 [+0.065,
  +0.155] on tier 0 (§ 12b). So the cut is 313,614 rows (45.1%), about **30 of
  the 68 days**, by writing the top caption verbatim where nothing needs
  reconciling. **Yardstick:** subj@12 on the `opus` set for the rows that skip
  the call, against 0.543, plus what the facets on those rows are worth — they
  are the half that is actually lost.
* **Code ready** — partial. The tier is one `bench.agreement` call on captions
  `attrs.prompt_for` already holds; the skip is a predicate in
  `pipeline.STAGES` and a cheap writer for the skipped rows, and neither is
  written.
* **Time** — hours to build, and the facet question first. It is second on this
  list because 30 days of card is the largest single saving anywhere in it.

Coverage is not the goal; honest conditioning is. An image whose subject cannot
be determined is still useful — size, palette, colour count, medium and
perspective are reliable — and forcing a subject onto it poisons the training
condition.

**This entry proposed the cut backwards for two days, and § 12b caught it.** The
plan was to skip `attrs` on the 381,068 uncorroborated rows: 37 days, and every
one of them a row where the merge is the only thing that works. Measured on the
hand-labelled subjects, the merged caption beats the best single caption by
+0.111 on tier 0 and by +0.023 — CI through zero — on tier >=1. The obvious
confound is the wrong way round too: the tier-0 lift is *largest* on the 99 rows
with no artist text at all (+0.202 [+0.101, +0.303]), so it is reconciliation
doing the work, not the artist's words being pasted through.

**The abstention was built and reverted, and the numbers to re-add it are in
§ 12b.** `attrs.COMMIT` / `attrs.ABSTAIN` chosen per image cost three lines and
one `bench.agreement` call. It was reverted because its case — "a subject that
is wrong three times in four" — is measured on the wrong caption: after the
merge it is wrong twice in three (0.353, not 0.244), and abstaining destroys
that 0.353 across 55% of the corpus. Whether a missing subject beats a
two-in-three-wrong one is a decision about the training conditioning, and
nothing here has measured what a wrong subject costs a generator. It is a
judgement to take deliberately, not a threshold to tune.

**Before the skip, the facets.** Skipping the call loses every facet on those
rows, and § 12b says most of them were never carrying anything: `time_of_day`
is an escape hatch on 96.2% of tier-0 rows and 95.6% of tier >=1, `setting` on
95.6% / 92.8%, `scenery` empty on 84.8%. What is really at stake is `medium`,
`perspective` and `style` — three fields, two of which a cheaper pass could
plausibly write. Measure that, then cut.

**When entry 0's coverage lands**, re-run the § 12 table: a third opinion moves
the boundary to >=2 and takes tier 0 from 0.244 to 0.191. One constant, one
re-run.

## 15. Re-ask what a merge call has to cost, on the rows that keep it

* **Status quo** — `qwen-daily` takes 8.4s a row and nothing has separated
  what that pays for. Entry 0 found the analogous answer on the vision side:
  the schema-constrained decode, not the model, was the slow part (11.2 img/min
  for eleven JSON fields against 42-97 for a sentence).
* **Improvement** — decides whether the rows that keep the call are days or
  weeks of card. § 12b raised the bar: on those rows (tier 0) the 35B merge
  beats the best single caption by +0.111 [+0.065, +0.155], so a cheaper arm
  has to reconcile, not just paraphrase. **Yardstick:** subj@12 on the `opus` set, paired against
  0.414, at a stated calls/min - the § 9 design, `attrs.run` per arm over the
  same ids with `blind=True`, bootstrapped.
* **Code ready** — partial. The harness is `attrs.run(blind=True)` plus § 9's
  paired bootstrap, and `qwen3:14b` is already pulled; the schema-split arm
  needs the prompt cutting in two.
* **Time** — ~2h of card per arm, three arms. Do it on the uncorroborated
  rows, which are the ones that keep the call, not on all 694k.

Entry 3 asked whether a *smaller model* could write the merge and the answer is
no (§ 9). It never asked the other half: **what the call is actually paying
for**. `qwen-daily` takes 8.4s per row, and entry 0 already found the analogous
answer on the vision side — the schema-constrained decode, not the model, was
the slow part there (11.2 img/min for eleven JSON fields against 42-97 for a
sentence). Nothing has separated those two costs on the text side.

Three arms, on the uncorroborated rows that keep the call rather than on all
694k — and note what they have to clear: on exactly those rows the merge is
worth +0.111 over the best single caption (§ 12b), which is the number an arm
that reconciles less will lose first:
an intermediate size (9-14B, and `qwen3:14b` is already pulled); the same
35B with the facet schema split off from the caption, so the sentence is not
paid for at grammar-constrained rates; and the same 35B at a shorter prompt
(the eleven `DESCRIBERS` blurbs and the facts block are re-sent per row).

**Yardstick:** subj@12 on the `opus` set, paired against 0.414, at a stated
calls/min — the same paired design as § 9 (re-run `attrs.run` per arm
over the same ids with `blind=True`, bootstrap the difference). **Cost:** ~2h of card per arm, and it decides whether
the remaining rows are days or weeks.

## 1. Fine-tune the embedder on our own pairs → `emb_pixel`

* **Status quo** — `emb_pixel` is trained, evaluated and deployed:
  `--freeze-image` lifted caption AUC 0.9612 -> 0.9926 and fine grain 0.8761 ->
  0.9156, the image tower is bit-identical so no re-embed was owed, and `align`
  runs on it corpus-wide at `GATE` 0.109.
* **Improvement** — what is left is a second epoch (29% more data since
  `hf:lpc-4view`'s 56,581 per-image captions landed), and then the image tower,
  which needs per-image supervision plus a drift penalty. **Yardstick:** tag
  AUC no worse than 0.6247 with the caption gain intact; `pad bench embed
  siglip2,pixel` first, because it embeds its own 500 images.
* **Code ready** — yes. `pad finetune`, the `TEXTCACHE` resume, the validation
  curve and the bench all exist and have been run end to end.
* **Time** — ~5h of card per epoch, plus the build. The wider cutover (notpix,
  dupes, outliers, sheetness are calibrated on siglip2 cosines) is a separate
  decision, not part of this.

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

## 13. `notpix` names a class now, and nothing is retired for it

* **Status quo** — `FLOOR` (+0.049) catches 17% of real negatives and nothing
  ever built the cutoff above it, so photographs, 3D screenshots and UI grabs
  sit in the corpus - about 15,000 of them in `reddit:PixelArt` alone.
* **Improvement** — the column stops being a filter and becomes a label.
  `/label?q=notpix` walks the band worst-first and asks what each image *is*,
  writing `images.human_medium` from `attrs.MEDIA` (now nine values: the seven
  it had plus `screenshot` and `user interface or text`). **82,110 images** are
  above 0.000 today. **Yardstick:** precision of the ranking at each candidate
  cutoff - not to retire on, but to know what the column is worth and to give
  `attrs` a class it does not have to guess.
* **Code ready** — the queue is **built**: `/label?q=notpix`, worst score
  first, `enter` for "yes this is pixel art" and `n` for "no", and the tally
  under it is `notpix.precision()` at three candidate cutoffs, live as the
  queue is worked. What is not written: the extended `NOT_PIXEL` list, the
  wider `NOT_PIXEL` prompt list. The retirement rule is **not** to be
  written, and the `rejects`-has-no-`id` prerequisite goes with it.
* **Time** — the labels, which are a person and no card, and then hours. It
  runs in parallel with entry 14 and from the same phone.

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

**The queue is built and is the next thing to spend a person on.**
`/label?q=notpix` draws worst-score-first from `stats.notpix >= 0.000` -
82,110 images - and asks the one question the column needs: is this pixel art
at all. It is the /label view, so it is the same keystrokes and the same phone
as entry 14, but a **separate queue on purpose**: the band is chosen to be
unrepresentative, and a caption verdict taken from it would go straight into
the subject accuracies entry 14 is building. `label_save` writes exactly one
`is_pixel_art` verdict there and nothing else, and there is a test that fails
if that leaks. `notpix.precision(db)` reports the fraction at 0.000, 0.020 and
`FLOOR`, and the /label tally shows it while the queue is worked, so the
measurement arrives with the labels instead of after them.

**Nothing is retired for this, decided 2026-09-03.** A photograph in a pixel
art corpus is a labelled photograph, not a mistake to delete: the class is a
handle every downstream task can use - filter the fine-tune pairs on it,
condition on it, or ask for exactly the digital paintings - and throwing the
rows away destroys information to save nothing, since the corpus is not short
of disk. So `images.human_medium` holds what a person said the image is,
`attrs` gets it as a measured fact rather than guessing `medium`, and the
`rejects`-carries-no-`id` prerequisite is moot because nothing is going to
`rejects`.

What is left: extend `NOT_PIXEL` with the classes the scrape exposed and re-run
the § 4e yardstick. That is a GPU pass and a table, not a decision.

## 2. Which Florence-2 task token?

* **Status quo** — `florence()` sends `<MORE_DETAILED_CAPTION>` and
  `caption.PROMPT` never reaches it, so the prompt tuning credited elsewhere
  (0.32 -> 0.40) does not apply to the captioner 96% of the corpus has.
* **Improvement** — possibly throughput *and* accuracy for free: on the 150
  hardest images `<CAPTION>` won at half the cost (74ms vs 145ms). But that was
  measured on failures only. **Yardstick:** a random sample scored by `align`,
  not another failure set. Note the value shrinks as entry 0 replaces these
  captions where it runs.
* **Code ready** — yes: one argument to `caption.florence`, and `pad bench
  caption` is the harness.
* **Time** — hours.

`caption.PROMPT` never reaches Florence-2 — it is task-token driven and
`florence()` sends `<MORE_DETAILED_CAPTION>` and nothing else, so the prompt
tuning the docs credit (subject accuracy 0.32 → 0.40) applies only to the
ollama and HF-chat backends, not to the captioner 96% of the corpus has.

The knob that does exist is the token. On the 150 hardest images `<CAPTION>`
beat `<MORE_DETAILED_CAPTION>` at half the cost (74ms vs 145ms, lift over null
0.026 vs 0.014, word overlap 0.024 vs 0.011). Possibly throughput *and*
accuracy for free — but measured on failures only, so measure it on a random
sample scored by `align` before changing anything. Hours.

## 12. wd-tagger is not usable as labels, and two things leaned on it

* **Status quo** — the tagger runs over 694,338 images at `thresh=0.35` and
  stores tag *names* only, so nothing downstream can filter by confidence. It
  names the subject 0.129 of the time and roughly half a hand-checked sample
  carries at least one wrong tag.
* **Improvement** — re-run storing confidences and state a usable threshold
  with a number behind it, or say there isn't one. Already settled: `image_tags`
  must not surface these as subject evidence, while `bench.agreement` may keep
  counting them, because its corroboration is worth as much as florence2's.
  **Yardstick:** precision against the hand-labelled subjects, per confidence
  band.
* **Code ready** — partial. The stage runs and is fast; the confidence column
  and the re-run are not written.
* **Time** — a column, ~3h of card to re-tag, and a measurement.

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

**Half of it is now free.** /label's tag chips write one verdict per (image,
tag) - untouched is right, a tap is wrong - so `bench.tag_precision` reports
per-tag human precision from labels produced while the subject is being judged
anyway. That is the measurement the confidence column was wanted for, and it
arrives without the ~3h re-tag. What the re-run still buys is the *threshold*:
precision per confidence band, which no amount of labelling can recover from a
column that dropped the confidences.

So: (a) re-run the tagger storing confidences, in a new column, and measure
precision against the hand-labelled subjects before trusting any threshold;
(b) if it is salvageable only above some high confidence, say so with the
number. What is settled is (c): `image_tags` must not surface these as
evidence about the subject - 0.129 - while `bench.agreement` may keep counting
them as corroboration.

## 4. Promote `neighbours` from last resort to a primary source

* **Status quo** — the stage fires on 1.7% of the corpus, only where every
  other source has already failed, and 9,324 rows are pending.
* **Improvement** — the material is better than any captioner: at k=16, 44.9%
  of images have a neighbour whose own human text names their subject, against
  qwen3-vl's 38.9%. The extraction is the hard half - a model-free vote tops out
  at 0.412 precision. **Yardstick:** subject accuracy on the `opus` set for the
  images it fires on, against 0.389 for captioning them instead, at a stated
  cost per image.
* **Code ready** — partial. The stage exists, is resumable and now reaches
  zero; the coverage figures want re-measuring on the collapsed texts, and
  promoting it means moving a threshold, not writing a pass.
* **Time** — a measurement plus a threshold change. Do it after entry 1 *if*
  that reaches the image tower - the ceiling is a property of `emb_image`.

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

Since 2026-09-03 the stage also answers the flagged images it cannot look up
at all (no vector, no neighbour text) with `""` rather than skipping them, so
its 9,324 pending rows are now a set that reaches zero. That changes the
denominator of any coverage number measured from the pending count.

**Yardstick:** subject accuracy on the `opus` set for the images the stage
fires on, against 0.389 for captioning them instead, at a stated cost per
image. Do it after entry 1 *if* entry 1 reaches the image tower — the ceiling
above is a property of `emb_image`, and a `--freeze-image` run does not move
it. Keep `QUORUM`; it is what stops it inventing subjects.

## 5. `verify-tags`: score the facets, not just the captions

* **Status quo** — `align` scores the captioners' input at stage 9; `attrs`
  emits `objects`, `characters`, `items` and `scenery` at stage 13 and nothing
  scores those against the image, so a tag can reach the training conditioning
  because one LLM inferred it from a sentence that scored 0.05.
* **Improvement** — a `tag_align` row per (image, tag): one dot product against
  a stored vector plus one text forward per distinct tag, minutes corpus-wide.
  A ranking, not a gate - tag-level AUC is 0.68-0.76, and at a 1% false-positive
  cutoff only 25% of true tags survive. **Yardstick:** that AUC, and what a
  loose and a strict cutoff each keep.
* **Code ready** — no. `align` is the template - same shape, same cost - but
  the table and the pass are unwritten.
* **Time** — about a day. Revisit after entry 1, which raises the AUC this
  stage inherits.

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

## 11. The biggest slice of the corpus is the one with no usable text

* **Status quo** — `hf:opengameart` is 264,378 images, 38% of the corpus, and
  contributes 2.8% of the fine-tune pairs. There is no per-image text on those
  rows - 1,089 distinct tag strings and 1,143 distinct descriptions across all
  of them - and generating it scores 0.08, with 40% having no determinable
  subject at all.
* **Improvement** — none to build: this entry is the constraint the others have
  to respect. It says entry 7 must not be pointed at these rows, and entry 1's
  eval wants a per-source breakdown before `emb_pixel` replaces `emb_image`
  anywhere. What it no longer says is that entry 8 will thin the slice out:
  100.0% of it is uncorroborated, which is where the merge earns its call.
  **Yardstick:** that per-source breakdown.
* **Code ready** — n/a. A finding, plus one query.
* **Time** — an hour for the breakdown.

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

**What to do with the slice is now an open question again, not entry 8's.**
This entry used to end "let it abstain on subject and contribute the facets
that *are* reliable". Both halves lost their support on 2026-09-03. It is
**100.0% uncorroborated**, which § 12b says is where the 35B merge does its
only measurable work (+0.111 over the best single caption) - so the abstention
would be taken from the one pass that helps here, and skipping the call
outright would cut 264k of the rows most in need of it. And the facets are
thinner than "reliable" suggests: `time_of_day` and `setting` are escape
hatches on ~96% of uncorroborated rows, leaving `medium`, `perspective` and
`style`. What is actually owed is a measurement of what those three are worth
on this slice, which is the same measurement entry 8 now waits on.

## 7. CapFilt round two: fine-tune the captioner

* **Status quo** — the captioner 96% of the corpus has is an out-of-domain
  model nobody trained here, and entry 0 is buying its way around that one
  slice at a time.
* **Improvement** — mine (image, caption) pairs at scale with the sharpened
  filter and fine-tune Florence-2 on them; each round measurable on a held-out
  GT slice. **Yardstick:** subj@12 on `opus` against the model it replaces.
* **Code ready** — no. There is no training script for the captioner, and it is
  deliberately second: filtering with an out-of-domain judge would bake today's
  errors into the next model.
* **Time** — days of card per round, which is why it is last of the live
  entries.

Once `emb_pixel` sharpens the filter, mine (image, caption) pairs at scale and
fine-tune Florence-2 on them. Deliberately second: filtering with an
out-of-domain judge would bake today's errors into the next model. Each round
is measurable on a held-out GT slice.

## 9. The abort has no repro any more, and the report waits on one

* **Status quo** — the crash is routed around (`raw_text` de-duplicates,
  `pipeline._drain` gives the lane back after 8 failures) and, re-tested on
  2026-09-03, **it no longer fires**: 65 requests of real corpus text in the
  shape that crashed it, same build, same model, 0 aborts (docs/measured.md
  § 11). The stderr capture is done, and it was not the `logLevel` change this
  entry assumed: llama-swap logs no upstream output at any level, so it is a
  wrapper script the `llama` macro points at, verified carrying stderr.
* **Improvement** — an upstream bug report, once there is a repro that fires.
  **Yardstick:** the report's own repro aborts on demand before it is filed.
* **Code ready** — n/a. What is missing is not code, it is a crashing prompt:
  the texts that crashed it on 2026-09-02 were never recorded, and today's
  corpus no longer produces the shape often enough to find one by sampling.
* **Time** — ten minutes to file, once something crashes again. Zero until then.

**Do not file it as it stands.** A bug report whose repro does not reproduce is
worse than none, and this crash has now had its conditions written down wrong
twice: first `-np` and `-c 8192`, which were a coincidence, then "two
near-identical long lines", which 65 prompts could not make fire. The de-
duplication and `_drain` are right on their own terms and stay either way.

**What to do instead is cheap and passive.** The capture is in place, so the
next upstream death arrives with the stderr attached; keep the prompt that
caused it. `attrs._ask` and `caption.llamaswap` both go through
`util.urlopen_retry` now, so a death is survivable while it is being recorded.
That is the only thing standing between this entry and a filable report.

## 3. `attrs` is 68 days and no smaller model fixes it — RULED OUT, see entry 8

* **Status quo** — ruled out. Over all 809 scorable `opus` subjects
  `qwen3:1.7b` scores 0.375 against `qwen-daily`'s 0.414 (paired **-0.040, CI
  [-0.074, -0.006]**) at 58.6 calls/min against 7.1, with 2.0% of answers
  truncated JSON that would sit pending forever. `qwen3:4b` is worse *and*
  slower. Agreement-based routing finds no safe stratum.
* **Improvement** — none. Kept as a number so it is not re-proposed; what is
  left of it is arithmetic that belongs to entry 8 (which rows deserve the
  call) and the one untested arm, an intermediate size, which belongs to
  entry 15.
* **Code ready** — n/a.
* **Time** — none. Do not re-run this.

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
the row count, not before - and on the rows that survive that cut, which § 12b
says are the uncorroborated ones.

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
* skipping `attrs` on the uncorroborated 55% of the corpus to save 37 of its
  68 days: those are the only rows where the merge measurably does anything,
  +0.111 [+0.065, +0.155] against +0.023 [-0.034, +0.079] above the line
  (§ 12b, entry 8). The cut that survives is the other side of the line.
* `attrs` abstaining on subject below the tier boundary: built, measured and
  reverted the same day. Its case was the top caption's 0.244; after the merge
  the number is 0.353, and the abstention destroys that by construction on 55%
  of the corpus (§ 12b). Re-addable in three lines if the conditioning argument
  is taken deliberately.
