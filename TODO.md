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
promoted entry moves up the file and keeps its number. A number that is no
longer here has been spent, not renumbered, and the last line of this file says
where each one went; 24 and 27 are the exception, folded into entry 5 because an
entry whose next action belongs to another entry's hours is not an entry.

The file is then cut in two, because the ordering above hides the only
constraint that decides what can be started *today*: **Runs without the card**
and **Needs the GPU**. One 4070 holds one model, so the second list competes
with `pad run` and the first does not — and the pipeline is mid-pass most of
the time, so "what can I do in parallel" is a question this file was being
re-read end to end to answer. The split is a projection of the one ordering,
not a second ranking: an entry keeps its place relative to every other entry,
and moving it between lists means its next action changed, not its value.

---

## Where this stands (2026-09-08)

**The counts, today.** The corpus is **1,037,304** images. `attrs` pending is
**367,284** at ~119 calls/min - **2 days** - and `caption-joycaption` holds
1,036,009 rows it is never meant to finish; the rest is `embed-text` refilling
behind entry 1's second run, and small change (`align` 2,048, `neighbours`
4,475, `notpix` 10). The answer key is **1,097 labelled
images / 1,863 answers** (`dither` 883, `viewpoint` 310, `edges` 287,
`outline` 194, plus 189 parked as `edges@v2` and 93 as `edges@v1`), and the caption ruler
is 866 `gt-opus` subjects plus **784 verdicts over 116 images**.

**The SEEN half of `facets.py` is answered, and three of the four answers are
instruments rather than probes.** `outline` is settled and stops collecting
(§ 14aj: 0.791 [0.719, 0.852] against a 0.544 majority, and wd-tagger's tags
*cost* 2.5 points). `viewpoint` is resolved and weak (§ 14ak: 0.651 alone fails
its threshold, SigLIP2+tags clears by 0.021, and what it learned is
flat-vs-not). `dither` and `edges` are hand-written arithmetic - `stats.dither`
and `stats.aa`, both CPU stages - and both ship as **precision at a coverage**,
never as accuracy at full coverage (§ 14af). The one open collection is still
`edges`: the 189 parked v2 answers came back through the three-value card,
which turned a below-chance question into a 0.681 probe still 0.03 short of the
bar (§ 14az).

**The draw is one deck** (§ 14av). `label_queue` used to hold five answers to
the same question; need is now `spend / entitlement` summed over five axes,
smallest first, at 3.8s per 400 cards. `?q=viewpoint|outline|dither|edges` are
gone; the decks are `/label`, `?q=attrs`, `?q=members`, `?q=tags`, `?q=notpix`.

**A second answerer is a check on the key, not a labeller** (§ 14aw). 60 cards,
a blind Claude arm and a blind qwen3-vl arm, both committed before the reveal:
qwen answered the majority class 58 times in 60 on a stratum built to be half
positive and is ruled out for the second time; Claude scores 0.950 on `dither`
and 0.767 on `outline`, but the instrument already stored beats it on both
(`stats.dither >= 0.02` is 0.966 on the same cards, the `outline` probe 19/21).
It disagreed with the key on three cells and was wrong on all three, which is
what a key survives - so run it as a periodic audit and nothing else.

**Entry 1's second run finished on 2026-09-06 and was collected a day late, on
the E-cores, with the pipeline up** (§ 14ax). It is **0.0010 caption AUC below
the first** - equivalent within ±0.003, a tenth of what the fine-tune itself was
worth - so 2.08x the training pairs bought nothing, and it was never an "epoch"
either: `finetune.train` reloads base SigLIP2 every time. Two things came with
it. The entry's own prescribed yardstick, `pad bench embed`, **cannot see a
`--freeze-image` run at all** - the whole 0.004 it reports is bf16 save-rounding
moving two images of 500. And `align.MODEL` is `"pixel"`, so every `align` score
written since 04:09 came from the new text tower against a `GATE` (0.109)
calibrated on the old one; nothing is owed a re-score on that bound, but nobody
decided to swap it.

**`stats.noise` is a new axis and it closed its own entry** (§ 14ay). Four
outliers that looked like ingest damage are reddit's own file - byte-identical
re-download, `derived/` at `maxdiff == 0` - and the clean version on the post
page is `preview.redd.it`, downscaled *and* lossily re-encoded, which is what
erases per-channel noise. The axis reads **0 at the corpus p95 and 1 at the
p99** and its worth is the 3,393 images it names whose high-frequency content
**is** the artist's: CRT filters, deliberate grain, film effects, all of which
were ranking in `/outliers` on `n_colors` and `entropy` where an ordinary
painting also ranks. Only **142** carry injected grain and **91** are
repairable, so the repair is declined and entry 33 is spent - and the census
caught what no output gate could, an FFT locking onto the *content's*
periodicity (3x42, 60x32) rather than the pixel grid, which square pixels rule
out and a refit error does not.

**Entry 1's image tower has supervision after all, and it is free** (§ 14ba).
The reason that half never started was that per-image labels do not exist -
wd-tagger's tags are a frequency prior, the answer key is 1,097 images. But
`variants` proves **55,285 families over 393,127 images** by exact copy and
recolour, and those are positive pairs. Read off stored vectors with no card,
**42% of families (210 of 500) have an unrelated image in a random 20,000
sitting closer than the family's own weakest link**, and it survives the
compression, false-negative, hub and sprite-tile confounds. What binds the entry
now is the cutover: 1.03M vectors re-embedded (~4.7h) and five thresholds
recalibrated, not the LoRA.

**Still open, and cheap: the wd-tagger tag axis.** Tags cover 100% of the
corpus and 32 of them separate `viewpoint` at p<0.01 over 977,310 images
(`no lineart` 29/30 flat, `outdoors` 3/39). They are a comma list inside
`captions`, not a column, so they are the one axis the § 14av draw cannot
`GROUP BY` - a tag table, or the top ~200 tags as a materialised cell, is what
it would take.

**Group-level propagation does not work the way it looks like it should**
(§ 14au). A clean sweep certifies far less than it reads - `hf:lpc-4view` is 13
of 13 `no dithering` over 199,015 images, a 95% purity bound of **0.79**, which
is *worse* than saying "no dithering" over the whole corpus. Groups pay when
they are unusually **impure**, not when they agree with the corpus. And the
§ 2c deck is round-robin over `source`, so any prevalence read off it is a
source-mean: source-weighted, `outline` is **0.844 [0.760, 0.917] outlined**,
not the 0.544 majority its probe is scored against.

### The method lessons these entries left behind

Each one cost a wrong conclusion or a booked pass; each is one line here and a
section in [docs/measured.md](docs/measured.md), which is also where the
narrative that used to fill this file now lives (its index is the map).

* **Split by source, or by class, before quoting a difference.** § 14af,
  § 14ah, § 14u and § 14ai are one bug: a pooled number over a population
  nobody had split. Entry 8 hit it twice in an afternoon and the sign flipped
  between the two samples.
* **Ask a kill-gate of a few hundred rows before booking the pass it gates.**
  Entry 23 waited on a 4h30m re-tag and died to one 400-element forward pass
  (§ 14u); the 45-hour qwen3-vl backfill died to six minutes (§ 14ah).
* **Read the card while the stage runs.** § 14f (85 → 200 img/min) and § 14g
  (9.2x) are the same check, and § 14g's own entry proposed the wrong fix with
  more confidence than the check it prescribed.
* **A single-process bench of a CPU stage is a floor, not an estimate** -
  1.4x low twice, on `dither` and on `aa` (§ 14am).
* **A phase that prints nothing is a phase nobody measures**, and the number
  nobody times is the one in the loop: 4h47m in `variants.group` (§ 13c),
  7.8s per scheduler step (§ 10b), and the half of that fix that only cached
  zeros (§ 10c).

# Runs without the card

Every entry below can be started while `pad run` holds the GPU, and they keep
the order the whole file had: value per hour of work. This is the half to reach
for when the pipeline is mid-pass, which it usually is - the backlog is days of
card at a time, and stopping it to think is the one cost never recovered.
Nothing here reorders relative to anything in the other list; the split is a
projection of one ordering, not a second one.

## 34. Finish the re-clean, and decide what the sheet scores are worth

* **Status quo** — the lossless half is **done** (§ 14bf): 204,322 rows
  re-cleaned, `width/native_w > pixel_scale` is **206,508 -> 0**, one-colour
  images **10,177 -> 25**, and the 465,542 captions written from the destroyed
  pixels are in `<store>/retired-captions-20260908-1356.db` rather than in the
  table. The lossy half (41,323 rows) is running. What is not done: **all
  208,214 repaired rows carry a `sheet` score computed from the damage**, 1,670
  of them positive.
* **Improvement** — the corpus stops carrying decisions made about pixels that
  no longer exist. **Yardstick:** for a sample of the 1,670, does the repaired
  image still read as a sheet - i.e. is the `sheet` column worth re-running at
  all, against the cost of re-cutting.
* **Code ready** — partial. The re-clean and the caption retirement are
  commands and are reversible. `split` is **not** re-runnable as it stands:
  `groups.run` cuts cells into new `images` rows, so re-scoring an
  already-cut sheet duplicates its cells. That guard has to be written (or the
  cells of the affected sheets retired first) before anything resets `sheet`.
* **Time** — the remaining lossy pass is CPU and unattended; the sheet question
  is an hour of looking and a decision, and the re-embed of 208,214 images
  (~1h of card) is what the pipeline will do on its own when it restarts.

The vectors, `stats`, `align` and the variant signatures of every repaired row
were dropped by the pass itself, so those refill from the ordinary pending
sets. `pad variants` + `pad variants --group` is the one manual CPU pass still
owed (167,888 of the repaired rows are in a family, and `_attach_one` only
places rows whose `variant_id` is NULL).

## 35. Walk the `reject_like` queue

* **Status quo** — the 486 hand-rejected images are fractal noise, glitch
  dumps and colour mush. `features.reject` cannot see that class (it fires only
  on blank, tiny and placeholder) and no phrase in `notpix.NOT_PIXEL` names it,
  so the ones a person has not personally looked at are still in the corpus.
* **Improvement** — the same class gets found by its neighbours instead of by
  a rule. **Yardstick:** precision of the ranking at its top - of the first 100
  candidates, how many a person rejects - which is the number entry 13 is
  missing for `notpix`, on a class that entry does not cover.
* **Code ready** — **yes**: `pad reject-like` embeds the rejected files (they
  have no vectors on purpose - `ingest.retire` drops them), scores every kept
  image by cosine to the nearest one, and writes the candidates to
  `image_probes` under `reject_like`. `/images?rejectlike=1` is that queue,
  closest first, with the reject button already on every cell.
* **Time** — one pass (minutes on the card, ~25 minutes of CPU to embed the
  rejects) and then a person, at whatever rate they enjoy. **Ordered after
  entry 34**: the first run's top two dozen are `true_colors = 1` rows, i.e.
  images the cleaner blanked, whose vectors are interchangeable (§ 14be). The
  ranking is unreadable until those pixels are repaired and re-embedded.

`notpix` is not this instrument and now has a number saying so: **AUC 0.6693**
separating these rejects from 50,000 kept images, against 0.92-0.95 on the
classes it was written for (§ 14be, § 4e). The class is noise, and no phrase in
`NOT_PIXEL` names it - which is also the cheapest thing to try first, since
adding phrases costs one CPU pass over stored vectors.

Nothing is retired automatically, for entry 13's reason: a ranking is not a
verdict, and this one is built from 486 judgements about what *one* person
considered junk.

## 30. The attribute answer key, and the instruments to score against it

* **Status quo** — `attrs` emitted ten free-form fields for months and **not one
  was ever compared to a human** (§ 12d): `time_of_day` 98% "not applicable",
  `setting` 97% "no setting", `medium` 99.1% "digital painting", `style` eleven
  synonyms whose every discriminative word is already a wd-tagger tag. Only
  `perspective` carried anything free could not reproduce. Meanwhile five axes
  with real spread - canvas size, colour discipline, sheet role, transparency,
  aspect - are exact, free, on every row, and were in **no schema at all**.
* **Improvement** — sort attributes by *who can answer them*, which is what
  `pad/facets.py` holds. MEASURED is arithmetic over columns that exist. SEEN is
  `facets.ASKED` - `viewpoint`, `outline`, `dither`, `edges` - the only bucket
  that needs a human key, collected one keystroke at a time in `/label`. SAID is
  the caption sentence, where a setting costs nothing and applies only when it
  applies. **Yardstick:** per attribute, the majority class, a probe on stored
  vectors, a probe on tags, a hand-written detector, and the VLM - buy the
  cheapest that clears, and clear means **precision at a coverage against the
  0.86 inter-annotator bar** (§ 14af), never accuracy at full coverage.
* **Code ready** — collector, decks, probes and detectors are all built and
  running: `facets.ASKED`, the `attributes` table, the one-deck draw of § 14av,
  `pad probe` → `image_probes`, `pad/dither.py`, `pad/aa.py`, and
  `tests/test_facets.py`.
* **Time** — labelling is the long pole and it is a person, not a machine. No
  card at all.

**Where each of the four stands** (1,651 answers over 1,097 images today):

| attribute | answers | what answers it | state |
|---|---|---|---|
| `outline` | 194 | SigLIP2 probe, `image_probes` | **settled**, stop collecting: 0.791 [0.719, 0.852] against a 0.544 majority, McNemar 52/13 p<0.001, shipped at 622,421 rows / cov 0.60 (§ 14aj, § 14ai) |
| `viewpoint` | 310 | SigLIP2 + tags, marginally | **resolved and weak**: 0.676 clears the baseline by 0.021, what it learned is flat-vs-not, and at the coverage that flattered it the probe answers "flat" for 100% of rows (§ 14ak, § 14ai) |
| `dither` | 883 | `stats.dither`, 2x2 checkerboards | **instrument, not probe**: 0.761 [0.668, 0.844] over 8,122 rows at >= 0.056, or 0.861 over 239 at >= 0.30 - 0.10 of precision for 34x the coverage (§ 14at). The deck is exhausted |
| `edges` | 287 | SigLIP2 probe, 0.03 short | **answerable at last and not yet shippable**: 0.681 [0.620, 0.738] three-class against a 0.418 majority where the v2 key was *below chance*, and it answers all three values on the corpus - but 0.830 [0.742, 0.898] at cov 0.40, flat from 0.20 to 0.60, against the 0.86 bar (§ 14az). `aa <= 0.0033` still ships, as `!= anti-aliased` (0.976); as `hard pixels` it fell 0.957 -> 0.786 when the third value arrived |

**Three things this entry settled for good:**

* **A SEEN column ships as precision at a coverage** (§ 14af, § 14ai). The
  consumer at the top of `facets.py` is generator conditioning, and the
  alternative to a wrong token is *no token*. Two corrections came with it: a
  coverage transfers between the key's confidence distribution and the corpus's,
  a threshold does not - and **look at the answered class distribution, not only
  the precision**, which is what caught `viewpoint` stating one value for every
  row it answered.
* **The negative tail is the shippable half, twice over.** Zero blend pixels
  *proves* no anti-aliasing; many blend pixels are also a gradient, a soft
  shadow or a resaved JPEG. Same for dither's low end. A conditioning column
  ships on precision at a coverage because one direction of the evidence is
  proof and the other is a hint.
* **The question is the lever, not the model.** All four registered backbones
  ceiling at ~0.75 on `outline` and do not separate paired (§ 14ae), and
  `edges` and `dither` were *below chance* on every one of them - but `edges`
  now scores 0.681 on the identical vectors, because the v2 class was 61% a
  mixture of two phenomena and a probe cannot fit a label that means two
  things (§ 14az). The invariance was in the key. qwen3-vl is ruled out
  twice (§ 14ac, § 14aw) and a blind Claude arm is a check, not a labeller. What
  is left is the key itself: `outline`'s 22-point CI is the key's width, not the
  probe's.

**What to do next, in order.** (1) **Keep working the `edges` deck, from the
fresh draw.** The re-ask worklist is spent - 176 of 182 came back - and it did
its job: the key went 75 -> 251 and the probe went from below chance to 0.681
(§ 14az). It is now 0.03 of precision short of shipping and the shortage is
n, not a model: every feature tried is inside every other's CI, and 77% of the
key is those re-asks, where the probe scores 0.742 against 0.614 on the 57
§ 14av rows. **Yardstick: precision at cov 0.40 whose lower CI bound clears
0.86**, re-read in three minutes with `.venv/bin/python -m probes.edges_v3`.
**400 cards are queued and waiting**: `~/Datasets/PixelArtDatastore/worklist.tsv`
holds the § 14av `edges` draw, so `/label?q=attrs` serves them first with no
url to remember, and they track the corpus on `aa` where the last list was
built aa-high (§ 14az). Refill it from `browse.label_queue("attrs", "edges")`.
(2) The **wd-tagger tag axis**: 32 tags
separate `viewpoint` at p<0.01 over 977,310 images and tags are the one axis the
§ 14av draw cannot `GROUP BY`, because they are a comma list in `captions`
rather than a column. A tag table, or the top ~200 tags as a materialised cell.
It has a second consumer now: `image_tags`' 47 `source` tags alone score
`edges` at 0.673, on the 30% of the corpus that has any (§ 14az).
(3) The `dither` bin 0.18-0.32 still holds one non-top-first label, which is
what makes the `>= 0.10` precision row in § 14at an artifact. (4) The next
`outline` labels are worth most in `hf:opengameart` (4 answers), `hf:lpc-4view`
(8) and `reddit:PixelArt` (10) - 87% of the corpus between them (§ 14au).

**Why the probe comes before the VLM, every time.** We hold a 1152-dim vector
for every image, already paid for, and use it only for dedup, retrieval and
`align`. A linear probe on it is *minutes of CPU*; a VLM pass is days of card.
That is three orders of magnitude, and the only reason no probe existed was that
there were no labels to fit one on. This entry is those labels.

**Two gates on the deck's population, both in.** `stats.notpix < 0` keeps
photographs out (`edges` unclear falls 14% -> 5% on 18% of rows), and
`pixelgpt-contactsheet` / `hf:lpc-4view` were excluded by name because
`images.sheet` said 0 for all of them - the real fix was the sheet detector's
packed-sheet blind spot, § 14ag.

## 5. `verify-tags`: the ensemble is 0.8038 and nothing reads it yet

* **Status quo** — `align` scores the captioners' input at stage 9; nothing
  scores a tag. Three candidates are now measured on one harness
  (docs/measured.md § 14p) and the ranking is not close: the whole-image
  cosine **0.9348**, the cross-instrument vote 0.7108, SAM3's presence head
  0.6967 — on hand-written subjects. On wd-tagger's own tags, which is what a
  verifier would police, the same cosine is **0.6170** and everything else is
  under 0.56. The 98-99% precision this entry originally wanted is not
  reachable from any single one of them.
* **Improvement** — a logistic regression over the six features the cluster
  produced, with the cosine as the base term rather than a rival:
  wd-tagger's own probability, the cosine z, the cross-instrument agreement
  count, the neighbour fraction, family consistency,
  and the tag's corpus frequency. **Yardstick:** AUC on entry 25's negative
  control against the best single feature, cross-validated; and the loose/strict
  operating points it implies, read off FPR rather than precision.
* **Code ready** — **yes, and the feature list is finished** (`pad verify
  --ensemble`, docs/measured.md § 14r, § 14z). Entry 26's neighbour vote landed
  on 2026-09-05 and took the pooled `tags` fit from **0.7262 to 0.8038**
  [0.785, 0.822] - non-overlapping CIs, +0.078, against the +0.010 this entry
  predicted for it. `neighbour` alone (0.7526 on 84.3% of pairs) outscores the
  whole six-feature ensemble it joined, and carries the largest weight in the
  refit by 3.6x. Of the three features that could still have moved this, **23
  is dead** (§ 14u), **26 is in** (§ 14z) and **28 is priced out corpus-wide**,
  so there is nothing left to add and 0.8038 is the number.
* **Time** — hours, and what is left is no longer the model. The owed re-run
  is **done and it found nothing** (§ 14z): the pre-re-embed fit was 0.7266 and
  the post-re-embed fit of the identical draw is 0.7262, a difference of 1/50th
  of the CI half-width, so every number in § 14n, § 14p, § 14r and § 14x can be
  read as written. What is open is the second half of **Improvement** - the
  loose and strict operating points, read off FPR - and the fact that no stage,
  view or column consumes this scorer today. Two of its instructions are already measured:
  an unweighted rank-sum of `family`, `cosine` and `agree` scores **0.6236**
  against `family` alone at 0.7779 (§ 14p), so the weights are the point; and
  silence has to enter the model as its own term, because a tie substituted
  with a floor misranks every row the instrument never spoke for. The verdict
  set (450 over 38 images today, § 14o's 184/25 superseded) fits three or four
  features, not per-tag calibration - which `/label?q=tags` now collects for
  (§ 14ao), at whatever rate someone works it.

**SAM3 is answered and it is not the instrument this entry hoped for.** Entry
5's step 1 was a kill-gate and it failed: pooled AUC 0.697 [0.646, 0.745]
against the cosine's 0.9348 on the same 200 rows (§ 14p — § 14n called that
"inside the incumbent's band" by comparing against a figure from another
setup, and it is not). The size split is the reason and it is not
subtle — 0.812 above 128px against 0.650 below 32px, where the true noun fires
6-10% of the time. Our corpus is 38% `hf:opengameart`, mostly sprites. Worse
for the premise, **mask area scores 0.557**: the localisation that was supposed
to beat a similarity score carries nothing, and what does work is a single
scene-level presence scalar — the same class of instrument as the cosine.
Nearest-neighbour upscaling to 512 does not rescue the small end.

**The two features that used to be their own entries are folded in here**, on
the rule that an entry whose next action belongs to another entry's hours is
not an entry. **The family vote** (entry 27, § 14p) asks whether an image's
recolour siblings carry the tag: **AUC 0.7779** on the 45.5% of pairs it speaks
for, against the cosine's 0.6310 on the same rows, for one scan of `images` -
the better scorer and the worse instrument, and the least *independent* one
here, since a recolour is near-identical input. **Cross-instrument agreement**
(entry 24, § 14p) is AUC 0.7108 on hand-written subjects and 0.5587 on
wd-tagger's own tags, so it is not a verifier - but `agree:qwen3-vl` separates
**3.8%** of pairs and is right on **0.842** of them, the highest accuracy any
instrument reached on either draw, and its coverage is qwen3-vl's caption
coverage (41.2%, which does *not* grow on its own: there is no
`caption-qwen3-vl` stage, and the backfill was priced and killed in § 14ah).
`source` tags are not a fourth opinion - they separate 0.3% of pairs and lose
the ones they separate. Neither needs a corpus-wide column until something
consumes the ensemble, and a column is DDL, a `pad migrate` and an exclusive
lock.

SAM3 keeps a narrow use: a >=128px export set, as one feature among several,
never as a gate. **SAM3.1 remains unmeasured** — it ships only the original
`.pt`, and `convert_sam3_to_hf.py` maps *none* of it (1468 missing keys, 1867
unexpected, silently, under `strict=False`). The run that appeared to score it
was scoring a randomly initialised model. It needs a hand-written key map for
the multiplex layout before it is worth an hour of anything.

## 14. The ruler is now the limiting instrument, not the models

* **Status quo** — **866 hand-labelled subjects** (`captions.model='gt-opus'`,
  ~800 of them scorable) give a 95% CI of about +/-0.035 on one arm and on a
  paired difference, which is exactly the size of every difference this list
  argues about. § 9 is the illustration: at n=200 the small merge model looked
  indistinguishable (-0.021, CI [-0.086, +0.043]) and at n=809 it was a real
  loss. Two of the last five experiments were re-run for that reason.
* **Improvement** — 1,200 more labels (~2,000 total) halve the CI to +/-0.022
  and settle entries 2 and 4 and the small-sprite half of § 2d, none of which
  is resolvable today. **Yardstick:** CI width on a paired difference, read
  from `verdicts` directly rather than estimated by a word match.
* **Code ready** — yes. `/label` is built, works from a phone, and writes to
  the two places `bench` already reads (`verdicts`, `captions.model='gt-human'`).
* **Time** — human hours, and no card. It competes only with entry 30 for the
  same person, which is the real scheduling question on this half of the file.

**The 866 are `gt-opus` captions, not hand-typed ones**, and the distinction is
where this entry keeps being misquoted. What a person has actually judged in
`/label` is **784 verdicts over 116 images** (2026-09-07), and they are not one
ruler: 477 tag verdicts over 53 images (§ 14o's 184/25 superseded; `/label?q=tags`
asks for these directly, § 14ao), 76 `is_pixel_art` from entry 13's queue, ~220
caption verdicts, 1 duplicate pair from `/pairs`. Exactly **two** typed subjects
exist (`gt-human`). So say which ruler is meant: `bench.verdicts` reads the
verdict half, the subj@12 arms read the `gt-opus` set, and only the second one
can score a *future* captioner.

**The tool.** One image and one question - a single caption ("does this describe
it?"), a single wd-tagger tag ("knight?"), or the class chips - `y`/`n` and the
next card is up. Twelve decisions on one card was the reason a session ended
early; an image comes back a few cards later carrying a question it has no
verdict for yet, so every field fills in anyway. An image whose every caption
was rejected comes back once more asking you to type what it is, and the queue
does not release it until that line exists. It works from a phone (swipe
right/left, thumb buttons for skip/reject/undo, long-press for a 5x loupe,
§ 14am), which is the point: this is the one task that needs no machine.
`./restart-browse.sh` serves it on the LAN - read `serve()`'s warning first, it
serves files by path and has no auth.

**A verdict is per (image, caption)**, so a captioner's subject accuracy is read
directly from a person rather than estimated by `subject_hit`'s word match -
which also removes the length effect `BUDGET` exists to control, since a person
reading 89 words is not fooled by them. Typed subjects go to `gt-human` and pool
with `gt-opus` in `evalset`. The queue is the § 2c hash draw, round-robin over
sources, restricted to images with a third caption beyond the two everything
has. `n` records "not pixel art" as a verdict rather than retiring the row,
which is the labelled sample entry 13 needs and keeps the id and the embedding a
precision measurement is computed from.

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
  runs in parallel with entry 14 and from the same phone. **Started**: 76
  `is_pixel_art` verdicts and **71 `human_medium` rows** as of 2026-09-07, which
  is a beginning and not yet a precision curve.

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

## 16. Judge the variant families in `/pairs`

* **Status quo** — `pad variants` proved 29,938 families over 238,839 images
  and `attrs` now runs once per family, which is ~18 days of card it does not
  spend (docs/measured.md § 13, § 13b, § 14k). **The classifier that built the
  families has never been judged by a person.** A wrong `copy` or `recolour`
  silently gives one image another image's facets through `image_facets`.
* **Improvement** — work `/pairs` until the confusion matrix has a usable
  denominator. **Yardstick:** precision of `copy` and of `recolour` over the
  judged pairs, per relation; anything below ~0.98 on `copy` is a bug in
  `variants`, not a threshold to tune, because both relations are proved
  exactly rather than scored.
* **Code ready** — yes, and nothing else is owed: `/pairs`, `pad variants
  --audit`, and `pad restore --relation` to reverse a class of them.
* **Time** — a person, no card. 11 pairs judged so far, which is not a
  denominator.

# Needs the GPU

Same ordering, but the unit is hours of card and these compete with `pad run`
rather than with each other. The question is not "is this worth doing" but "is
this worth stopping a pass that is already booked", and for the next three days
that pass is `attrs`. Two things follow from the backlog being *short* for the
first time: an entry that shortens `attrs` is worth much less than it was
(entry 15 has fallen for exactly that reason), and an entry that re-captions or
re-tags the corpus now costs far more than its own hours suggest, because every
stage below it is at zero pending - a changed caption drags `embed-text` and
`align` behind it over a million rows however cheap the model is (entry 2 was
repriced on exactly this and fell to second-last).

## 12. wd-tagger is not usable as labels, and two things leaned on it

* **Status quo** — the tagger runs over 845,423 images at `thresh=0.35` and
  stores tag *names* only, so nothing downstream can filter by confidence. The
  channel-order bug is fixed and the corpus is re-tagged (§ 14i), and on honest
  input it names the subject **0.140** [0.117, 0.164] and corroborates at
  **0.509** - both inside the intervals of the swapped-input numbers this entry
  was written on (docs/measured.md § 14j).
* **Improvement** — what is left is the *threshold*: store confidences and
  state a usable one with a number behind it, or say there isn't one. Settled
  either way: `image_tags` must not surface these as subject evidence, while
  `bench.agreement` may keep counting them, because its corroboration is worth
  as much as florence2's. **Yardstick:** precision against the hand-labelled
  subjects, per confidence band.
* **Code ready** — partial. The stage runs, is fast and is fed the right
  channel order; the confidence column is not written.
* **Time** — a column, a migration, ~4.5h of card to re-tag a third time, and
  a measurement. That price bought a corpus-wide correction last time; this
  time it buys one number, which is why this entry sits where it does - and
  § 14u took a bite out of that number too. Entry 23 wanted the same column
  as a verifier feature and the sample said no (0.5564 on the `opus` control,
  0.3382 on the non-circular tags subset), so what is left to buy is precision
  per band against human labels, which is a narrower claim than the one that
  justified the pass.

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

**Half of it is now free.** /label asks about tags one at a time - "knight?",
yes or no - writing one verdict per (image, tag), so `bench.tag_precision` reports
per-tag human precision from labels produced while the subject is being judged
anyway. That is the measurement the confidence column was wanted for, and it
arrives without the ~3h re-tag. What the re-run still buys is the *threshold*:
precision per confidence band, which no amount of labelling can recover from a
column that dropped the confidences.

**And every number in this entry is from the wrong input.** `caption.tagger`
padded to square and handed the model RGB where it was trained on BGR; red and
blue are exchanged in everything it has ever been shown, which is where the
`blue fire` on orange flames came from (docs/measured.md § 14d). Fixed in
`prep`, but the 694k stored rows are not - so 0.129 and "half a hand-checked
sample is wrong" are floors measured on a handicapped model, and the re-run
below is no longer optional bookkeeping.

**The re-run is done and it changed nothing here** (2026-09-05, § 14j). The
tag set changed on 97.9% of images and the colour words are right, but subject
0.129 -> 0.140 and corroboration 0.520 -> 0.509 are both inside the interval,
and the florence2 control moved the same way - so the verdict below was never
an artefact of the channel order. A booru tagger is out of domain on pixel art
for reasons a channel swap had nothing to do with. `bench.tag_precision` is
still unreadable, for a different reason: 10 of its 184 chip verdicts were cast
after the tags were rewritten.

So: (a) re-run the tagger storing confidences, in a new column, and measure
precision against the hand-labelled subjects before trusting any threshold;
(b) if it is salvageable only above some high confidence, say so with the
number. What is settled is (c): `image_tags` must not surface these as
evidence about the subject - 0.129 - while `bench.agreement` may keep counting
them as corroboration.

## 1. Fine-tune the embedder on our own pairs → `emb_pixel`

* **Status quo** — `emb_pixel` is trained, evaluated and deployed:
  `--freeze-image` lifted caption AUC 0.9612 -> 0.9926 and fine grain 0.8761 ->
  0.9156, the image tower is bit-identical so no re-embed was owed, and `align`
  runs on it corpus-wide at `GATE` 0.109.
* **Improvement** — the text tower is finished and **the image tower is now the
  entry**. The second text run is 0.001 *below* the first (§ 14ax): capAUC
  0.9612 -> 0.9916 and tagAUC 0.8761 -> 0.9128 against run 1's 0.9926 / 0.9156,
  equivalent within **±0.003 caption AUC** - a tenth of what the fine-tune
  itself was worth - so **2.08x the pairs (405,918 against 194,937) bought
  nothing measurable** and there is no third run on more of the same text. What
  changed on 2026-09-08 is the reason the image half sat unstarted: it wanted
  per-image supervision nobody had, and **`variants` already proves 55,285
  families over 393,127 images** by exact copy and recolour, which are positive
  pairs that cost nothing. **The gradient is there and it is measured** (§ 14ba,
  `probes/emb_margin.py`, stored vectors only): for **210 of 500 families - 42%
  - some image in a random 20,000 sits closer to a member than the family's own
  weakest link**, and 480 of 500 are within 0.05 of that. It survives its four
  confounds: the space is not compressed (background p50 0.7053, two images of
  20,000 above 0.95), the winning negatives are not near-duplicates `variants`
  missed (phash p50 **30 of 64**, 2 within 8), they are not hubs (198 distinct
  for 210), and it is not explained by image size (42% / 40% / 42% by area).
  Split by *ink* it is strongly structured and that is what the sampler needs to
  know: **26-31% violating at `<=5%` opaque, 44-47% at 5-20%, and 70-80% at
  20-50%** over three draws - the gradient is on tiles that carry real content,
  and the near-empty cells want dropping with one predicate.
  **Yardstick:** `finetune.validate`'s two AUCs with tag AUC no worse than
  0.9128 and the caption gain intact, plus the margin above re-measured on the
  new vectors - *not* `pad bench embed`, see below.
* **Code ready** — **yes, as of 2026-09-08** (§ 14bc). `pad finetune --image`
  is written: `finetune.families()` samples 66,741 pairs over 96,476 images
  above the ink floor, capped at 4 a family; the loss is SigLIP's own sigmoid
  one over image-image; the drift anchor reads the frozen base vectors straight
  out of `emb_image`, so it costs a table read rather than a second tower on a
  12GB card; selection is on the margin with tag AUC as a floor, over 150
  families reserved by `MARGIN_MOD` (leak check 0 of 2,004). The pairs are
  **86% `hf:opengameart`**, so every number off this run wants splitting by
  source before it is quoted. Tested offline
  (`tests/test_finetune_image.py`) and smoke-run on the E-cores - it honours
  `PAD_DEVICE` so a shape bug is not found inside the card window. **The eye
  check is also done** (`probes/violations.py`): the negatives are genuine
  different drawings, so the supervision is not false negatives and the entry
  survived its cheapest kill - and the same sheet is what showed the area split
  was the wrong split. What is *not* written is the cutover.
* **Time** — **the next step is one ~2h card window**, not days: `pad finetune
  --image --limit <n>` with the margin printed every 250 steps is a kill-gate,
  and `attrs` is resumable so stopping it costs the in-flight chunk. Only if
  that moves the violation rate does the rest follow, and then **the binding
  cost is the cutover, not the LoRA**. An
  image tower that moves invalidates all 1.03M stored `emb_image` vectors: a
  re-embed is ~4.7h at 61.5 img/s (§ 14v), and `notpix`, `dupes`, `outliers`,
  `groups.sheetness` and `align`'s `GATE` are five thresholds calibrated on
  siglip2 cosines that each need re-reading. That is what to price, and it is
  why this sits below entry 12 and above entry 4 rather than at the top.

**This entry's own yardstick was the wrong instrument** (§ 14ax). It said to run
`pad bench embed siglip2,pixel` first; under `--freeze-image` the image tower
does not move, so that bench scores the same vectors twice. It reads 0.186 vs
0.190 cat@1, and the weights say why: all 448 vision tensors differ from base by
at most **0.0039 relative**, which is exactly bf16's 2^-8 and the dtype the
merged model is saved in, while 108 of 438 text tensors are genuinely adapted.
Two images of 500 changed rank because of a save-dtype rounding. § 14ae had said
this in one line ("check the cosine first, it costs one line") and the entry
never absorbed it; collecting it cost 20 minutes of E-core.

**One consequence nobody noticed for a day.** `align.MODEL` is `"pixel"` and
`align` computes its text vectors live, so every score written since 04:09 came
from run 2's text tower against a `GATE` (0.109) calibrated on run 1's. On the
bound above nothing is owed a re-score, but the gate is a threshold on a cosine
whose text side was replaced without anyone deciding to. Re-reading it is § 4c's
two AUC curves, on the CPU.

**Why it led this list for so long, and why it does not now.** Every judgement
here is a dot product against `emb_image` - `notpix`, `dupes`, `outliers`,
`groups.sheetness`, `align`, `neighbours`, `pad search` - so one model improved
is eleven stages improved, and in a propose-then-verify pipeline accepted
precision is bounded by the verifier rather than by the proposers. That argument
is intact, and half of it is spent: the text tower is done and more pairs of the
same kind are worth nothing (§ 14ax). The half that is left is the image tower,
which has **no training script** and is the half that *regressed* fine grain the
one time it was adapted (§ 4) - but that adaptation was driven by caption pairs,
not by images. The supervision objection is gone (§ 14ba) and only the build and
the cutover remain, which is why it has moved back above entry 4.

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

**Then, and only then, the image tower.** The supervision is `variants`, not
wd-tagger's tags - those are a frequency prior (§ 14u) and this entry named them
before that was known. 55,285 proved families, a drift penalty anchoring image
embeddings to the frozen base, and a lower LR on the image side. Yardstick: tag
AUC no worse than 0.9128 with the caption gain intact, and § 14ba's margin
re-measured.

**The eval is thinner than it should be.** attrs facets exist on 319 images
corpus-wide, which is what made the first read of this (-0.070) four times the
size of the wd-tagger read (-0.018). The pipeline is filling attrs now; recheck
against both once it has run, and treat neither alone as the yardstick.

**Never overwrite `siglip2`.** Changing that repo silently invalidates 694k
stored vectors. Whether `emb_pixel` earns the wider cutover (notpix, dupes,
outliers and sheetness all have thresholds calibrated against siglip2 cosines)
is a separate decision, to be taken on the numbers.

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

## 17. Can the merged caption be shared too? The test has five rows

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
* **Code ready** — partial, and **the data is not there** (docs/measured.md
  § 13d, 2026-09-03). Exactly **5** non-representative members corpus-wide hold
  a `merged` caption of their own, so the arm this is scored against does not
  exist - and that is `REP_ORDER` working, not bad luck: a member `attrs` has
  answered is elected representative by construction. Only 102 of the 866
  `opus` rows are in a family at all, 5 of them as members, because the ruler
  was drawn before entry 16 and before the restore.
* **Time** — no longer an afternoon. Manufacturing the missing arm is 8.4s a
  row *and* ceilings at ~100 rows, CI ~+/-0.10 against a difference measured at
  +/-0.045. The `/label` queue this needed is **built** (2026-09-05):
  `/label?q=members` is the same § 2c draw and the same questions restricted to
  `variants.member()`, 331,504 rows to draw from, so the labels entry 14 is
  collecting anyway can land where this question reads them. It is blocked on
  entry 14 now, and on nothing else - the arm arrives as those labels do.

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

## 15. Re-ask what a merge call has to cost, on the rows that keep it

**Demoted 2026-09-07, on its own arithmetic rather than a new measurement.**
`attrs` is 127 calls/min (§ 14ai) and **496,162 rows pending: three days.** This
entry's remaining lever is the schema-constrained decode, which ceilings at
about 1.4x - and 1.4x of three days, against ~2h of card per arm over four arms
plus a vLLM unit that does not exist, is a saving that arrives after the pass it
would have shortened has finished. It stops being a throughput entry and becomes
a *next time* entry: the numbers below are what to read before the next stage
that decodes a schema over a million rows, and arm 5 (moving `attrs.PROMPT`'s
literals ahead of its interpolations, ~21%) is still a free prompt edit.

* **Status quo** — `qwen-daily` takes 8.4s a row and nothing has separated
  what that pays for. Entry 0 found the analogous answer on the vision side:
  the schema-constrained decode, not the model, was the slow part (11.2 img/min
  for eleven JSON fields against 42-97 for a sentence). And the *serving* half
  is now understood: with `--n-cpu-moe 36` the experts sit in system RAM, so
  decode is compute-bound on 8 P-cores and no amount of batching buys a
  multiple - which is what `-np 8`'s measured 32 -> 38 calls/min was telling
  us before it crashed.
* **Improvement** — **the headline of this entry is collected** (§ 14g). "A
  model that fits in 12GB, served with batching, is the only shape that buys a
  multiple" was right: `qwen3-vl` resident at six in flight is 6.79 -> 62.25
  calls/min, **9.2x**, at subj@12 0.463 against 0.434. What is left is the arm
  that was never about the model - the schema-constrained decode - and it is
  now the *large* half of a much smaller call: 0.96s a row, roughly 0.2s of
  prefill against ~0.7s of decode, so removing the grammar entirely ceilings at
  about 1.4x, or **~1.5 days of the 5.4**. **Yardstick:** unchanged - subj@12
  on the `opus` set with `attrs.run(blind=True)` over the same ids, against
  0.463 now rather than 0.414.
* **Code ready** — partial, and better than it looks. `attrs.ask` needs **no
  edit at all** for vLLM: `response_format: json_schema` is the same field over
  the OpenAI route, so an arm is `PAD_LLM` pointed at another port. The harness
  is `attrs.run(blind=True)` plus § 9's paired bootstrap. Not built: a vLLM
  unit and its sleep-mode handling, AWQ weights for 8B/14B, and the
  schema-split prompt.
* **Time** — **the measurement that gated all of it is done** (§ 14c, on CPU,
  no card): 1110 prompt tokens against 131 of output, so ~5.3s prefill and
  ~3.1s decode. What is left is ~2h of card per arm, four arms, and one
  `print_timing` line to confirm the split under a live grammar. Do it on the
  uncorroborated rows, which are the ones that keep the call, not on all 694k.
  **Arm 5 is a prompt edit and costs no card at all.**

**This entry outranked entry 8 on exactly the argument that then played out.**
The claim was: measure the exchange rate before spending the quality, because
if the merge goes 5x then entry 8's 30 days becomes 6 and the trade changes.
It went 9.2x, entry 8's 27.5 days became 3.1, and entry 8 fell to the bottom of
this file without a line of its code being written (§ 14g). Recorded because
the *order* was the whole value - both entries were sound, and doing them in
the other order would have spent the facets on 313,614 rows to buy something a
config change gave away for free.

**What is stale below this line.** Arms 1 and 2 named vLLM, AWQ weights and a
new server unit; none of that is needed, because llama.cpp with the model
resident and `-np 6` was the multiple. § 14c's "prefill-bound" framing is also
wrong and § 14g corrects it - the call was 59% decode, not 63% prefill. Read
the arms below for arm 3/5 only, which is the schema split and a prompt edit.

Entry 3 asked whether a *smaller model* could write the merge and the answer is
no (§ 9). It never asked the other half: **what the call is actually paying
for**. That half is now answered, and the answer is not the one entry 0's
analogy predicted: `attrs` sends **1110 tokens and gets back 131**, so the 8.4s
is roughly **5.3s of prefill against 3.1s of decode** (§ 14c). The vision
stage's finding - that the schema-constrained decode was the slow part - does
not carry over, because there is barely any decode here to be slow. **The call
is prefill-bound**, which is the `--n-cpu-moe` diagnosis showing up on the half
nobody was looking at: prefill on a resident model is one big matmul at 10-30x
decode, and here the experts are in system RAM for prefill exactly as they are
for decode, so 1110 tokens in cost more than 131 tokens out.

**Four arms**, all on the uncorroborated rows that keep the call rather than on
all 694k, and all clearing the same bar: on exactly those rows the merge is
worth +0.111 over the best single caption (§ 12b), which is the number an arm
that reconciles less will lose first.

1. **Qwen3-8B AWQ**, resident in VRAM, under vLLM's continuous batching.
2. **Qwen3-14B AWQ**, same. § 2d's size condition says the order is not
   monotonic - § 9 already found `qwen3:4b` worse *and* slower than
   `qwen3:1.7b` - so both are measured rather than assuming 14B wins.
3. **The 35B at a shorter prompt**, which § 14c promoted from fourth to the
   only arm here that needs no new server. The prompt is 1110 tokens of which
   612 is literal instruction, and `attrs.PROMPT` interpolates `{artist_rule}`
   and `{sources}` *before* its largest fixed block - so the run of tokens
   common to consecutive rows stops at 363 where 612 is available. Moving every
   literal into one prefix and every interpolation after it takes the processed
   prefill from 747 tokens to 498: **1.77s, ~21% of the call, for a prompt
   edit**. It is a different prompt, so § 12b's +0.111 is re-scored on the
   `opus` set before it counts - which is the same paired bootstrap every other
   arm here runs, on rows that need no new stack to produce.
4. **The 35B with the facet schema split off from the caption.** Demoted by
   § 14c: at 131 output tokens the constrained decode is 37% of the call, so
   removing it *entirely* ceilings at 1.6x. It may also dissolve under vLLM,
   where xgrammar masks on the GPU rather than sampling GBNF per token on the
   CPU. Worth one `print_timing` line before it is worth an afternoon.

`Spark-X2.5-4B` is a fifth arm the day upstream llama.cpp lands `spark2_5`
(ggml-org/llama.cpp#27868), or free today if vLLM already loads its
safetensors - worth checking once vLLM is standing for arms 1 and 2, and not
worth forking a server for on the strength of its model card
(docs/model-research.md, shelf check).

**Yardstick:** as in the header - subj@12 paired against 0.414, with calls/min
measured **under concurrency** for the resident arms, since a sequential rate
is the wrong axis for them. **Cost:** 15 minutes for the § 14 split, then ~2h
of card per arm.

### The serving stack is the same question, not a second one

§ 9 read `qwen3:1.7b` at 58.6 calls/min and `qwen3:4b` at 41.0 and called them
the rate. Both were **ollama, one request at a time** — the same sequential
shape `attrs.PARALLEL = 1` forces on llama.cpp, and for a model that fits
entirely in 12GB that understates it by whatever continuous batching gives.
The rate half of every arm here was measured on the wrong axis.

**Why batching cannot rescue `qwen-daily`, and can rescue a smaller model.**
`--n-cpu-moe 36` puts the expert FFNs in system RAM, so each token is real work
on 8 P-cores rather than a memory read: eight concurrent requests are eight
times that work, which is why `-np 8` measured +18% (32 -> 38 calls/min) and
not a multiple. Any model that fits wholly in VRAM inverts this — batch-1
decode is bandwidth-bound, the weights are read once per batch rather than per
request, and concurrency scales close to linearly. So "should we serve this
with vLLM" is not a separate question from "what should the merge call cost":
**a multiple requires the model in VRAM, and a model in VRAM is what makes the
serving stack matter.** vLLM has no `--n-cpu-moe`; MoE-expert-aware offload is
llama.cpp's one unique trick (vllm-project/vllm#33869, #38256 are open RFCs),
so vLLM is worthless for `qwen-daily` and is the right stack for everything
that displaces it.

What fits, with ~3GB left for KV and activations: Qwen3-8B AWQ (~5.5GB, room
for high concurrency) and Qwen3-14B AWQ (~8.2GB, tight). Neither was tested —
§ 9 stopped at 4B, and § 2d's size condition says the order is not monotonic,
so measure both rather than assuming 14B > 8B. `Spark-X2.5-4B` (Apache 2.0,
IFEval 93.0, which is the relevant axis for a schema-constrained reconcile)
is a fourth arm the day llama.cpp lands `spark2_5` (ggml-org/llama.cpp#27868);
until then it needs XHToken's fork, and its benchmark card is not credible
enough to fork a server for.

vLLM's structured output is `response_format: {"type": "json_schema"}` over the
OpenAI route, so `attrs.ask` needs no edit at all — only `PAD_LLM` pointed at
another port. That also puts a number on entry 0's other finding: llama.cpp
samples GBNF per token on the CPU, xgrammar compiles the grammar and masks on
the GPU, so "split the schema off the caption" may collapse into "serve it
where the grammar is not the cost".

**The operational catch.** vLLM preallocates VRAM and holds it, which is the
opposite of what `attrs.unload()` and `pipeline.gpu_busy` were built for on a
12GB card shared with SigLIP2 and Florence-2. Sleep mode (level 1, weights to
CPU RAM, ~90% of VRAM released, sub-second wake — we have 93GB) covers it, but
it is another moving part: assume the first version runs `attrs` as a dedicated
pass with the rest of the lane stopped, and only wire it into `pad run` if the
rate justifies it.

**Most of the split is measured, and it needed no card** (docs/measured.md
§ 14c). `attrs.prompt_for` is `attrs.build_prompt(db, row)` now - module level,
so a measurement can build the real prompt with no model behind it - and the
output JSON is still in `images` and `captions`, so both token counts are
exact: **1110 in, 131 out**, min 976 / max 1259. Priced at the sweep's 42.2 t/s
that is 3.1s decode and 5.3s prefill, or ~141 tok/s over the 747 prompt tokens
llama.cpp does not already have cached.

The 42.2 t/s is no longer borrowed either: `qwen-daily` appears once in
`logs/llama-server.log.1` and its own `print_timing` says **42.27 t/s**, though
on eight tokens and with no grammar attached, so the real split leans further
toward decode by whatever GBNF sampling costs. **One `print_timing` line from
one live `attrs` call closes it** - 15 minutes of card, and it is now a
confirmation rather than a gate, because the ordering it would change is not in
doubt: 1110 against 131 is not a decode-bound call under any sampling overhead.

The prefix-caching note in § 14 turned into arm 3 above rather than a caveat.
The cacheable run today is 363 tokens where 612 of literal instruction is
available, purely because `{artist_rule}` and `{sources}` sit in front of the
largest fixed block - and 249 tokens of prefill at 141 tok/s is 1.77s a row.

## 2. Which Florence-2 task token?

**Repriced 2026-09-07, and it moved the wrong way.** `caption-florence2` is at
**zero pending** - every image in the corpus has its florence2 caption - so
changing the token is no longer "one argument to `caption.florence`". It is a
re-caption of 1,037,339 rows, plus the `embed-text` and `align` passes that
follow a changed caption, on the strength of a comparison measured on 150
*failures*. Measure it on a random sample scored by `align` first, on the rows
that already have both, which needs no new caption at all: the `<CAPTION>` arm
can be generated for a few hundred images and scored against the stored
`<MORE_DETAILED_CAPTION>` one.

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
sample scored by `align` before changing anything. Hours for that comparison;
a corpus pass, and the two stages behind it, for the change itself.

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
* asking the VLM the closed question ("is there a sword in this image?") and
  reading the yes-token logprob: never a bad instrument, but ~6 tags an image
  over 694k rows is the same arithmetic that ruled out the small merge model.
  An export-set or tier-0 instrument at best, comparable to SAM3 through
  `pad verify` (entry 28).
* `qwen-daily`'s prompt-cache thrash (`-c 16384`, applied 2026-09-04, § 14h):
  **moot rather than done**. No pipeline stage has used that endpoint since
  § 14g moved the last one, so the fix buys an interactive session's latency
  and no throughput at all (entry 21).
* `hf:opengameart`'s missing text, as a task: 264,378 images, 38% of the
  corpus, 1,089 distinct tag strings and 1,143 descriptions between all of
  them, and no field on those rows is per-image - so no scraper change reaches
  it. It stays as a **constraint**: entry 7 must not be pointed at these rows
  (§ 2c, § 14m, entry 11).

**Where the spent numbers went** — every one is a section in
[docs/measured.md](docs/measured.md), so a citation from the code or from
`docs/` still resolves:

| # | What it was | Landed |
|---|---|---|
| 0 | Recaption the five weakest slices with qwen3-vl | § 2i, § 14t — +0.091 pooled, and it predicted its own result to three places |
| 8 | Cut `attrs` rows by tier | § 12b, § 14ai — dead: the merge earns its call on exactly the rows the cut would take |
| 9 | Report the caption server's abort upstream | § 14s — nothing to file: fixed upstream a day after our build was cut |
| 18 | wd-tagger was fed RGB | § 14d, § 14e, § 14i, § 14j — re-tagged; right colours, same subjects |
| 19 | Read the card while `attrs` runs | § 14g — 9.2x, and the entry's own proposed fix was the wrong one |
| 20 | Conditional llama-swap unload | § 14aa — 3.54s a chunk, 1.50%, deployed and not a lever |
| 22 | Re-embed `emb_image` as one encoder | § 14l, § 14v, § 14w, § 14y — 4,000 of 4,000 identical-pixel pairs at cos 1.0000 |
| 23 | wd-tagger's confidence as a verifier feature | § 14u — 0.3382, below chance: it is a frequency prior |
| 25 | Rank a verifier with no human labels | § 14p — built: the true tag against one stolen from another image |
| 26 | The neighbour vote | § 14z — +0.078, 7.8x what stacking was worth |
| 29 | A per-tag calibration deck | § 14ao — `/label?q=tags` |
| 31 | The two sheet sources with `sheet = 0` | § 14ag — two unrelated bugs, neither a threshold |
| 32 | A deterministic dither detector | § 14al, § 14at — `stats.dither`, a stage and a purity instrument |
| 33 | Repair the grain-overlay images | § 14ay — declined: 91 of 1.03M repairable, and the axis was the result |
