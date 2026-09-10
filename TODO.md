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

## Where this stands (2026-09-09)

**The counts, today.** The corpus is **1,180,230** images. `attrs` pending is
**367,284** at ~119 calls/min - **2 days** - and `caption-joycaption` holds
1,036,009 rows it is never meant to finish; the rest is `embed-text` refilling
behind the embedder work, and small change (`align` 2,048, `neighbours` 4,475,
`notpix` 10). **The re-clean of entry 34 has landed and it re-pends a fifth of
the corpus on the GPU stages**: 216,887 images to re-embed and 222,804 each for
`florence2`, `wd-tagger` and the merge, because their captions were written from
pixels that no longer exist and were retired (§ 14bf). The CPU side of that -
`clean`, `sign`, `stats`, the variant groups - is already back to zero. `/pairs`
holds **304 pair verdicts**, 113 of them drawn uniformly over the automatic
retirements — the draw that turned entry 16 from an audit into a repair
(§ 14by, § 14bz). The answer key is **2,060 answers**
(`dither` 890, `viewpoint` 333, `edges` 330, `outline` 225, plus 189 parked as
`edges@v2` and 93 as `edges@v1`), and the caption ruler is 866 `gt-opus`
subjects plus **1,805 verdicts over 415 images** — of which only ~50 per
captioner are the caption verdicts entry 14's CI is read from.

**The architecture was written down, and it found a dead gate and two stages
with no consumer** ([docs/architecture.md](docs/architecture.md), new). The
stage list is a *cost* ordering and four stages wrote columns that stages above
them pend on, which is every scheduler hack in `pipeline.py` in one sentence.
Three things came out of it and are already in the corpus's favour:

* **`FOCUS_READY` had been dead since the facet half of `attrs` was paused.**
  It gated `artist-focus` on `style IS NULL`, and `attrs` stopped writing
  `style` outside `--facets` — so the gate excluded **3,245 rows of 404,763**
  that have a merged caption, and focus was spending LLM calls distilling text
  for rows the merge had already read. Now the same clause `attrs` pends on.
  The query plan is unchanged (both subqueries take
  `sqlite_autoindex_captions_1` as covering, driven by `idx_unfocused`).
* **`embed-naflex` is retired.** A full second encoder pass over 1.18M images,
  ~5.3h and 5.4GB of vec0, **re-run in its entirety after every re-clean and
  re-split** — and nothing downstream read it. `notpix`, `dupes`, `split`,
  `align`, `neighbours`, the outlier scores and every probe are on `emb_image`;
  `pad search` already defaulted to it; `browse.similar()` was the only caller
  and is repointed. The vectors are kept.
* **`caption-joycaption` is retired as a stage**, to
  `pad caption joycaption --untitled-first --limit n`. It held 1,036,009 rows
  it was never going to finish (68 days), and being *last* while writing a
  `captions` row made it the worst of the four backward edges — it feeds
  `align`, `embed-text` and `attrs`, all above it. Three edges remain, so
  `EMPTY_TTL` stays a clock.

What the pass left as entries: **41** (one fact table, one membership table —
the four storage shapes for "what is true about this image" and the five for
"these two images are related") and **40**, which its own kill-gate has since
killed: one sighted qwen3-vl call is **-0.1233 [-0.1833, -0.0633]** of subject
against the stored merge at n=300, reproducing the pilot's -0.11 at n=100, for
40 minutes of card total (§ 14bv). The four stages stay, and the same probe
says the artist's distilled text is worth nothing *inside* a collapsed call
(-0.0533 [-0.1067, +0.0033]) - it earns its keep above the align gate, where
something checks it.

**41's cost is now measured rather than feared** (§ 14bu): 20,000 images
through the entry's own DDL is 20.3M rows, **0.5 GB and one minute of insert**
corpus-wide, 16.5M of it wd-tagger's tags, and every read the new shape must
serve takes an index. The two judging instruments the other entries were
waiting on are also built and empty: `/cuts?q=regrid` for 38's 388 re-cuts
(§ 14bs) and `/pairs?draw=uniform` for 16's audit (§ 14bt). Both need a person
and no card.

**Entry 38 is booked, both halves.** `images.sheet` was stale in all three
directions (§ 14bo) - against a control arm on untouched pixels where the
detector reproduces itself 1000/1000 - and both corrections are now in the
corpus: **483 false sheets unsplit** (7,528 cells and 15,659 captions retired,
§ 14bp) and **11,826 new ones cut into 150,664 sprites** (§ 14br), after 261
hand judgements in `/cuts` (§ 14bq) found **0 artworks in 261**, including
62/62 on the `_weak` lattices the entry named as the risk. Corpus 1,029,566 ->
**1,180,230**; the 267,915 raw cells the census projected became 150,664
because `split()` drops the blank and repeated ones. All of it re-pends
`embed-image`, both captioners, the merge and `attrs`, on top of the re-clean's
own backlog - the card is the constraint here now, not the detector. Reversible
by `pad restore`. What is left of the entry is the ~225-row re-cut.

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

**The embedder is finished as a training job, and entry 1 is spent** (§ 14bi).
Its image half - the part that had no script and, it was thought, no
supervision - is trained: `variants` supplied 66,741 free positive pairs, and
`emb_pixel_img` takes the family violation rate **40.0% -> 26.7%** for -0.0103
tag AUC, with the drift anchor doing the work (at `drift=1` the same margin
costs 0.039, which is § 4's regression reproducing on cue). Nothing is
re-embedded: the margin is the training objective. The text half is
unchanged and saturated -

**A stage has now been asked, and the two instruments disagree about whether
anything happened** (§ 14bg, entry 36 spent). `pad bench embed` - the yardstick
that entry prescribed - reads cat@1 0.186 -> 0.194 and fam@1 0.310 -> 0.312,
inside a ±0.034 bound on 500 sprites, against the +0.042 the *text* run moved
on the same instrument. That is the second fine-tune this bench has failed to
resolve (§ 14ax was the first) and the reading is that 500 sprites is not the
instrument. The other one is unambiguous: on § 13's own band, restricted to
pairs the tower cannot have trained on, separating proved relations from moved
ones goes **0.4505 [0.4142, 0.4877] -> 0.8393 [0.8145, 0.8640]** - the old
vectors significantly *below* chance, which is § 13 with a bound on it for the
first time. `dupes` is one of the seven judgements entry 36 named, and the
cutover (entry 37) is no longer gated.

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

**Both labelling queues were reporting a point estimate as a result, and one
could not score a class it emits** (§ 14bh). `/pairs` had read 1.000 precision
on `copy` for 32 cards without ever saying the bound was **0.891**, against a
bar of 0.98; `bench.verdicts` quoted a Wald half-width, which is identically
zero at 0 and at 1, so `qwen3-vl-noun` printed **0.000 +- 0.000 off three cards**
and sorted as the best-measured captioner in `/label`'s tally. Both now use the
exact binomial interval the probes already use, and both views print what
closing the gap costs *in cards*. Two consequences beyond the arithmetic:
`variants.relation()` is **79 for 79** by hand and entry 14 is about 3x the
bill it thought. Also fixed: `agreement()` scored each classifier answer
against its own name, so `recolour-merged` - which is *claiming* "recolour" to a reviewer, and
has no button of its own - could never be right, and its three correct answers
were reported as an unscored class.

**And then the queue that bound was built for answered a different question.**
Entry 16 was 314 cards from a 0.98 lower bound on a predicate that is *proved*,
not classified, and 79 hand cards had already agreed with it 79 times - so the
bound was buying certainty nobody was short of. What the same cards did buy is
a number: of the **83 judged pairs sitting on an automatic retirement, 10 were
not duplicates at all** (0.120 [0.059, 0.210]), near the cut-off where the deck
samples. Neither tower can take over the two classes the exact test cannot
reach, either - base is chance and the fine-tuned one is chance in the wrong
direction (§ 14bk). Entry 16 is now that audit and costs a quarter of what it
did. **Ask what a bound is worth before buying it**: a bar on a proved
predicate is a unit test, and the cards are better spent where nothing is
proved.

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
* **A hand-labelled queue is its own residue, not a clean population.** A deck
  fed by "what the exact test could not answer" hands a model the hard half of
  the question by construction: 0 of the 15 `copy` pairs left in `/pairs` were
  ever provable, and 32 of the 44 recolours are the fine-tune's own training
  positives, so the same table both explains an inverted cosine and costs a
  replication its independence (§ 14bk, § 14bl). The fix is the held-out
  column, not more labels.
* **A queue that states a bar states its bound, or the bar is decoration.**
  Both labelling queues failed on this and neither was a hard bug: `/pairs`
  read 1.000 precision on `copy` for 32 cards without saying that the bound was
  0.891, and `bench.verdicts` printed a Wald ±0.000 for a model that went 0 for
  3. A perfect run is the case where a point estimate is *most* misleading, and
  it is the case a labelling queue spends most of its life in (§ 14bh).

# Runs without the card

Every entry below can be started while `pad run` holds the GPU, and they keep
the order the whole file had: value per hour of work. This is the half to reach
for when the pipeline is mid-pass, which it usually is - the backlog is days of
card at a time, and stopping it to think is the one cost never recovered.
Nothing here reorders relative to anything in the other list; the split is a
projection of one ordering, not a second one.

## 38. Spent. The re-cut is in the corpus; what is left is 18,970 cells of derived work

**Rewritten 2026-09-10 for the sixth time, and this is the last: every pass
this entry named has run.** 261 hand judgements said 0 artworks in 11,827 rows
(§ 14br) and `--redo` cut 11,826 of them into 150,664 sprites; the re-grid and
the stale-pixel halves were then cut together — 1,328 sheets, 15,623 cells
retired, 18,970 cut from repaired pixels, 0 stale cells left in 598,659
(§ 14bx). **Nothing here is blocked on a person or a decision any more.** What
remains is machine time: 18,970 new cells pending `embed-image`, both
captioners, the merge and `attrs`, and the pipeline is working through it.

* **Status quo** — both halves of the re-clean's sheet debt are settled: 483
  false sheets unsplit (7,528 cells retired, § 14bp) and 11,826 new ones cut
  (§ 14br). Corpus 1,029,566 -> 1,180,230, cells 523,585 -> 674,249. **Not
  done:** 388 of the 1,245 surviving sheets propose a different grid than the
  one on disk, and ~163 of those 388 are artefacts of `dims()`' floor.
* **Improvement** — the ~225 genuinely mis-cut sheets get the grid the
  repaired pixels imply. **Yardstick: the same one, asked of the re-cut list** -
  a re-cut retires its cells' captions, vectors and `attrs` and remakes them,
  so a re-cut that lands on a byte-identical grid is pure waste and one that
  lands on a worse grid is a regression. `/cuts` cannot ask this question as
  written: it shows one proposed grid, and this question is *two* grids side by
  side.
* **Code ready** — **both, now** (§ 14bs). `probes/sheet_regrid.py` writes
  `sheet_regrid.csv` into the store and `/cuts?q=regrid` is the deck: the cells
  as they exist on disk, laid back out at their own `(row, col)`, beside the
  cut the repaired pixels propose. Answers go to `attributes` under
  `sheet_regrid`; the readout is **wasted re-cuts** against **worth cutting**
  and its exact lower bound. The probe also gained the predicate that keeps the
  question honest - the 11,826 sheets `--redo` had just cut are excluded, which
  is the difference between 5,842 rows and the entry's 388. **Next action is a
  person: ~30 answers gives the bound.**
* **Time** — **minutes of CPU, and the hour is spent.** 225
  sheets is a rounding error against the 150,664 cells now pending
  `embed-image`, both captioners, the merge and `attrs` - which is the real
  cost of this entry and it is already paid.

**The 261 answers outlive the entry.** They are a human answer key on rows the
detector's own uncertainty picked, so any change to `_grid`, `_weak` or
`SHEETNESS_MIN` is scoreable against them for free - the first time sheet
detection has had one.

**Found while judging the queue, and it is the bigger half: 15,623 cells were
cut from pixels that no longer exist** (§ 14bw). `groups.run` cuts from the
*parent's* `clean_path`, so the old cleaner's damage is baked into the cell
PNG and the cell's own clean stage cannot undo it - the cells are blurred past
recognition while the repaired parent reads clean. `probes/cells_stale.py`
dates every cell against its parent: 15,623 of 595,312, under **1,318**
sheets, carrying 15,623 captions and 15,623 vectors that are answers about
different pictures. The overlap with this entry is lopsided - 378 of the 388
re-grid rows are stale, but they hold only 1,808 of the 15,623 cells; the
other **940 sheets are stale and agree on the grid**, so nothing in
`/cuts?q=regrid` will ever propose them. **This entry's pass repairs a third
of the problem and its yardstick does not measure the rest.** The remainder
wants its own entry: re-cut every sheet in `cells_stale.csv` regardless of
grid, un-gated, because there is nothing to judge - the pixels are wrong. The
in-place repair that would have kept the rows (`split()` writes a
deterministic `{id}_{r}_{c}.png`) is not available for the same reason.

## 16. Un-retire what the old cleaner retired: ~87,000 images, and the column that would do it again

**Rewritten 2026-09-10. The labelling question is answered and it answered a
bigger one: the 2026-08-31 duplicate pass was decided on the blanks of § 14bd,
not on the images.** 113 uniform cards say a third of the retirements are not
copies; `probes/dupes_reclean.py` says why, and the cause is fixable rather
than a threshold to argue about. Moved to the top of the list because the human
half is one command and the finding is a corpus-sized one. **Steps 1 and 2 have
since run (§ 14ca): 12,930 images are back and all 10,241,811 cosines are
re-scored on today's pixels. What is left is a judgement call on the `moved`
class and nothing else.**

* **Status quo** — `pad dupes --apply` ran **once, on 2026-08-31**, and every
  one of its **417,268** retirements was decided by a SigLIP2 cosine over
  `derived/` PNGs the pre-3872431 `detect_scale` had written. On the 12,930 the
  audit calls `different canvas` that cleaner rendered *both sides to the same
  blank*: **cosine 1.0000 between drawings a median 26 phash bits apart**,
  against 0.8673 and 13.3% over the veto once cleaned properly (§ 14bz). The
  uniform draw prices the pass: **0.327 [0.242, 0.422] not a copy, 0.159
  [0.097, 0.240] not a duplicate at all** — twice the boundary rate of § 14bk,
  so this is the pass and not its edge (§ 14by). Everything is reversible:
  `ingest.retire` moved the rows, the files are on disk, `pad restore
  --relation` is the inverse.
* **Improvement** — put the wrongly-retired images back, cheapest class first,
  and re-decide the rest on today's pixels. **Yardstick:** the same probe over
  a fresh sample of what survives the re-run — a class is done when its "would
  not be retired today" rate is under 0.05, against 0.867 [0.753, 0.941] for
  `different canvas` and 0.400 [0.293, 0.515] for `moved` now.

  1. ~~`pad restore --reason 'duplicate of %' --relation 'different canvas'`~~
     — **done 2026-09-10: 12,930 restored, 0 still rejected**, corpus
     1,183,574 → 1,196,504 (§ 14ca). They pend the whole derived chain; the
     `relation` and the keeper they named are gone with the `rejects` row.
  2. ~~the re-veto~~ — **done 2026-09-10: the whole column, 10,241,811 pairs
     in 3m27s of CPU, 0 left unscored** (§ 14ca). Today's pixels put **25,569
     pairs at or above VETO**, all of them pairs the old cosine had put
     *below* it. **This is the open half of the entry:** re-judge the `moved`
     class — 189,794 rows, ~76,000 of them spared by today's pixels — on the
     re-scored table before restoring it, because restoring it whole is 190k
     images of `clean`/`embed`/`attrs`/`caption`, 16 days of card at the
     captioner's 200 img/min. Nothing has been `--apply`d: the 25,569 are
     candidates, and the 12,930 restored rows carry no `dupes` rows at all
     until a hash pass proposes them again.
  3. The **87,714** rows whose keeper has itself since been retired cannot be
     audited at all (`audit_summary` counts them separately) and no restore
     filter reaches them: `relation` is NULL and `--relation` is a LIKE.
     Decide them as a class or leave them; they are not measurable pair-wise.

  `copy` — 126,830 rows, 44 of 44 hand cards, 60 of 60 still at cosine 1.0000
  today — stays retired. The proved half of the audit was exactly right, which
  is the other half of this entry's result.
* **Code ready** — **the cause is fixed and the repair has run.**
  `clean.run` now nulls `dupes.cos` for a row whose pixels it rewrites (two
  index seeks, `tests/test_clean.py::test_pool_run`): the vector that cosine
  came from was already being dropped, `veto`'s pending set is `cos IS NULL`,
  and nothing recomputed it, so a `--apply` would have repeated 2026-08-31 out
  of the stale column. The backlog that fix could not reach — every row
  re-cleaned before it — was re-scored by hand once (§ 14ca), so the column is
  now consistent with the pixels on disk. `probes/dupes_reclean.py` is the
  yardstick, CPU-only.
* **Time** — **what remains is the `moved` decision.** ~80 cards of
  `/pairs?draw=uniform` narrowed to that class would say whether to restore it
  whole, judge it pair-wise, or leave it; the rate that justified step 1 was
  already measured to ±0.09 and needed no more labelling.

**What is closed, and stays closed.** `copy` and `recolour` are proved
predicates, not classifiers: 99 of 99 and 38 of 38 hand cards agree with
`variants.relation()` (§ 14by), and the synthetic-pair tests that pin the
definition already exist in `tests/test_variants.py`. The one off-diagonal on a
proved class is a `recolour-merged` pair answered `copy`, which the code has
proved cannot be true — a slip of the mouse, not a bug. And `frame` vs
`different` cannot be handed to an embedding at any n: the base tower is chance
(0.536 [0.268, 0.804]) and the fine-tuned one is chance in the wrong direction
(0.429 [0.188, 0.679]), because its positives were copies and recolours, so it
learned "same drawing, different palette" and a frame is the case where the
palette holds and the drawing moves (§ 14bk). A VLM is the only remaining route
and it has not earned an entry.

**`different canvas` is not the bug it looks like.** `relation()` returns it
whenever the two files have different shapes and no integer upscale relates
them, and it says in as many words that it is claiming nothing — `dupes.CLAIM`
leaves it unscored for exactly that reason. It reads as a misdetection because
of what is *behind* it: those pairs are unrelated images, and the reason they
are in a pair at all is the cleaner, not the classifier.

## 41. One schema for facts, one for relations

**New 2026-09-09, out of the architecture pass ([docs/architecture.md](docs/architecture.md)
§ 3 and § 4). The design already exists in `facets.py`'s docstring and in the
shape of `captions` and `align`; the schema is the only place that has not
caught up.**

* **Status quo** — "what is true about this image" lives in **four** shapes and
  "these two images are related" in **five**, and nothing in the schema says
  they are one concept each.
  * Facts: ten wide columns on `images` that `attrs` no longer writes
    (3,245 rows carry `style` against 404,763 merged captions); three
    instrument columns plus twelve measurement axes on `stats`; two tall tables
    (`attributes`, `image_probes`) that are already the right shape; and
    `facets.measured()`, which is computed per call and stored nowhere.
  * Relations: `pix_sha`/`shape_sha` equality, `groups`+`variant_id`,
    `groups`+`group_id`, `images.sheet` (one integer with four meanings), and
    `meta.$.sheet_of` — a parent pointer inside a JSON blob, carrying an
    expression index to make it queryable.
  The costs are concrete and recurring. A new `stats` axis is an `ALTER TABLE`,
  a **hand-edited** pending predicate (`s.noise IS NOT NULL OR s.brightness IS
  NULL` names the newest column by hand and must be re-edited every time), and
  a corpus-wide refill. A third image-to-image relation needs a third column on
  `images` — the comment on `variant_id` already says so ("one column for both
  relations loses one of them"). And wd-tagger's tags — the one axis at 100%
  coverage — are a comma list inside `captions.text`, so § 14av's draw cannot
  `GROUP BY` them at all.
* **Improvement** — two tables, both the shape this codebase already chose
  twice for the same stated reason ("the sources are data, so a new captioner
  needs no migration"):

  ```sql
  CREATE TABLE image_facts (
      image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
      attr TEXT NOT NULL, value TEXT NOT NULL,
      conf REAL,        -- NULL for exact and for human
      source TEXT NOT NULL,  -- 'measured'|'human'|'siglip2'|'stats.dither'|'wd-tagger'|'attrs'
      at REAL NOT NULL, PRIMARY KEY (image_id, attr, source));

  CREATE TABLE membership (
      image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
      group_id INTEGER NOT NULL REFERENCES groups(id),
      PRIMARY KEY (image_id, group_id));
  ```

  `image_facts` subsumes `attributes` (`source='human'`), `image_probes`
  (`source=<model>`), the ten dead `images` columns, `stats.dither`/`aa`/
  `notpix`, and `facets.measured()`; the wd-tagger tag table falls out for free
  as `attr='tag'`. **The answer key and the prediction never mix, because
  `source` separates them** — which is the property `db.py`'s comment on
  `image_probes` says two tables were needed for. `membership` lets one image
  be in a sheet group *and* a variant group *and* an animation group without a
  column per relation, and a sheet becomes a group whose `rep` is the sheet —
  which deletes `meta.$.sheet_of` and its expression index outright.
  `images.sheet` reduces to a stage-done marker.

  **Yardsticks, three, and none is a taste argument:**
  1. **Nothing moves.** Row counts per (attr, source) after the backfill equal
     the counts in the columns they came from, and `image_tags` returns the
     same multiset for 10,000 sampled images before and after. A migration that
     changes an answer is a bug, and this one is allowed to change none.
  2. **No new scan class.** `EXPLAIN QUERY PLAN` over every rewritten pending
     query and over `/label`'s draw takes an index, not a scan — run *before*
     the migration, on a copy, because an index here is DDL and minutes of
     exclusive lock (§ 13c is the entry that was 4h47m for skipping this).
  3. **`/label`'s draw does not get slower.** 3.8s per 400 cards today
     (§ 14av); the tall form joins where the wide one selected.
* **Code ready** — **no, but the kill-gate is measured** (§ 14bu).
  `probes/facts_sizing.py` put 20,000 images through the entry's own DDL:
  **20.3M rows, 0.5 GB and one minute of insert** corpus-wide, 16.5M of it
  wd-tagger's tags - against a 31 GB store, so the size objection is priced and
  gone. Yardstick 2 is already answered on the sample: one image's facts is a
  primary-key search, a pending predicate and a single tag's images are
  covering-index searches on `(attr, value, image_id)`, and the tag histogram
  `image_tags` cannot express today is 2 ms over 279,606 tag rows. What is
  still unwritten is the migration itself. What exists is the design
  (`facets.py`'s docstring, the `MEASURED`/`SEEN`/`SAID` split), the two tables
  that are already this shape (`captions`, `align`), and the read paths that
  have to be rewritten: `image_facets` and `image_tags` in `db.py`, the
  `stats`-column pending predicates in `pipeline.STAGES`, `facets.probe` /
  `_fit`, `outliers.run`, `variants.SHARED`, and the `/label` and `/outliers`
  views in `browse.py`.
* **Time** — **2 to 3 days, and it must fit in that** (the user's own bar: if
  it fits, take the cutover rather than the additive version). Roughly: half a
  day for the DDL and the backfill pass, half a day for the read paths, half a
  day for `browse.py`, and a day for the three yardsticks and the migration
  window itself. **Not additive** — new tables beside the old ones leaves both
  shapes alive, which is half of what this entry is about. One window, pipeline
  stopped, `./backup-db.sh` first.

**A third, if `/similar` is ever wanted interactively.** It is a brute-force
vec0 scan - ~14s idle, **280s measured with both lanes at full tilt** - and it
got slower when it was repointed off the now-frozen `emb_naflex` onto the still-
growing `emb_image`. An ANN index is the fix and it is DDL, so it costs nothing
extra inside this window and a whole window of its own outside one.

**Two things to do in the same window, because they need the same lock.** Drop
`idx_unfaceted ON images(id) WHERE style IS NULL` — its predicate now selects
1,176,985 of 1,180,230 rows, so it is an index that costs maintenance and helps
nothing. And decide `dupes`: 10,506,484 pair rows and three indexes for a
classifier § 13 retired (the cosine cannot tell a copy from a recolour from a
frame, all at p50 0.98980), superseded by `variants`' exact relations.
`pair_verdicts` is the ground truth and stays whatever happens.

**Do not touch `stats`' twelve measurement axes.** brightness, contrast,
entropy and the rest are consumed *as a vector* by the robust z-scores in
`outliers.py` — a fixed-width numeric row read all at once is not an EAV case,
and tall-ing it would turn one row read into twelve.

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
  rejects) and then a person, at whatever rate they enjoy. **Its blocker is
  gone**: this was ordered after entry 34 because the first run's top two dozen
  were `true_colors = 1` rows - images the cleaner had blanked, whose vectors
  are interchangeable (§ 14be) - and the ranking could not be read until those
  pixels were repaired and re-embedded. 34 landed (§ 14bf) and `embed-image` is
  at zero pending, so the re-run is the next thing this entry needs and it has
  no prerequisite left.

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

**Where each of the four stands** (2,020 answers on the four live axes today,
plus 282 parked as `edges@v1`/`edges@v2`; `dither` 890, `edges` 571,
`viewpoint` 333, `outline` 226):

| attribute | answers | what answers it | state |
|---|---|---|---|
| `outline` | 194 | SigLIP2 probe, `image_probes` | **settled**, stop collecting: 0.791 [0.719, 0.852] against a 0.544 majority, McNemar 52/13 p<0.001, shipped at 622,421 rows / cov 0.60 (§ 14aj, § 14ai) |
| `viewpoint` | 310 | SigLIP2 + tags, marginally | **resolved and weak**: 0.676 clears the baseline by 0.021, what it learned is flat-vs-not, and at the coverage that flattered it the probe answers "flat" for 100% of rows (§ 14ak, § 14ai) |
| `dither` | 883 | `stats.dither`, 2x2 checkerboards | **instrument, not probe**: 0.761 [0.668, 0.844] over 8,122 rows at >= 0.056, or 0.861 over 239 at >= 0.30 - 0.10 of precision for 34x the coverage (§ 14at). The deck is exhausted |
| `edges` | 528 | a **source lookup**, so far | **the probe is provenance**: 0.634 pooled against **0.574 for `images.source` alone**, and 0.440 against a 0.568 within-source majority inside r/PixelArt - the one big source that is not nearly a constant. Its cov-0.40 precision (0.844 [0.790, 0.888]) is bought on opengameart and LPC, which a lookup answers (§ 14bn). What ships today: `hf:lpc-4view` = `soft shading only` (lb 0.93, 248,798 images, § 14bm), `hf:opengameart` = not `hard pixels` (0.943, lb 0.90), `pixelgpt` = `hard pixels` (9/9, lb 0.72), and `aa <= 0.0033` as `!= anti-aliased` (0.900 [0.842, 0.942]) |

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

**What to do next, in order.** (1) **Work the `edges` deck inside
`reddit:PixelArt`, and nowhere else.** The last session took the key 330 -> 571
and answered the entry's own question in the negative: pooled, the probe is six
points over a `source` lookup; inside r/PixelArt - 253,139 images, and the only
big source whose answer is not nearly a constant - it is **0.440 against a
0.568 within-source majority** (§ 14bn). Everything the confident half of the
coverage curve is right about, `facets.SETTLED` and a source column already
answer. So more cards drawn the current way buy nothing, and the old yardstick
(cov 0.40, lb over 0.86) cannot be reached by labelling at all: the *point*
estimate is 0.844. **New yardstick: three-class accuracy inside
`reddit:PixelArt` beating its own 0.568 majority, lower bound clear**, re-read
in three minutes with `.venv/bin/python -m probes.edges_v3` (the provenance
control at the bottom). If ~150 more r/PixelArt cards do not move it off 0.44,
`edges` is a group column and not a probe, and this entry closes with the four
rules in the table above.
`edges` stands at **571 answers** — 207 `hard pixels`, 206 `soft shading only`,
115 `anti-aliased`, 43 `unclear` — and the pooled split is not the corpus:
source-weighted it is **0.549 soft / 0.228 hard / 0.223 anti-aliased**, so
0.549 is the baseline any `edges` claim has to beat (§ 14bn). The worklist holds
217 unanswered `edges` lines drawn the old way; refill it from
`browse.label_queue("attrs", "edges")` restricted to `reddit:PixelArt`.
**`hf:lpc-4view` no longer appears in this deck** and 145 of its worklist lines
were dropped (§ 14bm). The same test is worth re-running as the key grows:
`pixelgpt` is 9/9 `hard pixels` over 19,964 images and ~20 more cards would
settle it too.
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

## 14. The ruler is now the limiting instrument, not the models

**Demoted 2026-09-08, on its own arithmetic rather than on a change of value.**
The entry priced itself at "1,200 more labels" against a pooled count. But
`bench.verdicts` scores per model and does not pool, and it excludes tag and
`is_pixel_art` verdicts by name - so the caption ruler is **~50 rows per
captioner**, not 415, and reaching +-0.022 is ~800 verdicts on the best-placed
arm and ~1,200 on the worst, *each* (§ 14bh). Roughly 3x the bill for the same
result. Nothing about its worth moved and it still gates entries 2, 4 and 17;
it is simply no longer the cheapest way to spend the same person, which is
what this file orders on. The `gt-opus` half (866 subjects) is unchanged.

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
`/label` is **1,805 verdicts over 415 images** (2026-09-08; the 784/116 this
entry was written on is superseded), and they are not one ruler: most of the
growth is tag verdicts and `is_pixel_art`, both of which `bench.verdicts`
excludes by name. Exactly **two** typed subjects exist (`gt-human`). So say
which ruler is meant: `bench.verdicts` reads the verdict half, the subj@12 arms
read the `gt-opus` set, and only the second one can score a *future* captioner.

**And the verdict half is far thinner than the headline count, which is the
number this entry should have been quoting all along.** Per captioner it is
florence2 60, wd-tagger 54, merged 52, qwen3-vl 51, joycaption 51, title 44 —
so the widths are **±0.084 to ±0.139**, not ±0.035, and no two of those arms
are separable today. Reaching ±0.022 is **~800 more verdicts on the best-placed
model and ~1,200 on the worst**, per model, because n is per model and not
pooled. `/label`'s tally now prints that count beside each row (`+810`), so the
cost of the entry is on the page it is worked from. This does not change the
`gt-opus` half: 866 subjects, and 1,200 more labels there is still what halves
*that* CI.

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

## 37. Cut the corpus over to `emb_pixel_img`, or decide not to

* **Status quo** — `emb_pixel_img` is trained, merged and unused. All 1.03M
  stored `emb_image` vectors are still `siglip2`'s, which is correct and
  deliberate: nothing should be re-embedded on a proxy metric. `emb_pixel` was
  cheap to deploy precisely because `--freeze-image` left the vision tower
  bit-identical; this model does not have that property, which is the whole
  difference between the two halves of the old entry 1. **Entry 36 is spent and
  the gate it was is open** (§ 14bg): retrieval is unchanged (cat@1 0.186 ->
  0.194, fam@1 0.310 -> 0.312, both inside a ±0.034 bound), and the duplicate
  cosine goes **0.4505 [0.4142, 0.4877] -> 0.8393 [0.8145, 0.8640]** on
  held-out proved pairs. So the -0.0103 of fine grain is not visible to a
  stage, and one of the seven judgements has answered loudly. It reproduces on
  a population selected by a person instead of by the old model's cosine -
  0.4722 -> 0.8208 on the hand-judged pairs (§ 14bk) - but that arm is 3 pairs
  once the training families are held out (§ 14bl), so quote § 14bg's number
  and read § 14bk as corroboration.
* **Improvement** — the corpus judged by a tower that separates variant
  families a third better. **Yardstick:** the five thresholds re-read rather
  than assumed - `notpix`'s `FLOOR` (+0.049), `dupes`' p50 (0.98980, § 13),
  `outliers`, `groups.sheetness` and `align`'s `GATE` (0.109) / `ARTIST_GATE`
  (0.148) are all calibrated on siglip2 cosines, and a moved tower invalidates
  each of them. § 4c is the worked example of doing that properly for `align`.
* **Code ready** — partial, and the missing half is not the embed. `pad embed`
  takes a model name and `embed.table_of` already routes by it, so the pass
  itself is one command. What does not exist is the recalibration: five
  thresholds, each originally set by its own measurement, and `pad search`'s
  text side is a sixth open question (§ 4c left it undecided for `emb_pixel`
  and it is still undecided).
* **Time** — **~4.7h of card** for 1.03M images at the measured 61.5 img/s
  (§ 14v), plus hours of human work re-reading the thresholds.

**`dupes` is no longer a cost of this entry, it is a reason for it.** The
recalibration was written up as five thresholds that a moved tower breaks, and
for four of them that still holds. `dupes.VETO` is the exception: § 13 retired
508,922 images against a threshold that, measured with a bound, **separates
proved relations below chance**. On the new vectors a `VETO` can exist that
could not exist before, so that particular re-read is the payoff rather than
the price - and it is the one to do first, because it is the cheapest to check
against a label that is proved rather than judged.

**Do the recalibration on the sample before the 4.7h, not after.** Every
threshold above can be re-read from a few thousand freshly-embedded images on
the E-cores, which is what `probes/dupes_sep.py` already does for one of them
at 2,166 images and ~40 minutes with the pipeline up. A gate that only works
after a full re-embed is a gate booked on faith, which is the rule entry 23 and
entry 14 both cost.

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
* **Time** — a measurement plus a threshold change. Do it after entry 37 *if*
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
image. Do it after entry 37 *if* the cutover happens — the ceiling above is a
property of `emb_image`, so the text run could never move it and the image run
(§ 14bi) only moves it once the corpus is actually re-embedded. Keep `QUORUM`; it is what stops it inventing subjects.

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

**`Spark-X2.5-4B` was the fifth arm and it is spent** (§ 14cd, 2026-09-10).
`spark2_5` landed upstream on 2026-09-06 and § 14cc's `build-new` already
carried it, so the block this entry recorded had been lifted for four days.
Served on :8099 by `probes/serve-gguf.sh`, it merges at **0.259 subj@12
against the incumbent's 0.444** on the same 200 `opus` rows (0.381 against
0.487 unbudgeted, so the gap is not its preamble), at 82.4 rows/min on one
slot. IFEval 93.0 does not transfer to a schema over four disagreeing sources.
Arms 1-4 are unchanged.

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

## 39. Can a VLM tell an animation frame from a different sprite?

**New 2026-09-08, and it is the only route left.** `variants.relation()` returns
`None` for both classes, and neither embedding tower separates them: base is
chance (AUC 0.536 [0.268, 0.804]) and the fine-tuned image tower is chance in
the wrong direction (0.429 [0.188, 0.679]), because its positives were proved
copies and recolours, so it learned "same drawing, different palette" and a
frame is the case where the palette holds and the drawing moves (§ 14bk). No
number of hand labels changes that, which is why this is an entry and more
labelling is not.

* **Status quo** — the two classes are one `undecided` row in `/pairs` and one
  unanswered question in `variants`: a frame pair kept as two rows is two
  near-identical images, and the over-weighting that causes is a sampling
  problem we have chosen to live with (CLAUDE.md) without ever being able to
  *name* the rows it affects. 16 `frame` and 7 `different` pairs are labelled.
* **Improvement** — ask `qwen3-vl` one question per pair, both images in one
  request. **Yardstick:** accuracy over the 23 labelled pairs with an exact
  interval, against the towers' ceiling. 23 pairs can only detect a large
  effect, and that is the gate: **17 of 23 is a lower bound of 0.516**, the
  first count that clears chance at all, and 22 of 23 is 0.781. Below 17 the
  route is closed and the entry is spent; above it, the labelled set is the
  bottleneck and entry 16's deck starts paying for something again.
* **Code ready** — no. `attrs.py` has the llama-swap client, the
  one-request-at-a-time discipline and the unload; what is new is a two-image
  prompt and a probe, ~40 lines. No column, no migration, no DDL. Note that
  `caption`, `attrs` and `artist-focus` share the `qwen3-vl` entry, so a prompt
  is free but a *config* change is not (§ 14g).
* **Time** — minutes of card for the gate: 23 pairs, one request each, against
  a stage that runs at ~119 calls/min. Stop the pipeline, ask, restart. A
  corpus pass over the undecided set is a separate estimate and is not booked
  by this entry.

**Do the gate after entry 16's audit, not before.** Both read the same 23
labels, and the audit is the one with a consequence for stored rows.

## 42. The sub-32px lane has a better captioner, and its licence is the question

**New 2026-09-10 (§ 14cd).** `nvidia/Eagle2.5-8B` was benched as a slot-4
challenger and ties `qwen3-vl` pooled (-0.011 [-0.079, +0.058], minimum
detectable difference ±0.069 at n=200). The bands underneath do not tie:
**+0.114 [+0.023, +0.205] below 32px native** and -0.119 [-0.208, -0.030] at
or above. That is § 2d's size condition again, and below 32px is the band
`attrs.rank()` still gives to florence2 (0.170 on those rows, against
`qwen3-vl` 0.227 and Eagle **0.341**).

* **Status quo** — 40,498 images (3.3% of the corpus) are drawn below 32px,
  and the captioner ranked first for them scores 0.170 subj@12 on the hand-
  written subjects. The merge reads whatever they wrote.
* **Improvement** — +0.114 subj@12 on that slice, i.e. the difference between
  the best and the worst captioner already in the ensemble, on the rows where
  every model is weakest. **Yardstick:** `probes/capgate.py qwen3-vl
  eagle2.5-8b -n 500` for the split on a bigger draw, then `attrs`'s own
  subj@12 on the small slice with and without it as a source — the ensemble is
  what ships, and § 12b's +0.111 for the merge is measured on the same scale.
* **Code ready** — yes for the measurement (`caption.BACKENDS['eagle2.5-8b']`,
  `.venv-eagle`), **no for the stage**: its remote code is transformers-4.57
  and cannot join this venv (§ 14cd), so as a pipeline stage it is a second
  interpreter or a GGUF nobody has made.
* **Time** — 10.0h of card for the whole sub-32px slice at 67.7 img/min; ~40
  minutes for the 500-row gate.

**The blocker is not technical.** NSCLv1 is research/non-commercial only, and
this corpus is being built to be released. A caption written by a research-only
model is a licence term on the dataset, not on the run that produced it — so
the decision is "what does this corpus promise", and it should be made before
the 10 hours, not after. If the answer is no, the entry closes and the measured
alternative is entry 7: the same slice, a model we own.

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
| 1 | Fine-tune the embedder on our own pairs | § 4, § 4b, § 4c, § 4d, § 14ax, § 14ba, § 14bc, § 14bi — both towers trained; the text half saturated at 0.001, the image half became 36 and 37 |
| 33 | Repair the grain-overlay images | § 14ay — declined: 91 of 1.03M repairable, and the axis was the result |
| 36 | Ask a stage whether `emb_pixel_img` is better | § 14bg — retrieval cannot see it (±0.034 against a text run's +0.042); `dupes` can, 0.4505 -> 0.8393 held-out |
| 34 | Re-clean the rows the grid detector damaged | § 14bd, § 14bf — done: 245,645 rows re-cleaned, 222,804 changed, 518,374 captions retired; what it left behind is entry 38 |
| 40 | Collapse the ensemble into one qwen3-vl call | § 14bv — killed by its own probe: -0.1233 [-0.1833, -0.0633] subject at n=300, and the artist's text is worth nothing inside the call |
