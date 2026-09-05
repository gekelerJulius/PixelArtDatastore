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

The file is then cut in two, because the ordering above hides the only
constraint that decides what can be started *today*: **Runs without the card**
and **Needs the GPU**. One 4070 holds one model, so the second list competes
with `pad run` and the first does not — and the pipeline is mid-pass most of
the time, so "what can I do in parallel" is a question this file was being
re-read end to end to answer. The split is a projection of the one ordering,
not a second ranking: an entry keeps its place relative to every other entry,
and moving it between lists means its next action changed, not its value.

---

## Where this stands (2026-09-05)

**Entry 22 has landed and its yardstick is collected** (2026-09-05,
docs/measured.md § 14y). The re-embed ran 14:37-18:29 (3h52m against 3h49m
predicted) and `align --redo` finished behind it by 19:12, rescoring all
845,414 rows and leaving 5,663 below the gate. The identical-pixel table that
diagnosed the problem now reads **4,000 of 4,000 pairs at cos 1.0000** - p05
1.0000, min 1.0000, against 90.0% >= 0.999 and min 0.7349 before. `emb_image`
is one encoder for the first time, and the 10% of exact copies that scored
below a recolour are gone. The entry is deleted.

**Entry 26 was unblocked by it and is now done** (2026-09-05, § 14z). The
neighbour vote - the fraction of an image's 16 nearest neighbours whose own
wd-tagger row carries the tag - took entry 5's ensemble from **0.7262 to
0.8038** [0.785, 0.822], non-overlapping CIs, on the same seeded `tags` draw
§ 14x used. The entry predicted +0.010 and got **+0.078**, and `neighbour`
alone (0.7526 on 84.3% of pairs) beats the entire six-feature ensemble it
joined. `pad verify --ensemble` fits it by default now; the entry is deleted
and entry 5 has no features left to add.

**The re-embed itself was worth nothing to that cluster, and that is a bounded
result, not a shrug.** The re-run every tag-verification number was owed came
back at 0.7262 against 0.7266, and `cosine` at 0.6111 against 0.6120 - **1/50th
of the CI half-width on the same draw**, and 1/180th of what one new feature
was worth on the same scale. § 14n, § 14p, § 14r and § 14x can all be read as
written. Entry 22 was still the right call for `dupes`, `variants` and `align`,
which read that table for identity rather than for rank - but it bought this
cluster nothing, and nobody had checked.

**Entry 20 is measured and deleted** (2026-09-05, docs/measured.md § 14aa).
The conditional unload is worth **3.54s a chunk [3.03, 4.05]** - 1.50% of a
256-row chunk, about **2 hours over `attrs`' remaining 511,713 rows**, against
the ~3% the entry estimated from an 8s reload. llama-swap brings the 9GB back in
3.5s. The change was already deployed and stays; it is not a lever, and the
entry's own yardstick is what said so. The A/B is also a small trap worth
keeping: the reload is paid by the chunk *after* the unload, so an interleaved
design attributes it to the wrong arm and returns the same number negative.

**Entry 8's blocker is answered and the entry is now a decision, not a
measurement** (§ 12d). The three facets its trade rested on are one facet:
`medium` is a constant (99.1% one value), `style` is half synonym choice with
every discriminative word recoverable from wd-tagger tags at 0.76-0.99 AUC, and
`perspective` alone holds something the merge is producing (0.588 against a
0.430 majority). What is on the table is one perspective label per tier->=1
image against **3.1 days of card**. That measurement also found that § 12b's
facet percentages were read over `image_facets` whole, which is 31% one variant
family of 1,992 inheriting recolours - the fold structure is what exposed it,
with two labels differing on 0.9% of rows scoring 0.415 and 0.873.

**Entry 1's second `--freeze-image` epoch is running** (started 2026-09-06
00:5x, `logs/pad-job-entry1.log`). 465,016 candidate pairs scored - 2.4x the
first run's input, which is entry 11's `hf:lpc-4view` captions arriving.

**What that re-sorts.** Entries 20 and 21 were both "written, unmeasured,
waiting for the card back" and are unblocked - 20's measurement in particular
wants the LLM lane backlogged, which it is (`artist-focus` 403,320 pending,
`attrs` 511,713).

**What beats just running the pipeline.** The card is booked for weeks as it
stands (`attrs` 5.4 days, `caption-joycaption` 844,023 rows), so an entry in
the second list has to be worth more than the backlog it displaces. Three were,
and two of them have now been spent: **entry 20** was 13 minutes and returned
1.5% (§ 14aa), **entry 8**'s blocking measurement was 4 minutes on the E-cores
and needed no card at all (§ 12d), and **entry 1**'s second epoch is running.
The order was right and the first two were cheap; what it got wrong was calling
entry 8's facet question a build, when it was a query.

After entry 1 lands, nothing in the second list clears the bar again: 15, 17,
2, 12, 4, 28 and 7 all cost more card than their answer is worth while a
844k-row backlog is outstanding, and 21 is minutes but buys the pipeline
nothing. **So the default returns to: leave `pad run` up, and work the first
list** - and the first list is now where the cheap answers actually were. Entry 30 is the new head of it:
the answer key that lets every cheap instrument be scored at all.

**One correction that came out of this audit rather than a measurement:**
entry 24 said its feature "gets better for free as the `caption` stage runs".
There is no such stage. qwen3-vl coverage is 348,013 of 845,330 (41.2%) and has
not moved since entry 0 was spent, because those captions came from booked
passes; the pipeline's only sampled captioner is `caption-joycaption`. The
remaining 497,317 images are ~45h of card at § 14f's 184.3 img/min, and that
is the largest unbooked GPU number on this file - it gates entry 24's yardstick,
§ 12's tier boundary for entry 8, and nothing has argued for or against it.

**The counts this file quotes have drifted and are refreshed here**: the corpus
is **845,330** images (not 845,414 - retirements since), `attrs` pending is
**511,713** (not 484,593; entry 16's restore put 22,613 back), and `/label` has
**748 verdicts over 99 images** (not 420/87), of which **450 tag verdicts over
38 images** (§ 14o's 184/25 is superseded).

**Entry 23 is dead, and it cost minutes rather than the card window it was
waiting for** (2026-09-05, docs/measured.md § 14u). wd-tagger's own probability
scores **0.5564** on the `opus` control and, on the only non-circular subset of
the `tags` draw, **0.3382 [0.260, 0.423]** - significantly *worse* than a coin
flip. It points the wrong way because it is largely a frequency prior
(correlation +0.360 with corpus log-frequency; the stolen word is the commoner
one), and `verify.freq` already carries that signal in `FEATURES`. The entry
had been parked behind a 4h30m re-tag it assumed it needed; the kill-gate was
one 400-image forward pass. **Ask the gate on a sample before booking the pass
it gates.** That left entry 26 as the cluster's only remaining feature; it
landed the next day and was worth +0.078 (§ 14z).

That probe also found that **`verify.triples(source='tags')` was never
seedable** - `ORDER BY random()` ignored the `seed` this codebase documents as
making scorers comparable - and it produced a wrong number here before it was
noticed: a cached score vector zipped against a fresh draw printed a plausible
0.7940 out of nothing. Fixed to a seeded hash draw, and **§ 14p's tags column
has been re-collected on it** (§ 14x): every scorer lands inside or beside its
old value and the ordering is unchanged, so the draw was broken and the results
were not. Entry 5's ensemble is 0.7266 [0.705, 0.747] there, and its negative
weight on `freq` corroborates § 14u's mechanism independently.

**Entry 0 is collected and deleted** (2026-09-05, docs/measured.md § 14t). All
five slices it named are recaptioned - `reddit:IndieDev` 42,106,
`reddit:gamedevscreens` 22,330, `freepixel` 14,707, `itch` 6,235,
`searx:pixel art` 906, at 100% coverage - and the yardstick it was written on
reproduces its own prediction to three places on every one: +0.160, +0.155,
+0.154, +0.126, +0.085 subj@12. That was the largest measured gain on this file
and it is spent. **The consequence for scheduling was the whole point of this
paragraph: nothing was queued ahead of entry 22 for the card.** Entry 23 was
the other claim on that window and it is dead, so entry 22 got the stop to
itself - and took it, at 14:37 that day. It has since landed; see the top of
this section.

**Entry 5's ensemble exists and beats its best feature by 0.010**
(2026-09-05, docs/measured.md § 14r). `pad verify --ensemble` fits a logistic
regression over the four features the cluster produced, out-of-fold and grouped
by image: 0.7802 where `family` speaks against its 0.7702, 0.6548 elsewhere
against the cosine's 0.6335. Worth having because it is ten lines over features
that had to exist anyway - not because stacking rescued anything. The two
features that could move it were wd-tagger's own probability (entry 23) and
the neighbour vote (entry 26). **Both are now settled: 23 is dead (§ 14u) and
26 is in and was worth 7.8x what this paragraph's 0.010 was** (§ 14z, pooled
0.7262 -> 0.8038). The stacking did not rescue anything; a feature nobody had
built did.

**The best tag verifier we have is the corpus's own recolour families**
(2026-09-05, docs/measured.md § 14p). Entry 27, measured on the same harness:
does this image's *sibling* carry the tag? **AUC 0.7779** on the pairs it can
speak for, against the cosine's 0.6310 on the same rows, at 43.8% coverage and
one scan of `images`. It is also the least independent feature in the cluster -
a recolour is near-identical input, so it says a tag is out of family rather
than false. And an unweighted rank-sum of the three features is *worse* than
this one alone (0.6236 against 0.7779), which is entry 5's case for a fitted
regression rather than a vote, and its instruction that silence must be a term
rather than a low score.

**A verifier can now be ranked with no human labels, and the first thing it
found was that we had been quoting the incumbent 0.24 too low** (2026-09-05,
docs/measured.md § 14p). Entry 25 is built and deleted: `pad verify` scores the
tag an image carries against a tag stolen from another image and takes the AUC,
so a candidate costs minutes instead of a labelling session. It reproduces
§ 14n's SAM3 presence figure to four places (0.6967), and on the same 200 rows
the whole-image cosine is **0.9348** - not the 0.68-0.76 § 14n compared SAM3
against, which came from a different setup, and not a fine-tune artefact either
(base SigLIP2 is 0.9251). SAM3 loses to the incumbent by 0.24 rather than
tying it.

The harness's second draw is the one that matters. On wd-tagger's own tags -
845,423 rows, the population a verifier would actually police - every
instrument collapses: cosine **0.6170**, the cross-instrument vote 0.5587. Half
of that is the control (half of wd's tags are wrong, and a stolen `no humans`
is often true), and half is the real ceiling. The exception is the entry to
build on: `agree:qwen3-vl` speaks on 3.8% of pairs and is right on **0.842** of
them, which is a feature for entry 5 and not a verifier.

**SAM3 was a kill-gate and it did not clear it** (2026-09-05,
docs/measured.md § 14n). Pooled AUC 0.697 [0.646, 0.745] on a 200-image
negative control - inside the cosine's own 0.68-0.76 - and the size split is
why: 0.812 above 128px against 0.650 below 32px, where the true noun fires
6-10% of the time and our corpus is 38% sprites. The premise dies with it,
because **mask area scores 0.557**: the localisation that was supposed to beat
a similarity score carries nothing, and the signal that works is one
scene-level `presence` scalar - the same class of instrument as the cosine.
Entry 5 is now an ensemble of cheap independent features rather than a hunt for
one good verifier, and entries 24-29 are those features (23 was one of them
until § 14u killed it). The by-product is
worth more than the answer: scoring a true tag against a tag stolen from
another image ranks any verifier with no human labels at all, which is entry
25, and it matters because the labelled set is 184 verdicts over **25 images**
(§ 14o).

**`emb_image` is two encoders and nobody had asked** (2026-09-05,
docs/measured.md § 14l). 37.5% of its vectors predate `embed._open`'s
nearest-neighbour upscale, and pending is "has no row", so they were never
revisited. Measured on pairs with equal `pix_sha` - provably the same pixels -
**10% of exact copies sit below cos 0.99 and 8.2% below 0.90**: in this space a
cross-era copy looks less like itself than a palette swap does. Every stage
that judges by a dot product has been reading the mixture. `emb_naflex` is
clean (4,000 of 4,000 identical-pixel pairs at 1.0000), so the repair is one
`emb_image` pass, and it is entry 22. Found by asking § 5's question of an
input nobody had questioned.

**The re-tag was worth it for the colours and bought nothing on the subject**
(2026-09-05, docs/measured.md § 14j). Entry 18's yardstick is collected and the
answer is "no change": on honest input wd-tagger names the subject 0.140
[0.117, 0.164] against 0.129 before, and corroborates qwen3-vl at 0.509 against
0.520 - both inside the interval, with the florence2 control drifting the same
way, which says the label set moved and the tags did not. Entry 12's ruling
stands on input the model was actually fed correctly, and entry 4 stops waiting
on it. `bench.tag_precision` is the one part that is not collectible today: 10
of its 184 chip verdicts postdate the re-tag, so it rides with entry 14.

**The re-tag is done and the corpus's second opinion is no longer wrong**
(2026-09-04, docs/measured.md § 14i). 845,423 `wd-tagger` rows in 4h30m at
100% sm and 185-198W, then `align --redo` over 807,649 images, a drop of
692,812 stale `emb_text` vectors and `attrs --redo` over the 2,163 rows whose
facets came from swapped channels. `blue hair` outnumbered `red hair` 5:1
before and is outnumbered 1.5:1 now. Three ceilings surfaced behind it and all
three are fixed or written down: `embed.query_text` did one forward over every
phrase a caller passed (`TEXT_BATCH` now bounds it), a bare `pad attrs --redo`
selects 845,414 rows rather than the 2,163 anyone means by it, and `-np 6` is a
ceiling on concurrent *prompt size* too - two 3,900-token image prompts are two
thirds of the shared 12,288.

**`attrs` is 5.4 days, not 68, and no row was cut and no quality was
spent** (2026-09-04, docs/measured.md § 14g). Entry 19 said to read
`print_timing` against `nvidia-smi` during an `attrs` call because nobody ever
had; the card was at **30-36% util and 70W of a 200W cap**. `qwen-daily` keeps
its expert FFNs in system RAM, and that costs prefill far more than it costs
decode - 345 tok/s against the 3949 the same prompt gets on a model that fits.
Moving the stage to `qwen3-vl`, the 8B the captioner already has resident, at
six requests in flight is **6.79 -> 62.25 calls/min, 9.2x**, at **subj@12 0.463
against 0.434**: the yardstick this file scores by says the small model is not
worse. Qwen3.5-9B and gemma-4-12B were downloaded and measured too and both
lose; `Qwen3.8-Flash-Next` and `GLM-5.3-Flash` do not fit and were ruled out on
arithmetic before downloading.

Three things came free with it, and one nearly went wrong. `caption` and
`artist-focus` now share that resident model, so the pipeline stops swapping
26GB and 9GB in and out every time it alternates LLM lanes; the captioner
gained **19%** (155.5 -> 184.3 img/min) because its `concurrencyLimit: 4`
ceiling moved. What nearly went wrong is the lesson: **`-np 8` measured fastest,
ran 480 rows of `attrs` clean, and segfaulted the server the first time the
captioner sent it an image.** One entry serves three stages, so a config is only
as good as the path it was not benchmarked on. `-np 6` holds a 1500-image soak.

**Entry 19's own proposal was wrong, and that is the more useful half.** It
said to re-sweep `--n-cpu-moe` at a smaller context. That dial only moves
decode, which was 5.5s of the 8.8: even a doubling would have been 1.6x, and
the entry would have "succeeded" while leaving 9.2x on the table. The check it
prescribed - read the card while the stage runs - was right; the fix it guessed
at was not, and the guess was written with more confidence than the check.

**That re-sorts this file more than any single entry does.** Entries 8, 15 and
16 all existed to shrink 68 days. Entry 15's thesis is collected. Entry 8 fell
from third to sixteenth without a line of its code being written: its trade was
"cut the facets on 313,614 rows to save 27.5 days" and is now "to save 3.1".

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

**A captioner was wrong for the whole corpus and it is cheap to fix today.**
`wd-tagger` has been fed RGB where the model wants BGR since the stage was
written - orange fire tagged `blue fire` - and correcting it changes the tag
set on 97.9% of images, not just its colour words (docs/measured.md § 14d,
§ 14e). One line in `caption.tagger`; the corpus behind it is 3.3h of card,
and the facets built on it are 2.7h *because `attrs` has answered 1,171 rows
of 694k*. Entry 18, and it goes before entry 16 for that reason.

**The binding constraint *was* LLM throughput** (superseded above, kept because
the entries below still cite it). `attrs` was 693,498 rows at a measured 7.1
calls/min: **68 days**, not two weeks (docs/measured.md § 9). Entry 3's escape - a small model to write the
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

**There is a third lever, and it is about where the model sits, not how big it
is** (2026-09-03). `qwen-daily` runs with `--n-cpu-moe 36`, so the expert FFNs
are in system RAM and every decoded token is arithmetic on 8 P-cores rather
than a memory read. That is the whole explanation for 7.1 calls/min, and it
also explains why `-np 8` gained only 32 -> 38: concurrency multiplies work
that is already compute-bound. **No serving stack fixes this model.** Any model
resident in the 12GB inverts it - batch-1 decode is bandwidth-bound, weights
are read once per batch instead of once per request, and continuous batching
scales close to linearly. So "should we use vLLM" is not a separate question
from entry 15: a multiple requires the model in VRAM, and a model in VRAM is
what makes the serving stack matter. vLLM has no `--n-cpu-moe` equivalent
(MoE-expert-aware offload is llama.cpp's one unique trick; vllm-project/vllm
#33869 and #38256 are open RFCs), so it is useless for `qwen-daily` and is the
right stack for anything that would displace it.

That also re-reads § 9's table: its accuracy verdict stands, its **rate**
column does not. 58.6 and 41.0 calls/min were ollama one-request-at-a-time.
Nothing has ever measured a fitting model under concurrency here, and nothing
has ever measured where `qwen-daily`'s 8.4s goes - there is not one
attrs-sized prompt in `logs/llama-server.log`, so the prefill / decode /
grammar split entry 15 is named for has never been read off `print_timing`.

**The arithmetic that says 68 days is survivable, and it is now all
measured.** 693,498 rows at 7.1/min is 68 days; entry 16 is collected, its
families are built (29,938 of them over 238,839 images), and `attrs` pending is
**484,593** today, which is 47.4; the missing number - tier 0 intersected with
not-inherited - is **203,639 rows, 19.9 days**, so entry 8 cuts 280,954 rows
and 27.5 days (docs/measured.md § 12c). Entry 15's multiple applies to what is
left: a 3x is under a week, a 5x is four days. No single entry fixes it and all
three compose. The pending set is *less* tier-0 than the corpus was (42.0%
against 54.9%) because a `qwen3-vl` caption is a third opinion and promotes
rows out of tier 0 - the first reading of what entry 0 buys `attrs` in rows
rather than in accuracy.

**Two of the pipeline's own costs were scans nobody had timed** (2026-09-03,
docs/measured.md § 10b, § 13c). `pad variants` sat in `group()` for **4h47m**
because electing a family's representative was `WHERE variant_id=?` and nothing
indexes `variant_id` - a 694k-row scan per family, with a correlated `align`
lookup on every row of it. With the signature in the predicate the same pass is
**52 seconds**. And the scheduler paid **7.8s per `step()`** on the GPU lane
being told nothing had changed: `LIMIT` lets a stage with a backlog stop after
64 rows and gives an empty one nothing, so the five empty stages it walks past
to reach `align` scanned the corpus every time. Both fixes are in, neither
needed DDL, and the general lesson is the same one twice - a column added by
`ALTER TABLE` gets no index, and a phase that prints nothing is a phase nobody
measures. That scheduler fix was half of one, found two days later: the memo
kept only a *true zero*, and `align` parked at 1,170 rows under its 2048 floor
never says zero, so its 2.75s probe ran ahead of every `embed-text` chunk that
costs 1.74s. Keying the memo by `(stage, n)` is 53.8 -> **87.0 rows/s** and
4.4h -> 2.7h on the pass now running (§ 10c). Third time for the same lesson:
the number nobody times is the one in the loop.

**And the 8.4s is now split, without the card** (docs/measured.md § 14c). The
prompt is reproducible on CPU and the output is still in the database, so both
token counts are exact: **1110 prompt tokens against 131 of output**. At the
sweep's 42.2 t/s that is 3.1s of decode and **5.3s of prefill** - the call is
prefill-bound, at about 141 tok/s over the 747 tokens not already cached. This
reorders entry 15: the schema split everyone expected most from attacks 37% of
the call and ceilings at 1.6x, a resident model wins on the prefill half
*before* any batching argument, and simply moving `attrs.PROMPT`'s literals
ahead of its interpolations is worth ~21% on the model we already have. What is
still borrowed is the 42.2 t/s, which is grammar-free; one `print_timing` line
settles the exact split and nothing else needs it.

The vision captioner went the other way, twice: four requests in flight instead
of one (§ 8), and then `-ngl 99 -c 8192 --cache-ram 0` on its llama-swap entry,
which was auto-fitting a third of the layers onto the CPU - 85 -> 200 img/min
for three flags in another repo (§ 14f). Entry 0's slices got cheaper by 5.2x
in two days, and `reddit:PixelArt` finishes in ~5.6h rather than ~40h. `pxart`
and `sprites-5class` are collected and `reddit:PixelArt` is **running**. What
it buys entry 8 is now specific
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

**A fifth way the store could stall was found on 2026-09-03, and it was not in
a stage at all.** `pad browse` held the WAL writer lock from 15:40 for three
hours: a `/label/save` raised between its first `UPDATE` and its `commit`, and
in WAL an open write transaction *is* the lock, held on a connection nothing
owned any more and the collector had not got to. Every writer in the system
died on it - the `reddit:PixelArt` caption pass twice, `pad variants` once -
while the viewer served pages normally and the labelling UI showed no error,
because it never read the 500 either. Both halves are fixed: the viewer's four
write paths go through `browse.writer()`, which closes on the way out, and
`/label`'s client checks the response and puts the card back. The lesson is
narrower than "retry harder", which is what the previous two fixes did: a
retry cannot outwait a lock that is never coming back.

What was left of the audit was entry 9 - report the caption server's abort
upstream - and it is **gone rather than done**: § 14s found the abort was a
fixed upstream bug (#26574, a cuBLAS handle shared across concurrent streams)
that landed one day after our build was cut, so there was never anything to
file. The rebuild was worth 1.26x on its own. Nothing on this list carries the
number 9 any more.

**The captioner spent two weeks running a third of itself on the CPU** and
nothing in this repo could have shown it: the flags are in another project's
llama-swap config, and the stage's rate looked stable because it *was* stable.
`-ngl 99 -c 8192 --cache-ram 0` is 85 -> 200 img/min (docs/measured.md § 14f),
`reddit:PixelArt` finished in 5.6h instead of 40, and entry 0's entire
remaining backlog is now 7.2h of card. What found it was reading `print_timing`
next to `nvidia-smi` and noticing 45% utilisation on a stage that owns the
card. Entry 19 was that same check pointed at `attrs`, and it paid: § 14g is
9.2x with no accuracy lost, which is where the 68 days became 5.7. It is not on
this list any more, and the paragraph above is kept for the method, not the
backlog.

**Entry 0 is measured rather than predicted now** (docs/measured.md § 2i). The
gain is **+0.091 pooled, not +0.131** - the same measurement on a ruler that
grew from 529 labels to 868, landing at the bottom of the old CI. More useful
than the smaller number is the per-source table it came from: qwen3-vl *loses*
on four slices, two of which this file called "tie", and the pooled score was
hiding them. `pad bench caption ... --by-source` is that table, and the ordering
it produces - `reddit:IndieDev` first, `hf:opengameart` never - is not the
ordering either the image counts or the deltas give on their own.

# Runs without the card

Every entry below can be started while `pad run` holds the GPU, and they keep
the order the whole file had: value per hour of work. This is the half to reach
for when the pipeline is mid-pass, which it usually is - the backlog is days of
card at a time, and stopping it to think is the one cost never recovered.
Nothing here reorders relative to anything in the other list; the split is a
projection of one ordering, not a second one.

## 30. The attribute answer key, and the classifiers to score against it

* **Status quo** — `attrs` emitted ten free-form fields for months and **not one
  of them was ever compared to a human**. Collected (docs/measured.md § 12d):
  `time_of_day` 98% "not applicable", `setting` 97% "no setting - isolated
  subject", `medium` 99.1% "digital painting", `style` eleven synonyms whose
  every discriminative word is already in wd-tagger's tags. Only `perspective`
  carried anything a free instrument could not reproduce. Meanwhile five axes
  with real spread - canvas size (26.2% <=16px, 22.0% >256px), colour discipline
  (42.1% at 5-16 colours), sheet role (3.1% sheet, 40.1% cell, 55.9%
  standalone), transparency (60.3% cut-out), aspect (64.3% square) - are exact,
  free, on all 845,330 rows, and were in **no schema at all**.
* **Improvement** — sort attributes by *who can answer them*, which is what
  `pad/facets.py` now holds. MEASURED is arithmetic over columns that exist and
  never costs a model call. SEEN is `facets.ASKED` - `viewpoint`, `outline`,
  `dither`, `edges` - the only bucket that needs a human answer key, collected
  one keystroke at a time in `/label?q=attrs`. SAID is the caption sentence,
  where a setting or a time of day costs nothing and applies only when it
  applies. **Yardstick:** per attribute, accuracy against the key for the
  majority class, a probe on the stored SigLIP2 vectors, a probe on wd-tagger's
  tags, and the VLM - buy the cheapest that clears. An attribute whose probe
  ties the majority baseline is a constant and gets deleted, the way `medium`
  will be.
* **Code ready** — **the collector is written and running** (2026-09-06):
  `facets.ASKED`, the `attributes` table, `/label?q=attrs` with the § 2c draw
  round-robined over source, family representatives only (a recolour inherits),
  whole sheets excluded, undo, and `tests/test_facets.py`. What is **not**
  written is the scoring pass - it is `verify.py`'s shape with a categorical
  label instead of a binary one, and the embedding probe is
  `dupes.vectors` + `sklearn`, minutes of CPU on 845k rows already stored.
* **Time** — labelling is the long pole and it is a person, not a machine; the
  probes are an hour of work each and no card at all. Nothing here competes
  with `pad run`.

**Why the embedding probe comes before the VLM, every time.** We hold a
1152-dim SigLIP2 vector for **all 845,330 images, already paid for**, and use it
only for dedup, retrieval and `align`. A linear probe on it costs *minutes of
CPU*; the VLM costs 45h of card for the coverage it is missing and 5.4 days for
a full `attrs` pass. That is three orders of magnitude, and the only reason no
probe exists is that there were no labels to fit one on. This entry is those
labels.

**`attrs` is split as of 2026-09-06** (`attrs.FIELDS_CAPTION`). The stage writes
the merged caption - the half that is *measured* to be worth its call, +0.111
[+0.065, +0.155] on tier-0 rows, § 12b - and no longer writes the ten facet
columns. The columns and the 3,440 rows already written are untouched; nothing
here deletes a measurement, and `pad attrs --facets` still runs the old shape.
The pending predicate moved from `style IS NULL` to "has captions but no
`merged` one", because **a pending set keyed on a column the stage no longer
writes is a stage that never finishes**, and that starves everything cheaper
than it. The caption-only prompt is 20.5% shorter and asks for one field
instead of ten; whether that is also faster is **unmeasured** - it needs the
card back, and it is one `pad attrs --limit 256` against § 14g's 62.25
calls/min.

## 14. The ruler is now the limiting instrument, not the models

* **Status quo** — **866 hand-labelled subjects** (`captions.model='gt-opus'`,
  2026-09-05; ~800 of them scorable) give a 95% CI of about +/-0.035, which is
  exactly the size of every difference this list argues about. Two of the last
  five experiments were re-run for that reason.
* **Improvement** — 1,200 more labels (~2,000 total) halve the CI to +/-0.022
  and settle entry 2, entry 4 and the small-sprite half of § 2d, none of which
  is resolvable today. **Yardstick:** CI width on a paired difference, read
  from `verdicts` directly rather than estimated by a word match.
* **Code ready** — yes. `/label` is built, works from a phone, and writes to
  the two places `bench` already reads (`verdicts`, `captions.model='gt-human'`).
  Three defects in it are fixed (2026-09-03): the deck dead-ended on a "queue
  empty" card whenever it drained faster than `fill()` topped it up - `fill()`
  never re-rendered - so a queue with 212,201 images pending looked finished; a
  save that failed was never noticed, because `commit()` dismissed the card
  before awaiting the write and never read the response, which is how a judged
  image came round again; and the queue excluded an image on *any* verdict, so
  a `yes, this is pixel art` from the notpix band took it out of the subject
  ruler for good.
* **Time** — human hours, in parallel with everything else here: it is the one
  task on this list that needs no card, so it costs nothing that any other
  entry wants.

**The 866 are `gt-opus` captions, not hand-typed ones.** What a person has
actually judged in `/label` is **99 images and 748 verdicts** (2026-09-05
22:50), and they are not one ruler: 212 caption verdicts over ~40 images, 450
tag verdicts over **38** (entry 29, up from § 14o's 184/25), 75 `is_pixel_art`
from entry 13's queue, 11 duplicate pairs from `/pairs`. Exactly **two** typed
subjects exist (`gt-human`), so the half of the ruler a *future* captioner can
be scored against has barely started. The ruler entry 14 is about is the
*set*; the verdict half of it has barely started. Say which
is meant when quoting a number here: `bench.verdicts` reads the second, the
subj@12 arms read the first.

Every decision on this list is a difference of 0.02-0.05 subject accuracy, and
every one is measured on the same hand-labelled set (826 subjects, 809
scorable, when the arithmetic below was done).
That set gives a 95% CI of about ±0.035 on one arm and ±0.035 on a paired
difference — which is exactly the size of the effects being argued about. § 9
is the illustration: at n=200 the small merge model looked indistinguishable
(-0.021, CI [-0.086, +0.043]) and at n=809 it was a real loss. Two of the last
five experiments were re-run for this reason.

Labelling scales with a person, not the card, so it is the one improvement that
costs no GPU while the corpus passes run. 1,200 more labels (~2,000 total)
halves the CI to ±0.022 and would settle entry 2, entry 4 and the small-end
half of § 2d, none of which is resolvable today.

**The tool is built: `pad browse` → `/label`.** One image and one question:
a single caption ("does this describe it?"), a single wd-tagger tag
("knight?"), or the class chips — `y`/`n`, or the chip, and the next card is
up. An image comes back a few cards later carrying a question it has no
verdict for yet, so every field fills in without any card asking for more than
one decision. Twelve decisions on one card was the reason a session ended
early. An image whose every caption you rejected comes back once more asking
you to type what it is — that typed line is the ground truth, and the queue
does not release the image until it exists.

**It works from a phone**, which is the point: labelling is the one task on
this list that does not need the machine, so it should be doable from the sofa
while the card is busy. Swipe the image right for yes, left for no, thumb
buttons for skip/reject/undo.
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

## 29. The tag verdicts are 38 images, and `/label` has no queue that asks for them

* **Status quo** — **450 tag verdicts over 38 distinct images** (2026-09-05,
  up from § 14o's 184 over 25), all of them cast on the *subject* queue's
  chips as a side effect of entry 14's labelling. Every entry in this cluster
  wants a calibration set and this is it, and it grows only as fast as someone
  judges captions.
* **Improvement** — a `/label?q=tags` mode: one image, its tags as yes/no
  chips. The queue machinery exists — `label_queue` is already parameterised by
  mode and `/label?q=members` was added for entry 17. **Yardstick:** verdicts
  per labelling hour, and the point at which per-tag calibration becomes
  possible rather than a three-feature regression.
* **Code ready** — partial. `browse.label_queue`, the mode plumbing and the
  chip UI exist; the queue's SQL and the write path do not.
* **Time** — an hour or two of work, then human hours that are not mine. It
  does not compete with anything else here for the card, and it is the only
  entry that unblocks per-tag calibration. Run `./restart-browse.sh` after.

**The chips are not the queue, which is why this entry is still open.** 450
verdicts arrived without it, at the rate captions are judged and on whatever
images the subject draw offered - a queue that asks for tags directly is the
difference between 38 images and enough for per-tag calibration. Entry 5's
regression fits three or four features on what exists now; per-tag is a
different order of magnitude and nothing else on this list produces it.

## 16. Run `attrs` once per recolour family — DONE, bar the judging in `/pairs`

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
* **Was blocked on entry 18** - sharing an answer across a family multiplies
  whatever the merge read, and the tag line was produced from an R/B-swapped
  image. The re-tag ran on 2026-09-04 (§ 14i) and the block is spent.
* **Code ready** — **built and wired**: `pad variants` (signatures, families,
  representative), `image_facets` + a rebuilt `image_tags`, the
  `variants.not_inherited()` clause in `pipeline.STAGES` and `attrs.run`,
  `pad variants --audit`, `/pairs`, and `pad restore --relation`. What is not
  built: nothing that retires, and nothing that writes a facet twice.
* **Time** — done, bar the judging. The pass ran on 2026-09-03: 287,675
  signatures, **29,938 families over 238,839 images** (`copy` 10,906 / 38,242,
  `variant` 19,032 / 200,597), and `attrs` pending fell 527,151 -> 484,593. Its
  `group()` phase took 4h47m before the query behind it was fixed and 52
  seconds after (§ 13c). What is left is the judging in `/pairs`.

**Signing is a pipeline stage now, not a pass someone remembers to run**
(`sign`, between `stats` and `embed-image`). Grouping was manual, so a
scraped recolour sat unsigned until the next `pad variants`, and
`not_inherited()` - which reads "no family" off `variant_id IS NULL` - waved it
straight through to an 8.4s call. The clause now also requires a signature, and
`variants.attach()` is the incremental half of `group()`: one row joins the
family that already exists, or forms one with a partner that was waiting, at
1ms and no corpus-wide rewrite. `REP_ORDER` puts a member `attrs` has already
answered first, which is the restore's case exactly - a recolour coming back
beside the row that outlived it must not unseat it and buy the same facets
again.

**Why keep them at all.** A recolour is a second (image, facets) pair with a
different answer to the colour half of what `attrs` conditions on, the best
positive pair entry 1's embedder fine-tune will ever get, and - across a family
- an exact segmentation of the drawing into parts (`variants.parts()`), since
colours that change as a set are a part. The over-weighting it causes is a
*sampling* problem: draw one member per family per epoch, and a different one
each epoch, which keeps the colour diversity. That is fixable at training time;
a retirement is not.

**The restore.** The audit is finished and it is 88,665 rows: 83,089
`recolour` and 5,576 `recolour-merged`, against 127,879 true `copy` (which stay
retired) and 329,935 that no test could name. They cost clean + stats + embed +
the two cheap captioners to bring back, and `attrs` nothing, which is hours of
card rather than the weeks it looked like before the family mechanism existed.
`pad restore --reason 'duplicate of %' --relation 'recolour%'` is the command;
it re-ingests through `add`, so anything today's rules still dislike simply
lands back in `rejects` with the reason it earns now.

**Done on 2026-09-03: `restored 88665, still rejected 0`**, and the claim it
left is **checked** (2026-09-05, docs/measured.md § 14k): **74.5% of the
restored rows joined an existing family as members**, so the restore cost
`attrs` 22,613 rows and 6.1 hours rather than 88,665 and 23.7. Nothing is left
unsigned, which is `sign`-as-a-stage plus `attach()` working on the way in. The
scrape day beside it is 91.1% members - a re-scrape of the same subreddits
re-finds sheets and their palette swaps, and the mechanism absorbs them.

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

## 24. Cross-instrument agreement: measured, and it is a coverage problem

* **Status quo** — **the yardstick is collected** (docs/measured.md § 14p).
  Per (image, tag), does the tag's word appear in `florence2` / `qwen3-vl` /
  `dataset` / the scrape's `source` tags? On hand-written subjects the pooled
  vote is **AUC 0.7108** [0.675, 0.748]; on wd-tagger's own tags it is
  **0.5587**. It loses to the whole-image cosine on both draws.
* **Improvement** — what the AUC hides is the entry. `agree:qwen3-vl` separates
  **3.8%** of tag pairs and is right on **0.842** of those, the highest
  accuracy any instrument reached on either draw, and its coverage is low only
  because qwen3-vl has captioned **348,029 of 845,414** images (41.2%,
  2026-09-05). So this is not a verifier and never was one: it is a
  high-precision, low-coverage feature for entry 5. **Yardstick:** re-run
  `pad verify agree:qwen3-vl --set tags -n 1000` at the next round 100k of
  coverage; `dec` should track qwen3-vl's coverage and `acc` should hold near
  0.84.
* **Code ready** — the measurement is written and run (`pad verify`,
  `verify.agree`). What is not written is the corpus-wide pass and its column,
  and deliberately: nothing consumes the feature until entry 5 exists, and a
  column is DDL, a `pad migrate` and an exclusive lock (CLAUDE.md).
* **Time** — hours, and it belongs to entry 5's hours rather than its own.

**The coverage does *not* grow on its own, and this entry said it did**
(corrected 2026-09-05). There is no `caption-qwen3-vl` stage: `pipeline.STAGES`
runs `caption-florence2`, `caption-wd-tagger` and `caption-joycaption`, and the
qwen3-vl captions came from entry 0's booked passes. Coverage today is
**348,013 of 845,330 - 41.2%, and it has not moved since entry 0 was spent**.
So the yardstick above has no trigger unless someone books the pass, and this
entry's "it gets better for free" was wrong. That is a decision the whole
cluster shares with entry 8 (§ 12's tier boundary moves to >=2 only where a
third opinion exists) and entry 12: at 184.3 img/min (§ 14f) the remaining
497,317 images are **45 hours of card**, which is the largest unbooked GPU
number on this file and the one nobody has argued for or against.

**`source` tags are not a fourth instrument.** They separate 0.3% of pairs and
lose the ones they separate (§ 14p). Entry 24 was written counting four
independent opinions; there are three, and one of those three (`dataset`,
2.1% coverage) barely speaks either.

## 5. `verify-tags`: the ensemble is 0.8038 and nothing reads it yet

* **Status quo** — `align` scores the captioners' input at stage 9; nothing
  scores a tag. Three candidates are now measured on one harness
  (docs/measured.md § 14p) and the ranking is not close: the whole-image
  cosine **0.9348**, the cross-instrument vote 0.7108, SAM3's presence head
  0.6967 — on hand-written subjects. On wd-tagger's own tags, which is what a
  verifier would police, the same cosine is **0.6170** and everything else is
  under 0.56. The 98-99% precision this entry originally wanted is not
  reachable from any single one of them.
* **Improvement** — a logistic regression over the features entries 24, 26,
  27 and 28 produce, with the cosine as the base term rather than a rival:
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
  features, not per-tag calibration, which is what entry 29 is for.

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

SAM3 keeps a narrow use: a >=128px export set, as one feature among several,
never as a gate. **SAM3.1 remains unmeasured** — it ships only the original
`.pt`, and `convert_sam3_to_hf.py` maps *none* of it (1468 missing keys, 1867
unexpected, silently, under `strict=False`). The run that appeared to score it
was scoring a randomly initialised model. It needs a hand-written key map for
the multiplex layout before it is worth an hour of anything.

## 27. The family vote: the best feature on the rows it sees, which is 45.5%

* **Status quo** — **collected** (docs/measured.md § 14p). `verify.family` asks
  whether an image's recolour siblings carry the tag too, over structure
  `variants.group` already proved. On wd-tagger's own tags it is **AUC 0.7779**
  on the 456 of 1,000 pairs it can speak for (0.7624 pooled, 43.8% coverage,
  `acc` 0.823 where it separates) - against the cosine's 0.6310 on the same
  rows. It costs one scan of `images`. It was the only feature here that
  cleared 0.7 on the real population until entry 26 landed; **`neighbour` now
  scores 0.7526 on 84.3% of the pairs against this one's 45.5%** (§ 14z), so
  the honest summary is that `family` is the better scorer and the worse
  instrument, and the refit keeps both - `family?`, its silence column, still
  carries a large negative weight.
* **Improvement** — what is left is coverage and the caveat. Coverage rises
  with `pad variants` and is structurally capped at whatever share of the
  corpus has siblings; the caveat is that a recolour is near-identical input,
  so this is the least *independent* feature here - it says a tag is out of
  family, not that it is false. **Yardstick:** entry 5's regression with and
  without the term, and the flagged-tag count corpus-wide.
* **Code ready** — the scorer is written and run (`pad verify family --set
  tags`). The corpus-wide flagging pass is not, and waits on entry 5 for the
  same reason entry 24's column does: nothing consumes it yet.
* **Time** — hours, inside entry 5's.

## 8. Cut the 3.1 days on the rows where the merge does nothing — SUPERSEDED in half by entry 30

**The facet half of this entry is gone, not decided** (2026-09-06). `attrs` no
longer writes the ten fields at all (entry 30), so "skipping the call loses the
facets" is no longer a cost the skip has to pay - there are no facets on the
rows either way. What is left of this entry is the pure caption question: on
tier >=1 the merge adds +0.023 [-0.034, +0.079] over the top-ranked caption, so
**3.1 days of card buys a difference whose CI includes zero.** That is now a
one-predicate change with nothing hanging on it, and the only reason not to
make it is that the merged caption is also what `embed-text` embeds, so the
skipped rows would carry a captioner's raw text into the text vectors. Measure
that before cutting.


* **Status quo** — `attrs` runs on **511,713** pending rows at 0.96s: **5.7
  days, not 68** (docs/measured.md § 14g; the count is up from 484,593 because
  entry 16's restore put 22,613 rows back, § 14k). The tier rule is measured (§ 12) and says
  the top-ranked caption names the subject 0.244 uncorroborated against 0.513
  corroborated, corpus-wide 381,068 rows (54.9%) below the line.
* **Improvement** — **on tier >=1 the merge is a no-op**: +0.023 [-0.034,
  +0.079] over simply taking the top-ranked caption, against +0.111 [+0.065,
  +0.155] on tier 0 (§ 12b). Measured on the rows `attrs` actually still owes
  rather than on the corpus (§ 12c), the cut is **280,954 rows of 484,593
  (58.0%)** - which was 27.5 days of 47.4 and is now **3.1 days of 5.4** - by
  writing the top caption verbatim where nothing needs reconciling. **Yardstick:** subj@12 on the
  `opus` set for the rows that skip the call, against 0.543. The other half of
  the yardstick — what the facets on those rows are worth — is collected
  (§ 12d) and it is `perspective` alone.
* **Code ready** — partial, and one piece of it arrived for free: the tier is
  one `bench.agreement` call on the captions `attrs.build_prompt` already holds
  (module level since 2026-09-03, so it is callable from a scorer). The skip is
  a predicate in `pipeline.STAGES` and a cheap writer for the skipped rows, and
  neither is written.
* **Time** — hours to build, and **the facet question it waited on is now
  answered** (docs/measured.md § 12d): of the three fields the case for keeping
  the call rested on, `medium` is a constant (99.1% "digital painting", and a
  bag of wd-tagger tags reproduces it exactly), `style` is half synonym choice
  and every discriminative word in it scores 0.76-0.99 AUC off the same tags,
  and only `perspective` holds anything the merge is producing - 0.588 against
  a 0.430 majority, so a cheap pass recovers 28% of it and the call keeps the
  rest. **The exchange rate entry 15 was supposed to price has already been paid
  in full, and it demoted this entry rather than promoting it** (§ 14g): the
  merge went 9.2x, so the trade is no longer "cut the facets on 313,614 rows to
  save 27 days", it is "cut *one field on 280,954 rows* to save **3.1**". That is
  now a decision rather than a measurement, and it is the user's: one perspective
  label per tier->=1 image against three days of card.

Coverage is not the goal; honest conditioning is. An image whose subject cannot
be determined is still useful — size, palette, colour count and perspective are
reliable — and forcing a subject onto it poisons the training condition.
(`medium` was on that list until § 12d; it is one value on 99.1% of rows, so it
conditions nothing.)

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

**Before the skip, the facets — measured, and it is one field** (§ 12d).
Skipping the call loses every facet on those rows, and most of them were never
carrying anything: `time_of_day` is an escape hatch on 96.2% of tier-0 rows and
95.6% of tier >=1, `setting` on 95.6% / 92.8%, `scenery` empty on 84.8% (§ 12b).
`medium` and `style` have now joined them for different reasons - one is
constant, the other is recoverable word by word from tags already stored - and
`perspective` is what is left. Whoever builds the skip writes a cheap
perspective predictor beside it or accepts 0.430-majority perspective on the
skipped rows.

**§ 12b's own facet percentages were read over `image_facets` whole**, which is
31% one variant family - 1,992 recolours inheriting one answer. § 12d re-reads
them on `inherited = 0`. Nothing in § 12b's conclusion moves, but any future
question about what a *call* is worth uses that filter.

**When entry 0's coverage lands**, re-run the § 12 table: a third opinion moves
the boundary to >=2 and takes tier 0 from 0.244 to 0.191. One constant, one
re-run.

## 11. `hf:opengameart` has no usable text — a constraint, not a task

* **Status quo** — `hf:opengameart` is 264,378 images, 38% of the corpus, and
  contributes 2.8% of the fine-tune pairs. There is no per-image text on those
  rows - 1,089 distinct tag strings and 1,143 distinct descriptions across all
  of them - and generating it scores 0.08, with 40% having no determinable
  subject at all.
* **Improvement** — none to build: this entry is the constraint the others have
  to respect. It says entry 7 must not be pointed at these rows. What it no
  longer says is that entry 8 will thin the slice out (100.0% of it is
  uncorroborated, which is where the merge earns its call), and it no longer
  asks for the per-source breakdown either: **that is collected**
  (docs/measured.md § 14m). `emb_pixel` beats `emb_image` on **all 14 sources**
  and largest on the two with the fewest training pairs - `hf:lpc-4view`
  +0.1054, `hf:opengameart` +0.0546 - with three quarters of the gain surviving
  on images that were never a training pair. The cutover is safe per source.
* **Code ready** — n/a. A finding, and its query has been run.
* **Time** — done; what is left of this entry is the constraint, not a task.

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

## 3. No smaller model writes the merge — RULED OUT, see entry 8

**Still ruled out, but cite it for the right reason.** § 9 killed `qwen3:1.7b`
and `qwen3:4b` on **accuracy** - the paired CI excludes zero on the full 809 -
and batching changes nothing about that. What it did *not* establish is the
rate: 58.6 and 41.0 calls/min were ollama serving one request at a time, which
is batch-1 and understates any model that fits in VRAM. Do not quote those as
"the rate a small model gets". Entry 15 owns that question.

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


# Needs the GPU

Same ordering, but the unit is hours of card and these compete with `pad run`
rather than with each other. Entry 21 is the exception in kind: it *measures*
the pipeline while it runs and takes nothing away from it. For the
rest the question is not "is this worth doing" but "is this worth stopping a
pass that is already booked for days", and the answer is usually no - see
"What beats just running the pipeline" above.

## 15. Re-ask what a merge call has to cost, on the rows that keep it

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

**Why it leads the card list.** Every judgement here is a dot product against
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

## 28. Ask the VLM the closed question instead of reading its open answer

* **Status quo** — `attrs` generates tags freely and the pipeline believes
  them. A free-generation model is at its worst calibrated exactly there.
* **Improvement** — "is there a sword in this image? yes/no", and read the
  logprob of the yes token. Closed questions calibrate far better than open
  generation, the endpoint is already up (`qwen3-vl` serves three stages), and
  the answer is a continuous score rather than a word. **Yardstick:** AUC on
  `pad verify`'s negative control against entry 5's ensemble at **0.8038**
  (§ 14z - the bar moved by +0.078 when entry 26 landed, so re-read it before
  quoting) and against entry 24's free agreement count, which it has to beat by
  enough to justify its cost.
* **Code ready** — partial. `attrs`'s client is the template; the prompt and
  the logprob read are not written, and llama.cpp must be asked for logprobs.
* **Time** — **card-bound and priced out corpus-wide.** At ~6 tags an image
  over 694k rows this is the same arithmetic that ruled out entry 3. It is an
  export-set or tier-0 instrument, same verdict as SAM3, and the two are then
  directly comparable through `pad verify`. Respect `caption.PARALLEL` — the
  concurrency is one number in four places (CLAUDE.md).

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

## 21. `qwen-daily` still has § 14f's bug, and nothing in the pipeline notices

* **Status quo** — no pipeline stage uses `qwen-daily` any more (§ 14g moved
  the last one), but it is still the interactive daily driver, and the § 14g
  baseline caught it doing exactly what § 14f caught the captioner doing:
  `making room for prompt cache entry, removing oldest entry (size = 206.839
  MiB)`, then reprocessing all 1290 prompt tokens of a request whose first ~600
  are invariant.
* **Improvement** — `--cache-ram 0`, or a large enough cache to stop thrashing;
  and `-c 131072` against a workload that never exceeded 1896 tokens is the
  same "context 32x the prompt" this file used to call entry 19's suspect, now
  with a measured prompt distribution behind it (p50 281, p99 1643, max 1896
  over 20,000 releases). **Yardstick:** prompt eval tok/s off one
  `print_timing` line before and after; the § 14g baseline of 345 tok/s is the
  number to beat.
* **Code ready** — **applied, unmeasured** (2026-09-04). And the two proposals
  turned out to be one: `--cache-ram` was already at llama.cpp's 8192 MiB
  default, and the eviction is `-c`'s fault, because **an entry is sized by the
  slot context and not by the prompt** - 204 MiB for a 1500-token request at
  131072. `-c 16384` in `config/llama-swap.yaml`, llama-swap reloaded,
  docs/measured.md § 14h.
* **Time** — one `print_timing` line against the 345 tok/s baseline. Entry 22
  gave the card back on 2026-09-05, so the wait is over and the only reason
  this stays near the bottom is its value: it still buys **no pipeline
  throughput at all**, only an interactive session's latency.

**Why this is not entry 19 again.** Entry 19 was worth an hour because `attrs`
was 68 days and ran on this endpoint. It does not any more, so the same fix on
the same endpoint is now worth an interactive session's latency and nothing
else. The measurement that mattered has been made; this is the leftover.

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
