## 14en. v36's reject tier is 30% bad; a head fit on the retired half ranks it 2.7x

*2026-09-22, `probes/reject_head77.py`, TODO entry 77.*

### Step one: what v36's reject tier actually is

The `certify:tier:reject` cohort - 300 cards drawn uniform over the **live**
reject tier on 2026-09-21 and answered by hand the same afternoon - reads
**90 of 300 bad, 30.0%** [25.0, 35.5]. The tier's cut was calibrated at
`EDGE_BAD = 0.90` on the 663k corpus of 2026-09-14; the corpus is 6.37M now
and 82% of everything scored in the three days to 2026-09-22 lands in
`reject`. v36 is extrapolating off its calibration set onto a ten-times larger
corpus with a different source mix (spriters 972k and pixilart 587k dominate
the live reject tier), and the owner's 2026-09-20 call - those 1.92M rows stay
live until a rule is certified on *this* population - is what that number
vindicates. **A further 400 cards would have measured 30% ± 4.5 and nothing
else**, so they were not dealt.

### Step two: the head

Positives are the retired **judgement** rows (`manual_review%`,
`reject_suspect%`, `medium:%`), 60,000 sampled per family; `blank`,
`too small`, `duplicate` and `unsplit` are rules a head would simply relearn
and are 2.2M of the retired half. Negatives are 150,000 of v36's live `train`
tier. Features are the stored SigLIP2 vector alone: the 22 scalars need a
current `emb_iso`, which is a full `pad outliers --iso` pass, and the entry's
premise is that the vectors are already on disk. Plain logistic regression,
325,036 x 1,152, ~50 minutes on cores 8-19 with `PAD_DEVICE=cpu` (the card had
a game on it and was never needed).

Every image a person has answered under `reject_suspect` is excluded from the
fit, so the § 14u trap is closed by construction: the training label is a
rule's output and is never scored.

| read on | n | bad | AUC |
|---|---|---|---|
| train pool (circular, quoted only to show it converged) | 325,036 | 0.547 | 0.9977 |
| every person-answered card | 13,820 | 0.535 | **0.9410** |
| **uniform over v36's live reject tier** | 300 | 0.300 | **0.7993** |

The 0.94 is the deck, not the head - those cards were dealt by the strata a
suspects round samples, which are chosen to be separable. **0.7993 on the 300
uniform cards is the honest number**, and it is the same lesson as § 14em.

### What it could retire, and why it retires nothing yet

Thresholds are quantiles of the head's score over the 13,820 answered cards;
precision is on the 300 uniform ones, with entry 43's one-sided 95% bound.

| cut | flagged of 300 | bad | 95% lb |
|---|---|---|---|
| q0.50 | 92 | 54/92 = 0.587 | 0.496 |
| q0.70 | 50 | 35/50 = 0.700 | 0.576 |
| q0.80 | 40 | 30/40 = 0.750 | 0.613 |
| q0.90 | 26 | 21/26 = 0.808 | 0.637 |
| q0.95 | 18 | 15/18 = 0.833 | 0.623 |
| q0.99 | 13 | 12/13 = 0.923 | 0.684 |

So the head is **2.7x the tier's own base rate** at q0.90 (0.808 against
0.300) and is doing real work - but the best lower bound anywhere on the curve
is **0.684 against `BAR = 0.95`**, and the top of the curve is 13 cards. It
retires nothing. The bound is sample-limited, not obviously model-limited: at
0.92 observed, clearing 0.95 needs a few hundred cards at that cut, not 13.
The next measurement is therefore a deck drawn *at* the head's own top
quantile over the live reject tier, which is the deck shape entry 77 asked for
and is now worth the owner's hours; a uniform one is not.

Left unmeasured: the scalars (they need the `--iso` pass), LightGBM over the
concatenation the way `suspects.fit` does it, and whether the `medium:%`
positives - 1.79M rows retired by another model's gate - are half of what the
head learned.

### The top-quantile deck: 394 bad of 395

`probes/reject_head77_deck.py` dealt 400 cards as `certify:head77:top`, drawn
at the head's own quantiles of the 1,837,176 live reject-tier rows it had not
already carded. Answered 2026-09-22.

| band | rank range | answered | bad | 95% lb |
|---|---|---|---|---|
| top 0.05% | 0-918 | 119 | 118 = 0.992 | 0.961 |
| 0.05-0.2% | 918-3,674 | 108 | 108 = 1.000 | 0.973 |
| 0.2-1% | 3,674-18,371 | 88 | 88 = 1.000 | 0.967 |
| 1-5% | 18,371-91,858 | 80 | 80 = 1.000 | 0.963 |

**Every band clears `BAR = 0.95` on its own**, against a tier that is 30.0%
bad uniformly. That is one of entry 43's two looks, so nothing retires on it.

Two things follow. The uniform deck's q0.99 row above (12/13, lb 0.684) was
sample-limited exactly as it was read: the same region answers 0.99 on a
hundred cards. And the deck cannot place a cut, because its *widest* band is
still 100% bad - the edge is below 5%, outside the deck, so the second deck
redeals these four bands from uncarded rows (the independent look) and carries
four more out to 40%, 120 cards a band: at 100% bad the one-sided bound is
`0.05**(1/n)`, which needs 59 cards, and 120 still clears 0.95 with one miss.

Also worth knowing before reading a card: the head's *probability* is 1.000 to
three places in all four bands (max logit 21.4). It is an uncalibrated linear
head on normalised vectors, so only the rank carries information.

### The second deck, and the cut the owner took

`probes/reject_head77_deck.py` dealt 960 cards as `certify:head77:top2`, eight
bands of 120 over the 1,836,724 live reject-tier rows neither deck one nor any
`reject_suspect` card had touched. Answered 2026-09-22. Per band, entry 43's
one-sided 95% bound:

| band | rank range | bad | 95% lb |
|---|---|---|---|
| top 0.05% | 0-918 | 120/120 = 1.000 | 0.975 |
| 0.05-0.2% | 918-3,673 | 120/120 = 1.000 | 0.975 |
| 0.2-1% | 3,673-18,367 | 119/120 = 0.992 | 0.961 |
| 1-5% | 18,367-91,836 | 117/120 = 0.975 | 0.937 |
| 5-10% | 91,836-183,672 | 114/120 = 0.950 | 0.904 |
| 10-20% | 183,672-367,344 | 107/120 = 0.892 | 0.833 |
| 20-30% | 367,344-551,017 | 92/120 = 0.767 | 0.694 |
| 30-40% | 551,017-734,689 | 64/120 = 0.533 | 0.454 |

Deck one's four bands read 0.961-0.973 and deck two's same four read
0.937-0.975, so the top 1% is certified on two independent looks; the **1-5%
band cleared on look one (lb 0.963 on 80 cards) and misses on look two (lb
0.937 on 120)**, which is look one's 80 cards having been the lucky half.
Everything below 5% has exactly one look, and that is the standing caveat on
what follows.

A cut is not a band, so precision over one is the band-width weighted sum -
`bad = Σ wᵢpᵢ`, `var = Σ wᵢ²pᵢ(1-pᵢ)/nᵢ`, `lb = prec − 1.645·se`. That is a
**stratified normal approximation, not Clopper-Pearson**: the per-band bounds
above are exact, these are not, and the ones reading exactly 1.000 get zero
width from the normal form where the exact bound gives 0.975. Good lost is
`rows × (1−prec)` against the tier's 0.70 × 1,836,724 = **1,285,707** good
images.

| cut | rows | cum. prec | lb95 | good lost | % of the tier's good |
|---|---|---|---|---|---|
| 0.05% | 918 | 1.000 | 1.000 | 0 | 0.0% |
| 0.2% | 3,673 | 1.000 | 1.000 | 0 | 0.0% |
| 1% | 18,367 | 0.993 | 0.982 | 122 | 0.0% |
| 5% | 91,836 | 0.979 | 0.960 | 1,959 | 0.2% |
| 10% | 183,672 | 0.964 | 0.945 | 6,551 | 0.5% |
| **20%** | **367,344** | **0.928** | **0.903** | **26,449** | **2.1%** |
| 30% | 551,017 | 0.874 | 0.847 | 69,306 | 5.4% |
| 40% | 734,689 | 0.789 | 0.761 | 155,019 | 12.1% |

Two readings of `BAR = 0.95` disagree about where this stops. Per band it
certifies the **top 1%** - 18,367 rows - because the 1-5% band's 0.937 fails.
Cumulatively it certifies the **top 5%**, five times the rows, because the
1.000 bands above absorb the 0.975 below.

The owner took **20%** on 2026-09-22, overriding both: *"i would rather lose
some borderline reject images than keep too much trash images in and waste
compute on them."* The argument is the marginal band, not the cumulative
number - the rows 20% adds over 10% are **107/120 = 89.2% bad** on their own,
so what the extra 183,672 rows mostly buy is 164k images that stop being
captioned, embedded and re-scored every pass. It costs 26,449 good images,
**2.1% of the tier's good**, against the 5% budget the owner set one message
earlier, and `ingest.retire_family` keeps the row, the url in `meta` and the
vector in `emb_retired`, so `pad restore --reason 'reject_suspect:head77:top20'`
is the exact undo. This is a judgement call recorded as one: it clears neither
reading of the bar, and below 5% it has one look, not two.

`probes/reject_head77_retire.py` dry-ran the list (367,460 ids of a 1,837,302
pool, anyone who answered a `reject%` deck excluded) and `--apply` retired
exactly those, `retire_fires`' two-invocation shape for its reason.

### The retire, and why it first ran at 100 rows a minute

`--apply` finished 2026-09-22: **349,564** images retired under the reason or
as `: recolour of` it (byte copies and recolours follow their id through
`retire_family`), **15,012** skipped as a family member someone answered keep
or already retired. Its files went in the second `pad purge` (§ 14ds).

The first run managed ~100 ids a minute - a 344k-row pass at about 2.5 days -
and neither per-row commits nor the candidate query's shape was why. psycopg
server-prepares a statement on its 5th execution, and Postgres then switches
to a generic plan that cannot see the parameter: for a 1200x1200 image that
plan scans every live image of that size instead of the id's few `dupe_edges`,
**1,383 ms against 0.7 ms** per id. `db.connect` now sets
`plan_cache_mode = force_custom_plan`; a 500-id chunk replayed in a rolled-back
transaction went **240 s -> 1.2 s**, and the rest of the pass ran at
~19,000 ids a minute. It applies to every connection, so any loop with a
skewed parameter got the same fix.
