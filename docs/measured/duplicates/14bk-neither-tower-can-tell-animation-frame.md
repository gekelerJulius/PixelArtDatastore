# § 14bk. Neither tower can tell an animation frame from a different sprite, and the labels' real yield is a retirement audit (2026-09-08)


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
