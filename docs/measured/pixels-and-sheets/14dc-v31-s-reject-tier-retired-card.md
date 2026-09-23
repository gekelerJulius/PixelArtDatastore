# § 14dc. v31's reject tier is retired, and a card's place counts from the bottom (2026-09-14)


**Which tier.** v32's second look is 108/109 fresh, lb 0.94994, short of 0.95
by 0.00006, so `retire_fires` refuses it. v31 is certified at the same size:
`:top` 110/110 and `certify:v31 fresh` 109/109, both lb 0.967. Three more reads
agree:

- v31's own edge band was 38/40.
- `:random` cards inside their round's tier, v29-v33, kept 0 of 122 (ub 3.0%).
- `:top` plus `certify` on v31-v32 kept 1 of 439 (ub 1.3%).

**Who is in the crossfire.** Every keep in a reject band from v29-v33 was asked
again, blind (v34's 5 band keeps have not been yet):

| bands | cards | keeps | kept twice | flipped | real keepers per card |
|---|---|---|---|---|---|
| 430k-481k (at the cut) | 414 | 18 | 9 | 7 | 9/414, 2.2% [1.0, 4.1] |
| ~500k | 131 | 21 | 14 | 4 | 14/131, 10.7% [6, 17] |
| 538k | 40 | 13 | 9 | 4 | 9/40, 22.5% [11, 38] |

v33's 13 band keeps, asked after the retire, moved the cut's row from 4/320
(1.3%) to 9/414: 5 of its 6 keeps at 458k-481k were kept again. The tier the
retire took ends at 456k, so these are the cards just past its edge.

At the cut about half the losses are ambiguous. Past it they are real keepers. Counting a
0.5 as half would move no band across 90%: the 500k bands read 34-35.5/40.

**Positions.** A card stored its place as `rank/of`, a share of its round's
population. Retiring ~40% off the top would read a card at 40% of its round as
40% of what is left. `_placed` counts from the bottom instead, which a retire at
the top leaves true. Cards the retire took drop out. So do the 1,150 unranked
uniform cards: placed by score among today's images, every one the tier took
would sit at x = 0. Dropping them before the retire, `probes/suspects_positions.py`:

- reject tier 470,216 -> 476,015 (+1.2%);
- train ceiling 558,690 -> 567,499;
- train tier 520,142 either way (8/542, ub 0.029).

**Two holes in `_eligible`.** It excluded only answers under `reject_suspect`,
so it would have retired the holdout's 256 live images (all keeps, answered
under `:holdout`) and the tier's share of v34's 410 unanswered cards. Both are
now excluded.

**The retire.** The dry run lists 455,804 images and excludes 8,139 that a
person judged. 239 listed images hold only old `reject_suspect:shelved` cards,
never dealt. 57,093 byte copies and recolours go along, less the 4 with a keep
on a reject deck.

The apply retired 516,479 rows: 49,058 under the rule's reason and 467,421 as
"recolour of" another listed image. Most of the 410,759 "skipped" listed ids
were already taken that way, and every listed id is gone. 60,675 were outside
the list.

- **It took 117 images a person had kept on `/label?q=rejectlike`.** `_eligible`
  and the apply-time re-check read only `reject_suspect` answers. Both now read
  any `reject%` verdict.
- **The restore.** `rejects` keeps no id, so the paths came from
  `prerepair.db` (09-08), matched to rows under exactly `reject_suspect:v31`.
  112 are back, with their verdicts and cards moved to the new ids, plus 73 byte
  copies and recolours. The other 5 were ingested after that backup, and
  `dupe_edges` names no path for them, so they stay retired.
- **13 of v34's 120 reject-band cards** went as recolours of listed images. The
  `_spent` guard covers `shape_sha` families only, not the pairwise merged
  relation.

40 cards drawn uniformly from the list, with paths captured while the images
were live, were dealt as `again:retired:v31`: **40 of 40 rejected again**, a
one-sided 95% lower bound of 92.8% bad over the whole retired list.

**The train cut.** `REJECT_SEARCH` is off and `TRAIN_CARDS` is 330. The train
tier went 510,130 (v34) -> 533,210 (v35, 11/655) -> 578,456 of 663,428 (v36,
14/990, ub 0.024). The curve's ceiling is 591,628.

v36's tier ends at v35's highest `:train` card (87.2%), and only 26 cards sit
above 80%. v26-v28's 330 cards are unranked and drop out. Older rounds reach
78-83% of today's population, so the unweighted pool leans to the clean bottom.
Weighting each card by the population it stands for
(`probes/suspects_train_weighted.py`) gives 1.60% at 578k, with Kish n_eff 937
and ub 2.63%, against 1.41% unweighted. The bias is real but small, and the
tier passes either way. The fresh `v35:tband:559870` read 0/40.

What stops the tier now is how far up the cards reach, not the bound: each
round's `:train` deck reaches the previous tier. Expect the next round to end
at or below the 591k ceiling.

**Parked at v36.** On 2026-09-14 the owner called the tiers good enough to use
and left the rest of the train cut for later. v36 scored 663,428 images:

| tier | images | share |
|---|---|---|
| train | 578,456 | 87.2% |
| middle | 84,634 | 12.8% |
| reject, neither certified nor retired | 338 | 0.05% |

Another 25,832 live images sit outside that population. 4,864 of them are
person keeps; the rest are the holdout and rows with no vector.

The ceiling caps what more rounds can add at 13,172 images, 2.0%. v36's deck
(510 cards, plus 40 re-asks) is dealt and unanswered, so resuming the loop means
answering it (TODO 46). Nothing reads the tier yet (TODO 50), and nothing has
checked which styles the 84,972 it leaves out take with them (TODO 48).
