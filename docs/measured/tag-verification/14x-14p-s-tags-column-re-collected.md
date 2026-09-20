# § 14x. § 14p's tags column, re-collected on a draw that reproduces (2026-09-05)


§ 14u found `verify.triples(source='tags')` was never seedable, which left every
number in § 14p's real-population column un-re-derivable from its own command.
Re-run on the seeded hash draw, `-n 1000 --set tags --seed 0`, on the E-cores
while the card ran entry 22's pass:

| scorer | AUC | 95% CI | pairs | decided | acc | § 14p |
|---|---|---|---|---|---|---|
| `family` | **0.7695** | [0.737, 0.798] | 455 | 0.815 | 0.822 | 0.7779 |
| `cosine` | 0.6120 | [0.592, 0.631] | 1000 | 1.000 | 0.640 | 0.6170 |
| `agree` | 0.5677 | [0.548, 0.588] | 1000 | 0.435 | 0.657 | 0.5587 |
| `freq` | 0.5175 | [0.491, 0.543] | 1000 | 1.000 | 0.506 | — |

**The old numbers were sound, just unreproducible.** Every scorer lands inside
or beside its § 14p value and the ordering is unchanged, so nothing built on
that column has to be revisited - which is worth stating explicitly, because
"the draw was broken" and "the results were wrong" are different claims and
only the first one is true here.

Entry 5's ensemble on the same draw is **AUC 0.7266 [0.705, 0.747]**, n=1000,
out-of-fold and grouped by image - pooled over both conditions, so it sits
between § 14r's 0.7802 where `family` speaks and 0.6548 where it does not.

**Its weights corroborate § 14u from the other direction.** `freq` gets a
**negative** coefficient (-0.325): a commoner tag is *more* likely to be the
stolen one, which is precisely the mechanism that made wd-tagger's
frequency-correlated confidence score below chance. Two independent fits of the
same fact, and neither was looking for it.

| term | weight |
|---|---|
| `family` | +1.069 |
| `family?` (silent) | -0.715 |
| `cosine` | +0.397 |
| **`freq`** | **-0.325** |
| `agree:qwen3-vl` | +0.203 |
