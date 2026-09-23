# § 14bl. Why § 14bk's copies invert, and the caveat on its replication: 0 of 15 copy pairs are training positives, 32 of 44 recolours are (2026-09-08)


§ 14bk flagged `pixel_img` scoring the hand-labelled `copy` pairs *below* the
recolours (0.2394 against a base 0.6970) and left the cause as a guess about
entry 36's training set. It is checkable from the columns, and the guess holds:

| hand label | n | same `shape_sha` | same `variant_id` | both sides held out |
|---|---|---|---|---|
| copy | 15 | **0** | **0** | 1 |
| recolour | 44 | 32 | 32 | 2 |

**None of the 15 live `copy` pairs were ever a training positive.** `variants`
did not group a single one - no shared signature, no shared family - so the
fine-tune never saw them, while 32 of the 44 recolours are exactly the class it
was trained to pull together. The inversion is not the model preferring
recolours to copies; it is the automatic prover having already taken every copy
it could prove, so the ones a person still had to judge are the residue it
could not - all 15 at identical native dimensions but a different silhouette
hash. `/pairs` is the queue for what the exact test cannot answer, which is
what makes this set interesting and also what makes it unrepresentative of
"copies".

**The caveat this puts on § 14bk's replication.** Its 0.4722 -> 0.8208 is on
59 positives of which only 3 have both sides outside the fine-tune's families.
It is a valuable second reading - the population is selected by a person rather
than by the old model's own cosine, which is the selection § 14bg had to argue
around - but it is *corroboration on a differently-selected population, not an
independent held-out one*, and § 14bg's 0.4505 -> 0.8393 remains the number
entry 37 should be quoted on. Held out, § 14bk's arm is 3 pairs and cannot be
read at all.
