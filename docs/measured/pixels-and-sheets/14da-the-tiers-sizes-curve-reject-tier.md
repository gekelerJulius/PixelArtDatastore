# § 14da. The tiers are sizes on one curve, and the reject tier is nearer 430,000 (2026-09-13)


`:rejectedge` came back 90/90 at both 4,999 (v26) and 62,170 (v27), so both
cuts sat deep inside the tier. The owner set the rules and asked for a search
that finds both cuts automatically:
- **Reject cut:** the tier's lowest 5% by count must be ≥90% bad on its own. Retiring still needs BAR on both looks.
- **Train cut:** the widest tier ≤2% bad, confirmed by pooled `:train` with an upper bound ≤3%.
- **Search:** it never stops. `:top` waits until the tier size has moved <10% two rounds running.

**Which cards may place a cut.** `probes/suspects_calib.py` fits isotonic
P(bad | out-of-fold score) three ways and reads it on the 1,089 uniform cards:

| fitted on | Brier | score 0.39-0.89: predicted / answered |
|---|---|---|
| raw out-of-fold score | 0.0680 | 0.721 / 0.541 |
| every non-uniform card | 0.0715 | 0.767 / 0.541 |
| all cards, uniform 3x (in-sample) | 0.0659 | 0.706 / 0.541 |
| uniform cards only, cross-fitted | **0.0650** | - |

The deck's other strata were drawn on old models' scores, and on the upper half
they read a third too bad. A card drawn uniformly from a rank range is unbiased
at its rank, whatever the range. So every card now records its `rank` and the
population size `of`, and `fit` hands `_tiers` only cards that carry a rank,
plus the old uniform cards placed by their out-of-fold score.

**What the uniform cards say today**, under v28 over 1,197,317 fresh images:

| tier | size | cut |
|---|---|---|
| reject | 428,423 | s >= 0.953 |
| train | 543,480 | s <= 0.086 |
| middle | 225,414 | - |

The curve is coarse steps: P(bad) 0.951 from 20% to 30% of the ranking, then
0.778 at 40%. The size is an estimate for the probes to settle, not a
certification.

**The search** (`next_round`) deals, per cut, the rule's own band at three sizes.
- **Spacing:** the estimate, one step below and one above. The step is as far as the cut last moved, clipped to 5-25%.
- **No overlap:** neither tier's candidates reach into the other.
- **Why 25%:** the first live try at 50% put a reject band at scores 0.10-0.18 and a train band at 0.96-0.98.

Answered bands enter the same curve, so the next estimate moves toward them.
The rest of the deck:
- `:train` uniform over the train tier;
- `:random`;
- 40 re-asks;
- `:top` only once the size is stable and no certified round already sits within 10% of it.

`_cuts`, `TOP_FIRE`'s fallback and the two edge strata are gone
(`tests/test_suspects_tiers.py`).
