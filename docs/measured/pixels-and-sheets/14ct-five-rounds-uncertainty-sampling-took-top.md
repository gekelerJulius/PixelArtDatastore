# § 14ct. Five rounds of uncertainty sampling took `:top` from 96/108 to 108/110, the model is 25 points short on rejects wherever it says 0.5, and four of those rounds were all named v23


**The naming bug first, because it decides what can be quoted.** `next_round`
named a round `v{len(models()) + 1}`; after v21 and v22's failed deals were
renamed `.crashed` the count fell behind, and the rounds dealt at 20:48,
21:35, 22:16 and 22:52 (local) were all written as `v23.json`, each
overwriting the last. Fixed to one past the highest name. The overwritten
models are not recoverable as frozen, so everything below is a refit on the
verdicts written *before* each deck was dealt, which is also the only way to
score a deck on cards no fit had seen (`fit`'s `auc_cv` cross-validates over a
pool that uncertainty sampling fills with its own hardest cards, and fell
0.980 -> 0.938 while every cut got cleaner - it measures the pool).

**1. The cut improved every round, and is one card from BAR.** First look at
each round's `:top`, exact two-sided lb, BAR 0.95:

| dealt (local) | round | `:top` | lb |
|---|---|---|---|
| 17:36 | v18 | 120/150 | 0.7270 |
| 18:20 | v19 | 142/150 | 0.8976 |
| 18:48 | v20 | 121/136 | 0.8246 |
| 20:48 | "v23" | 96/108 | 0.8140 |
| 21:19 | v22 | 101/110 | 0.8504 |
| 21:35 | "v23" | 105/110 | 0.8971 |
| 22:16 | "v23" | 108/110 | 0.9359 |
| 22:52 | "v23" | 108/110 | 0.9359 |

v18 -> v20 was the rank-bin deck; the drop at the first uncertainty round is
the fire set moving under a new mix, and from there it climbs monotonically.
109/110 is lb 0.9504, so one fewer miss on the next `:top` certifies.

**2. The middle is miscalibrated towards keep, by about 25 points.** Every
uncertainty deck was drawn where the model of its time said ~0.5 (mean p
0.48-0.50 in all five) and came back 71-80% reject: 195/276, 211/277, 197/277,
204/270, 214/267 (last lb 0.7485). The random stratum reads the same way at
lower power - mean p 0.24-0.39 against 7-9/20 rejected - and the uniform 450
put the corpus base rate at 220/450. The model's errors lean towards keeping,
not towards retiring: consistent with the rank-900k bins' 6/120 rejects, and
the reason `:keep` exists (below).

**3. Ranking inside the uncertain band is barely above chance and moving
slowly.** Prospective AUC per deck, same card mix for the last five: 0.657,
0.659, 0.692, 0.773, 0.726; Brier 0.209 -> 0.175. On one fixed test set - the
22:52 deck, scored by every earlier cutoff - Brier falls 0.424 -> 0.175 and
non-`:top` AUC stays 0.50-0.55 until the final cutoff's 0.621. The Brier drop
is partly selection: that deck was drawn at 0.5 under the last model, where
earlier models were confidently wrong by construction. The AUC is not, and
says the cards near the boundary are not yet separable by this fit.

**4. `:keep` and `:rejectable` added to every round** (40 cards each, pooled
across rounds by `tally`, plus a first deal of 300 + 100 via
`pad suspects --keep 300`). `:keep` is uniform over the 100,000 lowest scores,
so 300 clean cards bound that tail's reject rate at 1.22% (exact two-sided
upper); `:rejectable` is uniform over every score >= 0.5, so a keep marked
there is a counter-example anywhere on the reject side, not only inside the
5,000 `:top` samples. Measure only: neither retires or protects anything.

Produced by `probes/suspects_rounds.py` (it prints UTC, two hours behind the
local times above).
