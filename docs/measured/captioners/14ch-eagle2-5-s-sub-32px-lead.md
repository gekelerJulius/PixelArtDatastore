# § 14ch. Eagle2.5's sub-32px lead holds at n=500 and mostly washes out in the merge: +0.037 [-0.005, +0.079] (2026-09-11)


TODO entry 42's two yardsticks, pipeline stopped. `pad bench caption` wrote
the 300 missing `eagle2.5-8b` captions and 19 `qwen3-vl` ones for the 500-row
`opus` draw, then `probes/capgate.py -n 500` paired them.

| | subj@12 | d vs `qwen3-vl` | <32px | >=32px |
|---|---|---|---|---|
| `qwen3-vl` | **0.396** | - | 0.257 | **0.510** |
| `eagle2.5-8b` | 0.388 | -0.008 [-0.052, +0.036] | **0.360** | 0.411 |
| `florence2` | 0.287 | -0.109 [-0.153, -0.063] | 0.210 | 0.350 |
| `joycaption` | 0.287 | -0.109 [-0.153, -0.067] | 0.154 | 0.395 |

477 scorable rows: 214 below 32px native, 263 at or above. Pooled, Eagle is a
tie inside a ±0.045 minimum detectable difference; **below 32px it is +0.103
[+0.037, +0.168]** and above it -0.099 [-0.156, -0.038] - § 14cd's split, at
2.4x the rows and with both intervals still clear of zero. Eagle wrote its 300
at **113.1 img/min, card at 90%, 178 W, 8.6 GB peak** (the bench's own line),
so the 40,498 rows below 32px are **6.0 h**, not § 14cd's 10.0.

**But the ensemble is what ships, and the merge takes most of it back.**
`probes/eagle_merge.py` re-merges the same 214 small rows blind twice - Eagle
left out (`PAD_ATTRS_SKIP`, what the pipeline runs everywhere else) and Eagle
ranked first in `attrs.SMALL_FIRST` with a description of what capgate
measured - and pairs `merged`'s subj@12:

| `merged` on 214 rows below 32px | subj@12 |
|---|---|
| Eagle ranked first | 0.369 |
| without Eagle | 0.332 |
| **paired difference** | **+0.037 [-0.005, +0.079]**, minimum detectable ±0.042 |

3m19s of card at 78-100%. The store was left holding the without-Eagle arm,
merged blind - as `pad bench caption merged` leaves every row it scores, not the
sighted merge the pipeline writes.
A +0.103 lead in the best single caption is a +0.037 lead after the
reconciler, and that is inside what 214 rows can resolve: **the most it can be
worth is +0.079 subject on the 3.3% of the corpus drawn below 32px**. That is
the number the stage-packaging cost - a second interpreter for transformers
4.57, or a GGUF nobody has made - has to be weighed against.

**Declined as a stage** (2026-09-11). The interval does not clear zero, and its
top is +0.003 corpus-wide. That does not buy ~5h of Eagle plus a re-merge of
every already-merged small row. Re-open it only with a merge difference whose
lower bound clears zero, which needs more hand-labelled sprites below 32px, not
more card.
