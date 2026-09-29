## 14fl. v4's retirements read blind, v5 armed, a bulk label kept out of training, and v6 not adopted

*2026-09-28/29, `probes/gate_read.py` (the read), `probes/gate_five.py --v5 /
--v6 --freeze` (the fits, `since()` for the comparison), `probes/gate_bulk.py`,
`probes/gate_cover.py`, `probes/gate_border.py`, `probes/gate_deck.py --v5low /
--border` (the decks). Logs: `logs/gate-*.log`. Entry 96.*

**The read.** The 990 `gate:v4:<src>:near|high` cards, blind, 1-5 on
`/label?q=readgate` (notpix counts as a 1):

| stratum | n | 1 | 2 | 3 | 4 | 5 | 4-5 |
|---|---|---|---|---|---|---|---|
| itch near / high | 51 / 1 | 46 / 0 | 2 / 0 | 3 / 1 | 0 | 0 | 0% |
| knownworld near / high | 31 / 7 | 31 / 7 | 0 | 0 | 0 | 0 | 0% |
| pixeljoint near | 50 | 31 | 15 | 2 | 2 | 0 | **4.0%** |
| pixeljoint high | 50 | 43 | 5 | 0 | 2 | 0 | **4.0%** |
| pixilart near / high | 100 / 100 | 65 / 89 | 29 / 10 | 5 / 1 | 1 / 0 | 0 | 1.0% / 0% |
| reddit near / high | 75 / 75 | 72 / 70 | 2 / 2 | 1 / 2 | 0 / 1 | 0 | 0% / 1.3% |
| reddit-authors near | 75 | 56 | 14 | 3 | 1 | 1 | **2.7%** |
| reddit-authors high | 75 | 72 | 2 | 1 | 0 | 0 | 0% |
| spriters near | 150 | 97 | 29 | 22 | 2 | 0 | 1.3% |
| spriters high | 150 | 122 | 7 | 16 | 5 | 0 | **3.3%** |

Four strata fail the owner's 2% rule. For pixeljoint and reddit-authors, no
raised cut restores a band that is ≤ 10% 1s, so the rule has no cut to give. v4's
misses are not near its cut: the readgate cards rank 1-2 above 4-5 at **AUC
0.47** under v4, which is chance. v4 cannot see its own mistakes, so a cut
moved along v4's p restores 1s as fast as it restores keeps. Every card scored
2-5 was restored on its own answer, and the rest of v4's retirements stay
retired. The card that restored most was the SD Gundam G Generation rip
(below).

**v5** is the v4 recipe refit with the 990 cards and every answer since v4's
freeze. It was compared with frozen v4 on the 3,055 scored rows that v4 was
never fit on, with v5 out of fold:

| rows | AUC 1-2 vs 4-5, v4 → v5 | at v4's 1-2 catch: 3s / 4s retired, v4 → v5 |
|---|---|---|
| all since v4 | 0.9795 → 0.9859 | 16.3% → 11.0% / 3.0% → 1.4% |
| readgate cards | 0.4673 → 0.7700 | (all retired by v4 by construction) |
| since v4, not readgate | 0.9807 → 0.9842 | 2.3% → 2.9% / 0.2% → 0.0% |

The gain is in the readgate cards, v4's own errors. On everything else the two
tie. Each cut is the p that loses 1% of that source's 4-5s out of fold
(owner, 2026-09-29): DEFAULT 0.718, pixilart 0.773, spriters 0.824,
reddit-authors 0.913. **Armed 2026-09-29 01:40** as `reject_gate:v5 ...`. It
retired 53,912 in its first 2h40m, 99% of them pixilart arrivals. v5 judges
arrivals only. Rows v4 already scored keep v4's p, and what v4 retired stays
retired. `reject.V4_REASON` names v4's reason for the probes that read it.

**The bulk label.** v4 retired 89% of the SD Gundam rip on spriters (~113k
images of one artist's detailed mechs). The owner keeps it: 270 cards read
scored 1:45, 2:3, 3:217, 4:5. The other 112,653 were scored 3 unseen, under
deck `bulk:sdgundam`, which restored 102,566. As training rows the bulk is 70%
of the set. The rip's own rows, compared on the other 23,597 cards (gate_five's
logistic head, out of fold by family, cut at 1% 4-5 loss):

| arm | AUC | 1s retired | rip retired |
|---|---|---|---|
| none | 0.9937 | 90.8% [90.4, 91.2] | 89.2% |
| read cards only | 0.9936 | 89.7% | 10.0% |
| + bulk at weight 1 | 0.9880 | **70.6%** [69.9, 71.3] | 0.0% |
| + bulk, weight held to the read count | 0.9935 | 89.5% | 1.3% |

The 270 read cards alone teach the rip (89% → 10% retired) and cost 1.1 points
of 1s. The bulk at weight 1 costs 20 points of 1s everywhere else. So a
`bulk:` answer acts on the corpus and never trains: `answers.NOT_BULK` is
ANDed into `gate_five.scores` and `pref.data`.

**A coverage pick would not have found the rip.** In the replay, labels are
taken as of 2026-09-28 15:00 on a 1-in-13 live sample (518k, 1.34% rip). The
rip is *nearer* a label than the rest (median 1 - cos 0.076 against 0.138) and
sits in smaller Voronoi cells (1,027 images/label against 1,482). The rip makes
up 0% of the top 0.1/1/5% by distance, by cell size, or by the most
under-labelled k-means clusters. Its 18 clusters rank 243-999 of 1000. A dense,
confidently wrong region looks well covered, so neither coverage measure
replaces reading what the gate retired.

**Where v5 is weak, and the two decks that asked.** v5's out-of-fold error
rises with `far2`, the distance to the second-nearest labelled family. Of the
4-5s near a label, 1.1-1.2% are retired at p 0.5, against 11% at far2
0.24-0.29 and 23% past 0.29. About 4% of the corpus lies past 0.24.
`gate_border.py` picked 60 by greedy far2 among dense neighbourhoods, and 60
uniform live images rode along as the rate. `gate_deck.py --v5low` dealt
the 240 lowest-v5 of v4's untouched retirements plus 60 uniform. The low picks
read 1:9, 2:23, 3:206, 4:2, mostly more of the rip's kind. The uniform ones
read 1:49, 2:9, 3:2, so v4's retirements are 0.97 bad [0.88, 1.00] where no card had
been.

**v6** is v5 refit with those decks. On the 426 scored rows v5 was never fit
on (145 bad, **17 good**), 1-2 vs 4-5 AUC reads v5 0.9006, v6 0.8901,
paired bootstrap **-0.011 [-0.054, +0.031]**. At v5's 1-2 catch, v6 retires
fewer 1s (63.9% against 68.7%) and neither retires a 4-5. The interval is
±0.04 wide: 17 goods cannot detect anything smaller than the whole v4 → v5
gain on its own rows. So this is not a tie. Nothing here argues for v6, and the
test that could, some hundred more 4-5s arriving, has not been paid for.
`.gate_combined_v6.pkl` is frozen and not armed. v5 stays live.
