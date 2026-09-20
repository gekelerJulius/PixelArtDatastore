# § 14cy. v26 answered: the train tier holds, and the reject tier was set far too tight (2026-09-13)


v26's 460 cards and 40 re-asks, read by `suspects.tally` / `again_tally`
(exact two-sided 95% intervals):

| stratum | rejected | interval |
|---|---|---|
| `v26:top` (s >= 0.9993, 4,999 fires) | 110/110 | [0.967, 1.00] |
| `v26:rejectedge` (1,400 nearest that cut) | 90/90 | [0.960, 1.00] |
| `v26:random` | 21/60 | [0.23, 0.48] |
| `v26:trainedge` (1,400 nearest s = 0.095) | 10/90 | [0.05, 0.19] |
| `v26:train` (s <= 0.095) | 2/110 | [0.002, 0.064] |
| `again:keep` (oldest keeps, blind) | 13/40 | kept 27 [0.51, 0.81] |

The train tier reads 1.8% bad against the 2% target, but its upper bound is
6.4%: 110 cards cannot tell 2% from 5%, and `:train` accumulates over rounds for
that. Its edge is five times dirtier, so the cut sits where the bad share
turns. The reject edge was as clean as the top, so the top 5,000 was a fallback
set far tighter than it needed to be. A third of the oldest keeps are rejects
now, which is the strictness drift § 14cw measured, and they now train as 0.5.

**v27** (fitted on 11,900 cards, 9,619 rejected; 15 dropped for no vector):
AUC 0.982. The uniform cards place both cuts for the first time: train
s <= 0.0982, reject s >= 0.9966, **which fires on 62,170 unanswered images**
against v26's 4,999. That is twelve times the tier on one round's answers, so
it is not trusted until its own `:top` and a `certify:v27 fresh` both clear
lb 0.95.

**The round loop's unattended failure.** v26's `:top` cleared the bar, so the
label page's automatic round drew its second look first, and `certify` raised
`model has vdim=1152 and needs a vector`: 3 of the 10,518 retired cards have no
`emb_retired` row. The job's output goes to DEVNULL and a crashing round is
relaunched every ten minutes, so this would have repeated silently. `certify`
now drops those cards, as `_training` does
(`tests/test_label.py::test_certify_of_a_vector_round_skips_a_retired_card_with_no_vector`).
Re-run by hand: `certify:v26` drew 110 of its 4,945 fires, and v27 dealt 460
cards and 40 re-asks.
