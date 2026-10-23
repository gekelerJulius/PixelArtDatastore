# 76. Make the medium gate a standing rule, not the one fire it has been

* **Status quo** - it fired once, at **0.5, not the 0.15 this entry charged**:
  2,982 answered `:gate` cards put the whole 0.05-0.5 range at 288,572 pixel
  art lost on the 95% upper bound, **4.52% of the corpus's against a 5%
  budget**, and `pad medium --retire-gate --gate-cut 0.5 --apply` retired
  **1,788,820** rows on 2026-09-22 (docs/measured/bookkeeping.md § 14ej).
  `medium.RETIRE` is 0.5. Live is 5,929,115. What has *not* happened is the
  two things that turn one authorised fire into a rule that may reject without
  asking.
* **Improvement** - the gate runs per round on its own. Yardstick: unchanged,
  `gate_loss`'s banded upper bound under `LOSS` on **fresh** cards, and the cut
  is the highest `EDGES` boundary that still clears.
* **Then, in order**:
  - **200 fresh `:random` cards.** `_pixpop` is the denominator every loss
    share is quoted against and it was dealt before `borderline` was an answer,
    so it counts borderline as pixel art. Every share ever quoted here, the
    4.52% included, is therefore an understatement of the loss and nobody knows
    by how much. This is the one step that could retroactively move the verdict.
  - **A second fresh `:gate` cohort**, scored against the same bar, before the
    gate stands per round - entry 43's requirement of any rule that rejects
    without asking. One cohort is a measurement; two is a rule.
* **Code ready** - **yes, all of it**: `gate_loss`, `retire_gate`, `_pixpop`,
  `deal_gate(cut=, floor=)`, `dupes.high`, the `:gate` stratum,
  `/label?q=medium` and the three-arm test in `tests/test_medium.py`.
* **Time** - two labelling sessions, then minutes of CPU. No card.

**Dealt 2026-09-25:** 200 fresh `v4:random` cards (`pad medium --random-deck
200`), and the second `:gate` cohort, 40 per EDGES band over 0.05-0.5 (360,
`floor` set in the value, told apart from cohort one by that and the date).
Both are in `/label?q=medium`, shuffled together; the gate half is also `/label?q=gate`.
`_pixpop` still reads every `:random` card: restricting it to the fresh ones
is the step after they are answered.

**2026-09-27** - the 200 `:random` cards are the first of entry 99's
`medium:random` target, so they arrive through the default queue rather than a
url.

**2026-09-29** - the second `:gate` cohort is answered and **fails at 0.5**
(ub share 0.0532 > 0.05) and clears at 0.45 (0.0475), where cohort one read
0.0233 (§ 14fo, `probes/gate_cohorts.py`). The gap is pixilart, at 6.2% pixel
art in cohort one and 29.3% in cohort two. Either the arrivals differ or the
owner's standard moved. Dealt to tell which: 100 blind re-asks of cohort one's
pixilart gate cards (`gate1:pixilart`, front of `/label?q=again`). **Left**:
those 100 cards and the 200 `:random` ones. Then, if the standard moved, a
restore pass over the fire's pixilart retirements; if the arrivals moved, a
standing rule at 0.45. Nothing is armed until then.

**2026-09-29, owner** - most of cohort two's cards were hard calls: digital
drawings that are pixelated, sitting at the edge between borderline and pixel
art. Only a few were clearly pixel art. **Losing those, or anything like them,
to the gate is fine.** So cohort two's 29% pixilart "pixel art" overstates the
loss the budget is meant to cap, which is clear pixel art. That reading favours
arrivals over a drifting standard, and it keeps 0.5 acceptable in substance
even though the share formally reads 0.0532. The `gate1:pixilart` re-ask deck
is worth less now. The open question is whether `gate_loss` should count only
clear pixel art. The card has no such answer, so that would take a fourth
answer or reading "pixel art" on a gate card as clear only.

**2026-09-29, owner's answer** - the `gate1:pixilart` re-asks are skipped:
their 100 cards are now `withdrawn:reask:medium`, kept rather than deleted, and
out of `/label?q=again`. The card has a fourth answer, **true pixel art** (key
`t`), which reads as `pixel art` everywhere except `gate_loss`. From
`medium.TRUE_SINCE` (12:45 UTC today), a plain "pixel art" on a gate card no
longer counts as loss; answers given before then still count, so the bound
stays an upper one (`medium.lost_art`). `gate_loss` is unchanged today:
0.0256 at 0.5 and 0.0221 at 0.45, both cohorts pooled. **Left**: the 200
`:random` cards, under the new vocabulary. The gate can then be read with a
TRUE-only loss on fresh gate cards. Re-answering cohort two with the new
button would settle 0.5 sooner.

**2026-10-22** - the band refilled behind the fire: 399,984 live rows with no
human medium sit at 0.05-0.5, **311,218 of them arrivals since 2026-09-22**
(8.8% of that cohort against 3.8% of the older one). `gate_loss` on the 3,342
answered gate cards reads 19,539 lost of 3,991,192, **0.49% against `LOSS`
5%**, but those cards were dealt before most of the arrivals existed
(docs/measured/bookkeeping.md § 14ka). Dealt: 200 fresh `:gate` cards (154
arrivals) at `QUEUE` priority 210, the top of the default `/label`. **Next**:
once they are answered, `gate_loss` on them, a dry `pad medium --retire-gate`
shown to the owner, `--apply` on their word; then `gate` back to 150.

**2026-10-22, done** - the 200 fresh cards were 209 answered: 112 borderline
(owner: digital-brush drawings, line art drawn at high resolution and filled,
the pixels visible but not placed), 79 not pixel art, 16 pixel art, **2 true
pixel art, 0.010 [0.001, 0.034]**. `gate_loss` over all 3,551 answered gate
cards, scaled per band: 18,389 lost at the 95% upper bound of 3,997,604, **0.46%
against `LOSS` 5%**; every band under 0.1 had 0 of 1,135. Applied on the
owner's word: **417,310 retired** at 0.5 (`medium:v3:gate p<0.5, 0.5% of pixel
art at 95% ub`), 525 kept by a person's yes. Of the JPEGs whose grid
`clean._detect` is about to fix (pixels-and-sheets § 14jz), 1 of 3,830 that
gain a grid sat under 0.5, so the fire did not wait on the redo.

The standing rule: `run-all.sh`'s **`pad-gate`**, daily, deals 20 `:gate`
cards from what it is about to retire, then `pad medium --retire-gate
--apply`, which recomputes the bound and refuses over `LOSS`. A carded row
stays live until answered (the deck serves live rows only), and a row
`retire_gate` has retired carries a `medium:gate_retired` fact, so `pad
restore` stays the undo instead of lasting a day. `gate` is back at 150.

Not done, and not what the verdict rests on: 537 `v4:random` cards are
unanswered, so `_pixpop` still reads 115 older ones. It would take the corpus
holding a tenth of the pixel art it is estimated to before 0.46% reached 5%.
