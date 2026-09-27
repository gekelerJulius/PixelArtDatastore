## 46. Push the train tier to its ceiling (parked at v36)

* **Status quo** — the LightGBM head is in the round loop (§ 14cv, § 14cw), and
  v31's reject tier is retired: 516,479 rows, 40/40 re-read bad (§ 14dc). The
  loop is parked at v36 on the owner's call (2026-09-14). Of 663,428 scored:
  - train tier 578,456 (87.2%);
  - middle 84,634;
  - an uncertified 338-image reject tier.

  The curve's ceiling is 591,628, so this entry can still add at most 13,172
  images, 2.0% of the population. `REJECT_SEARCH` is off: past ~480k, 10-22% of
  band cards were real keepers on a second look, above the crossfire the owner
  accepts.
* **Improvement** — the tier up to the ceiling, still confirmed. Yardstick per
  round: the train tier's move while `train_confirmed` holds, and `:tband`
  answers against 2%. Loose ends that ride along:
  - `_train_share` pools unweighted: 1.41% against 1.60% weighted at 578k
    (`probes/suspects_train_weighted.py`). Weight it if that gap nears the 3% ub.
  - v34's 5 reject-band keeps have not been asked again.
  - 5 wrongly retired `rejectlike` keeps have no recoverable path.
* **Code ready** — yes: `pad suspects --round`, dealt when `/label?q=suspects`
  empties. v36's deck is dealt and unanswered (510 cards, plus 40 re-asks), so
  resuming means answering it.
* **Time** — labelling only, about two rounds (~1,100 cards). No card.

**Closed 2026-09-25, superseded rather than ruled out.** The ceiling was 2%
of a 663,428-image population of which 295,033 live rows survive; the
medium gate (1.79M) and the v4 reject gate (3.25M) replaced the suspects
loop as the corpus's filter, and the taste head (§ 14em) is what selects
for quality now. v36's deck of 510 cards was never answered. Reopen only if
entry 50's listing is taken up as the training set and its 2% matters.
