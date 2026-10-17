## 86. Cut `sprite-anneal` with the taste head, and measure what it costs in diversity

* **Status quo** - [data selection](../docs/generation/data-selection.md)
  defines `sprite-anneal` by `notpix`, `sheet = 0` and size, which are all
  "is this pixel art of one subject", none of which is "is this *good*".
  The taste head now answers that: `pad/pref.py` has written `pref_pred`
  over the whole pending corpus, and its top 432 came back **423/432 truly
  4-or-5** when a person scored them, against a 12.9% base rate (§ 14em).
  Nothing reads the column but `/label?q=prefhi`.
* **Improvement** - `sprite-anneal` gains a `pref_pred` quantile cut, so the
  anneal phase trains on what the owner rates highly rather than on what
  merely passed a medium gate. Two yardsticks, and the second is the one at
  risk: (1) a person scores 200 cards drawn uniformly from the cut set, and
  its 4|5 share beats the pre-`prefhi` deck's **12.9%** with a 95% lower
  bound above 50% - § 14em only measured the top ~400 of the ranking and a
  set in the thousands is an extrapolation off it; (2) the cut set's spread
  over `image_facets` (style, perspective, palette size, source) is compared
  to the corpus's, and no facet value present in >=1% of the corpus is
  absent from the cut. Recall on the unbiased half is **0.212**, so the head
  demonstrably misses most of the corpus's good images, and for a set that
  defines what the model should *become* a narrow set is worse than an
  impure one. If (2) fails, the fix is a stratified cut - top quantile
  within each facet cell - not a lower threshold.
* **Code ready** - partial. `pref_pred` is written and indexed as a fact;
  `probes/pref_anneal.py` is the scoring shape; `/label` can deal a deck
  from any predicate, so yardstick (1) is a deck and a session. The
  `gen_set_*` tables do not exist yet - this entry is a column in the
  `sprite-anneal` query of build-order step 1, not a pass of its own.
* **Time** - ~3h plus one labelling session of 200 cards. No card.

Deliberately *not* here: refitting the head on the enlarged deck before the
cut is taken. § 14em's 97.9% is the deployed fit's own prospective number,
and a refit invalidates it without anything yet asking for a better one.

**2026-10-17 (§ 14je)** - a model on 35 blind taste cards: exact 22/35, within one point 26/26, a point low at 4-5. A pre-screen at most; the scores stay the owner's.

**2026-10-17 (§ 14jf)** - no model scores are needed. The head is already MAE 0.576 held out, and a model read singly is about as close (0.43-0.62). Yardstick 1 checks the head against the owner, so it stays the owner's 200 cards.
