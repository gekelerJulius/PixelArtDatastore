## 14em. The taste head's `>=4` precision is mostly the deck, and the deck is still the answer

`probes/pref_anneal.py`, out-of-fold weighted ridge - the model
`pad/pref.py` deploys - over the 2,190 `pref` cards answered by 2026-09-22.
§ 14el's deck grew from 1,632 to 2,190 because `/label?q=prefhi` started
dealing the head's own top-ranked pending images (4s 98 -> 405, 5s 17 -> 244),
which is also why a pooled number cannot be read.

**Pooled, the `>=3.5` cut is 93.3% precise. It is measuring the deck.**
Splitting on the one `pref.score` pass that created the ranking:

| subset | n | 4\|5 base | `>=3.5` precision | recall | top decile 4\|5 |
|---|---|---|---|---|---|
| pre-`prefhi` (gate, random, medium decks) | 1,758 | 0.129 | **0.658** | 0.212 | **0.537** |
| `prefhi`-selected | 432 | **0.979** | 0.979 | 1.000 | 1.000 |
| pooled | 2,190 | 0.296 | 0.933 | 0.726 | 1.000 |

The first row is the honest out-of-fold number: **0.658 precision** at the
rounding cut, and a top decile **4.2x** its base rate (0.537 against 0.129) -
in line with § 14ek's 3.8x on a differently-shaped deck, and *not* the pooled
0.933. Any future split of this deck has the same hazard, so the mask belongs
in the probe and not in a one-off script.

**The second row is the number that decides an anneal set, and it is not
out-of-fold anything.** Those 432 images were ranked by the deployed head
*before* a person scored them, drawn off the top of a 689,529-row pending
corpus - a prospective test, not a cross-validation. **423 of 432 were truly
a 4 or a 5**, 7.6x the 12.9% base rate the unbiased decks measure. A
selection criterion is judged on what its selections turn out to be, and this
one was asked that question against the real corpus and answered 97.9%.

**Reading.** The head is usable as an anneal-set criterion, with set size as
the knob and not the threshold. 97.9% holds at the extreme top of the
ranking (~400 images); the 0.537-against-0.129 decile is what the ranking
looks like further down; nothing between those two points is measured, so an
anneal set in the low thousands is inside what the evidence covers and one in
the tens of thousands is an extrapolation. § 14ek's rule stands and is the
reason this works at all: take a quantile, never `round(p) >= 4`.

**What this cannot see.** The 4s and 5s the head systematically misses are
not in any deck, because nothing shows them to a person - recall on the
unbiased half is 0.212 at the `>=3.5` cut, so most of the corpus's good
images are outside anything the ranking surfaces. For retrieval that is a
recall number; for generation it is a diversity risk, since an anneal set is
a statement about what the model should become. Entry 86 carries it.

`probes/pref_anneal.py`, 2026-09-22, CPU, ~4 minutes.
