# § 14bh. The two labelling queues were quoting point estimates as results, and one of them could not score a class it emits (2026-09-08)


Entries 14, 16 and 30 are all "a person labels things", so the thing that
decides their cost is not the deck, it is the readout that says when to stop.
Both readouts were wrong, in the same direction, and neither was a hard bug.
Nothing on disk changed; this is a correction to what was being *reported* off
rows that were already there.

**Entry 16's yardstick, read for the first time.** 108 pairs judged in `/pairs`
(the entry was written at 11), against `variants.relation()`:

| the test said | copy | recolour | frame | different | agrees | at worst | cards left |
|---|---|---|---|---|---|---|---|
| `copy` | 32 | | | | 1.000 | **0.891** | 151 |
| `recolour` | | 20 | | | 1.000 | **0.832** | 163 |
| `recolour-merged` | | 3 | | | 1.000 | **0.292** | 180 |
| `undecided` | 21 | 13 | 11 | 8 | – | – | – |

**The classifier has not been wrong once in 55 proved judgements**, and that is
also why the entry is still open: 32 of 32 is a point estimate of 1.000 and an
exact lower bound of 0.891, against a bar of 0.98. On a clean run the bound is
`0.025 ** (1/n)` and nothing else, so 0.98 is **183 cards** — arithmetic, not
luck, and not a thing that gets there faster by being right more often. `/pairs`
now prints the bound and the remaining count above the deck rather than leaving
a binomial to be done in the reviewer's head.

**A perfect run is the case where a bare point estimate misleads most, and it is
the case a labelling queue spends most of its life in.** This is the same rule
CLAUDE.md states for a null result, in the other direction: a difference of zero
and a precision of one are both unreadable without a bound, and both had been
sitting on a page for weeks looking like answers.

**`agreement()` could not score a class `relation()` emits.** Each `auto` value
was scored against its own name — `cells.get((a, a))`. `relation()` returns
`recolour-merged` when the colour map is a function but not injective, i.e. a
recolour that merged two shades. There is no such button in `/pairs`, and there
should not be: what that answer *claims to a reviewer* is "recolour". So the
class could never be right, its three correct answers were reported as an
unscored row, and the corpus's `recolour` denominator was 20 when it was 23.
Fixed with a `CLAIM` map from what the classifier answers to what it is
claiming. `"different canvas"` maps to nothing on purpose: `relation()` says in
as many words that it may still be a rescaled copy, so it is a non-claim and is
counted without being scored, like `undecided`.

**`bench.verdicts` was quoting a Wald half-width, which is identically zero at 0
and at 1.** `1.96 * sqrt(p(1-p)/n)` at p=0 is 0.000 whatever n is, so
`qwen3-vl-noun` — which has gone **0 for 3** — printed `0.000 ± 0.000` in
`/label`'s tally and sorted as the best-measured captioner on the page. On the
exact interval it is ±0.354. Every row moved:

| model | n | was (Wald) | is (exact) | verdicts to ±0.022 |
|---|---|---|---|---|
| florence2 | 60 | 0.900 ± 0.076 | 0.900 ± 0.084 | +810 |
| merged | 52 | 0.904 ± 0.080 | 0.904 ± 0.089 | +803 |
| wd-tagger | 54 | 0.852 ± 0.095 | 0.852 ± 0.103 | +1119 |
| qwen3-vl | 51 | 0.843 ± 0.100 | 0.843 ± 0.108 | +1174 |
| joycaption | 51 | 0.824 ± 0.105 | 0.824 ± 0.112 | +1280 |
| title | 44 | 0.727 ± 0.132 | 0.727 ± 0.139 | +1717 |
| qwen3-vl-noun | 3 | 0.000 ± **0.000** | 0.000 ± **0.354** | +773 |

**And that table is the real reading of entry 14, which the entry did not have.**
The headline count is 1,805 verdicts over 415 images, up from the 784/116 the
entry was written on — but `bench.verdicts` excludes `is_pixel_art`, `tag:%` and
`dupe:%` by name, and almost all the growth was tags. **The caption ruler is
~50 rows per model**, so the widths are ±0.084 to ±0.139 and **no two captioner
arms in this table are separable**. `n` is per model and does not pool, so
±0.022 is ~800 more verdicts on the best-placed arm and ~1,200 on the worst.
That is a materially larger bill than "1,200 more labels" and it is a different
bill from the `gt-opus` half (866 subjects), which is unchanged. The count is
now printed beside each row, so the entry's cost is on the page it is worked
from.

**What this does not touch.** § 14bg's finding that `pair_verdicts` cannot be a
*vector* instrument — 108 pairs, 3 with both sides live (*that count is
wrong; see § 14bj*) — is about scoring
embeddings, and does not reach entry 16: the confusion matrix is computed from
the files by `variants.relation()`, and `pair_queue` reconstructs the retired
half from `rejects`, whose files are still on disk. The 498 unjudged pairs in
the deck are all scoreable this way.
