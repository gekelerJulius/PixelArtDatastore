# § 14iu. The noun text is one function over the stored vector, not 5.7M caption rows: the frozen heads reproduce § 14hu's text (lexical -0.003 [-0.007, +0.000]) at 1,573 rows/s (2026-10-14)

todo/137's deliverable, minus the part that is the owner's. § 14hu left the
order on the subject as qwen3-vl 0.728, the subject head's noun plus the
z-ranked nouns 0.696, the merge the backlog gets 0.609. But the text existed
only as a list in `scratchpad/subject_head.json`: the noun head's weights
were `scratchpad/content_distill.npz` and the subject head's were never
saved at all. `probes/subject_head.py store` and `check`; no card.

## The heads, frozen

`store` refits the linear subject head exactly as `fit` did (same pool rule,
same seed) and writes it with the P(yes) noun head and its z statistics to
`STORE/nouns/v1.npz` (18.6 MB). The pool has moved since 2026-10-09 -
261,733 gated live `merged` captions outside the eval families against
269,388, of which 257,469 have a vector and a vocabulary subject - so this is
a refit, not a copy. Held-out agreement with the teacher: **top-1 0.417,
top-3 0.633** against 0.419 / 0.633.

## Is it the text that was judged?

The judge needs the card and was not re-run. Instead the stored heads' text
is compared with the judged run's own strings on the same 997 eval rows,
which are outside both fits:

| | |
|---|---|
| same subject word | 933 of 997, 0.936 [0.919, 0.950] |
| words shared, of 12 | mean 11.82 |
| lexical hit on the hand-written subject | 0.858 against 0.861 |
| paired difference | **-0.003 [-0.007, +0.000]** |

The bound is 0.007, a twelfth of the +0.087 the text is worth over the merge
the backlog gets and a fifth of the 0.035 the judge resolves on this set. The
6.4% of rows whose first word moved are the refit's; they are not a loss the
lexical score can see. What is *not* shown is the judged rate itself on the
refit, so 0.696 is quoted for this head by that bound and not by a re-judge.

## Not stored as a caption

todo/139 called this "the noun text as a stored caption". It is not one:

* `attrs.build_prompt` takes every `captions` row that is not `merged`, a
  label or a skipped model, so a `nouns` row would be handed to the merge as
  a captioner on every row `attrs` has not reached.
* every writer of a caption clears `aligned_at`, so 5.7M new rows are 5.7M
  rows back in `align`'s pending set.
* the text is a function of a vector the reader fetches anyway, and a refit
  of either head would otherwise be a corpus rewrite.

`nouns.captions(db, ids)` returns `{id: (source, text)}` in § 14hu's order:
`qwen3-vl` where it is stored, else the noun text, else `merged` (reached
only by a row with no vector).

## Rate

50,000 gated live rows (`id % 100 = 37`), pipeline running, 12 E-cores:
**31.8 s, 1,573 rows/s**; 7,473 from `qwen3-vl`, 42,527 from the vector, 0
from `merged`, 0 with nothing. The two matmuls and the sort are 11,242 rows/s
alone (3.8 s of the 31.8), so the rest is Postgres handing over halfvecs and
captions. The live corpus (5.75M) is **61 minutes** if a set is ever
materialised with its text, and a training page of 1,024 rows is 0.65 s. No
card either way.

## What is left

* **Whether a scene row's paragraph is still `merged`** - the owner's
  `/ab?deck=caption`. `captions` returns one text per row; the scene model's
  50% "full" length reads whatever that deck decides.
* **Whether the generator is served by a word and eleven nouns** where the
  design had `merged`'s first sentence: build step 3's ablation (§ 14ht).
* The z statistics and the subject head are frozen on today's pool. Nothing
  re-fits them; a refit is `store` (7 minutes of idle cores) and a new file
  name.
