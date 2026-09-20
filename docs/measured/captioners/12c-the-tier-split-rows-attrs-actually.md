# § 12c. The tier split on the rows `attrs` actually still owes (2026-09-03)


§ 12 tiered all 694,682 images. Entry 16 has since taken the inherited family
members out of `attrs`' pending set, and entry 8's cut only ever applied to
what is left, so the number that prices the plan is the tier split *of the
pending set*. 17 seconds of CPU, `variants.not_inherited()` and
`bench.agreement` over the captions the whole corpus has:

| | rows | share | days at 7.1 calls/min |
|---|---|---|---|
| `attrs` pending (style NULL, has captions, not inherited) | 484,593 | | 47.4 |
| tier 0 - the merge is worth +0.111 here (§ 12b) | **203,639** | 42.0% | **19.9** |
| tier 1 | 161,643 | 33.4% | |
| tier 2 | 118,514 | 24.5% | |
| tier >=3 | 797 | 0.2% | |
| tier >=1 - what entry 8 drops | 280,954 | 58.0% | 27.5 |

**Run twice, and the first run is the lesson.** Taken while `pad variants` was
still in `group()`, the same query said 527,151 pending and 231,843 in tier 0.
`variants.not_inherited()` reads "no family" off `variant_id IS NULL`, so the
287,675 rows `fill()` had just signed were all still counted as their own
representative. The grouping then put 238,839 images into 29,938 families and
the pending set fell by 42,558. Anything measured off a pending set while the
stage that defines it is running is an upper bound; this one was 8.8% high.

The same caveat has a second half, in the other direction: the restore of
88,665 recolours started minutes after this count and every restored row
arrives unsigned, so it is pending for `clean`, `stats` and both embedders
again. It should *not* return to this set - `sign` gives it a signature, and
`attach()` puts it in the family whose representative already answers for it -
but that is a claim about the mechanism, and the count is 17 seconds, so re-run
it once the restore and the `sign` stage have drained rather than assuming it.

State as of the end of 2026-09-03: the restore finished (`restored 88665, still
rejected 0`, corpus 783,331), `clean` drained them, and **`sign` is 88,665
pending with the pipeline stopped**. `attrs` pending is 484,595 - unchanged bar
two rows, because `variants.not_inherited()` requires a signature, so an
unsigned row is not offered to `attrs` in the first place. The number to watch
is what it does when `sign` runs: every restored recolour that joins an
existing family as a member should leave it where it is, and every one that
does not adds a row.

**The pending set is less tier-0 than the corpus** - 42.0% against § 12's
54.9%. That difference is entry 0 arriving: a `qwen3-vl` caption is a third
opinion, and a third opinion promotes rows out of tier 0. It is the first
measurement of what that pass buys `attrs` in rows rather than in accuracy, and
it cuts the other way from the § 12 table, which asked what tier 0 is *worth*
rather than how many rows are in it.

So the chain in TODO's header resolves: 68 days as written, 47.4 with entry 16
collected, **19.9 with entry 8**, and entry 15's multiple applies to those - a
3x puts it under a week and a 5x at four days.
