# § 13d. Entry 17 has five rows to work with, and `REP_ORDER` is why (2026-09-03)


Entry 17 asks whether a non-representative family member needs a `merged`
caption of its own, and proposed to answer it by scoring, on the hand-labelled
set, a member's inherited-facet conditioning string against its own merged one.
Counted before building any of it:

| | rows |
|---|---|
| non-representative members with their own `merged` caption, corpus-wide | **5** |
| `opus`-labelled rows in any family at all | 102 |
| ...of which non-representative | 5 |

**This is not a sampling accident, it is `REP_ORDER` working.** Its first term
is `(style IS NOT NULL) DESC` - a member `attrs` has already answered is
elected representative, because electing anyone else discards 8.4s and then
pays it again for the same facets. So a member can only hold a merged caption
when *two* rows of one family were answered before the family existed, which is
the 5. The experiment's own control was designed out by the mechanism it is
testing.

The 102 is the second half of it: the `opus` set was drawn before entry 16, and
before the restore, from a corpus whose recolours `dupes --apply` had already
retired - so 88% of the ruler is on rows with no family. Even manufacturing the
missing arm by spending 8.4s a row, the paired comparison ceilings at ~100 rows
and a CI near +/-0.10, against a difference entry 12b measures at +/-0.045.

So entry 17 is **not "an afternoon, no card"**, which is what it claimed. It is
blocked on the same instrument as everything else (entry 14), and the cheap
thing that unblocks it is a `/label` queue restricted to family members, so
that the labels a person is writing anyway land where this question can read
them. The restore of 88,665 recolours raises the natural rate at which the
existing queue draws a member - 34% of the corpus is now in a family - but it
does nothing for the 866 labels already written.
