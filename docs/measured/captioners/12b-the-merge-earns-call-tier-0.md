# § 12b. The merge earns its call on tier 0 and nowhere else (2026-09-03)


§ 12 measured the *best single caption*. `attrs` does not write that; it writes
the merged one. On the 806 scorable hand-labelled subjects, split by tier and
compared to the best single caption on the same rows, paired bootstrap over
images:

| rows | best single | merged | lift |
|---|---|---|---|
| tier 0 (n=541) | 0.242 | **0.353** | **+0.111 [+0.065, +0.155]** |
| tier >=1 (n=265) | 0.521 | 0.543 | +0.023 [-0.034, +0.079] |

**The merge is not paraphrasing the artist.** That was the obvious confound,
and it is the wrong way round: the lift on tier 0 is *largest* where the row has
no artist text at all — +0.202 [+0.101, +0.303] on 99 such rows, against +0.090
[+0.041, +0.140] on the 442 that have some. Reconciling two captioners that
share no word is work, and the 35B is doing it.

**So entry 8's remaining proposal was pointed at the wrong half of the corpus.**
Skipping `attrs` on the 381,068 uncorroborated rows would save 37 of its 68 days
by cutting the only rows where the call is worth anything. The rows where it is
provably a no-op are the other side of the line: **313,614 images (45.1%),
about 30 days**, where the merge adds +0.023 with a CI through zero and the
top-ranked caption could be taken verbatim. That is the cut worth designing, and
it is the opposite of the one this entry proposed for two days.

**And it is why the abstention was reverted.** Its whole case was that
committing on tier 0 states a subject that is wrong three times in four. It is
wrong *twice* in three once the merge has run — 0.353, not 0.244 — and the
abstention destroys that 0.353 by construction, on 55% of the corpus, in
exchange for not asserting the other 65%. That is a real trade and it may still
be the right one, but it is a decision about the training conditioning and not
a number: nothing here measures what a wrong subject costs a generator. The
mechanism is three lines and the numbers to re-add it are in this section.

**Facet degeneracy, measured on the way past** (1,184 faceted images, 823 of
them tier 0). Two of the four enums are escape hatches almost everywhere and
carry no information at either tier: `time_of_day` is "unclear" or "not
applicable" on **96.2%** of tier-0 rows and 95.6% of tier >=1, and `setting`
on 95.6% / 92.8%. `perspective` never escapes (0.0%) and `medium` escapes 26.9%
/ 19.1%. The lists thin out the same way — `scenery` is empty on 84.8% of tier-0
rows, `characters` on 65.9%. So "but the facets are still reliable there", the
argument for keeping the call on tier 0, rests on `medium`, `perspective` and
`style` and on nothing else; the other six fields are mostly the model
correctly declining.
