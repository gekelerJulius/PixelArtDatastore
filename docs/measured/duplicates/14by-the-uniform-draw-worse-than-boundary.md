# § 14by. The uniform draw is worse than the boundary, not flatter: a third of the retirements are not copies (2026-09-10)


Entry 16's yardstick, off 113 hand cards drawn by `/pairs?draw=uniform` — one
row per retired *image*, in a fixed permutation of `rejects.rowid`, over all
417,268 automatic retirements rather than the ones sitting on the veto.

| draw | n | not a copy | not a duplicate at all |
|---|---|---|---|
| uniform (the pass) | 113 | **0.327** [0.242, 0.422] | **0.159** [0.097, 0.240] |
| boundary (§ 14bk) | 92 | 0.152 [0.086, 0.242] | 0.109 [0.053, 0.191] |

The entry expected the uniform rate to come in flat or lower — the boundary is
where a threshold is weakest by construction. It is **twice** the boundary rate
on "not a copy", and the intervals only touch (uniform lower bound 0.242,
boundary upper bound 0.242). So the veto's misses are not a boundary effect,
and § 14bk's 12% was an *under*-statement of the pass rather than an
over-statement of it. Counts behind the uniform row: 76 `copy`, 19 `recolour`,
14 `different`, 4 `frame`.

**`rejects.relation` — what `variants.audit` proved about each retirement — is
the axis that sorts them.** The same 113 cards, split by it:

| `relation` | rows in corpus | cards | not a duplicate at all |
|---|---|---|---|
| `copy` | 126,830 | 44 | **0.000**, 44 of 44 copies |
| `moved …` (no exact answer) | 189,794 | 62 | 0.226 [0.129, 0.348] |
| `different canvas` | 12,930 | 7 | 0.571 [0.184, 0.901] |
| NULL (keeper itself retired) | 87,714 | 0 | unauditable |

The proved half of the audit is exactly right and the unprovable half is where
everything went wrong. `agreement()` says the same from the other side: 99 of
99 `copy` and 38 of 38 `recolour` cards agree with `variants.relation()` (lower
bounds 0.963 and 0.907, both still short of `dupes.BAR`), and the only
off-diagonal on a proved class is one `recolour-merged` card answered `copy` -
which the code has proved is impossible, so it is a slip of the mouse, not a
bug.
