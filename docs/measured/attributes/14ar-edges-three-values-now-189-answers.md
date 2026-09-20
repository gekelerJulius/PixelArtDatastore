# § 14ar. `edges` is three values now, and 189 answers went back in the deck (2026-09-07)


§ 14ap's finding - `iso` as a share of the blend scores **0.311 [0.204, 0.428]**,
below chance, against the `edges` labels - says the two-value question was
answered as two different questions. The v3 card asks about the boundary and
gives the interior its own answer:

| answer | at a colour boundary | inside a region |
|---|---|---|
| `anti-aliased` | 1-2 in-between tones on the boundary | anything |
| `soft shading only` | a clean 1-pixel step | a long run of tones - gradient, blur |
| `hard pixels` | clean step | flat, or banded in deliberate steps |

Checking the boundary first and only falling through to the interior is what
makes the three exclusive, and the 5x long-press loupe already on the card is
the instrument: count how far the in-between tones run. That count is exactly
what `iso` and `ramp` measure, so the eye and the detector are on the same
quantity.

**The 116 `anti-aliased` answers cannot be re-derived and were parked**, with
the 73 `unclear`, in `edges@v2` (189 rows; nothing is deleted). The reason is a
count, not a preference:

| the 116 `anti-aliased` | rows |
|---|---|
| ramp-only (shading, no edge blend) | 19 |
| iso-only (edge blend, no shading) | 10 |
| **both present** | **71** |
| faint, neither | 16 |

61% contain both phenomena, so no rule recovers which one the labeller meant.
The 54 `hard pixels` are **kept**: v2-hard implies v3-hard, and 47 of the 54
have neither phenomenon at all. 3 carry a ramp above 0.05 and are the known
impurity in that class.

`SCORED` still bins `edges` by `stats.aa`, which is now the *union* of the two
things the card separates. That is right for a draw and wrong for a detector:
scoring v3 means `iso` against `anti-aliased` and `ramp` against
`soft shading only`, and neither is a stored column yet. Ask that question after
the labels exist, not before - `ramp` already reads 0.921 against the mixture.
