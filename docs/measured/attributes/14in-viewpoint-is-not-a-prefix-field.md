# § 14in. Viewpoint is not a prefix field: only "flat" clears 0.85, three ways (2026-10-13)

TODO 134 asked for the generator's tag prefix to be written from stored
vectors, perspective first, a field shipping at **>= 0.85 lower bound on the
rows it claims** against the `human` answers. This is the kill-gate, asked of
the 264 human `viewpoint` answers that are not `unclear` and have a vector,
before any pass. **No value but "flat / no projection" clears the bar from any
of three heads, and a field with one value is the constant
`facets.NOT_SHIPPED` already declined.** No fact was written.

Script: `probes/prefix_viewpoint.py`, on the E-cores beside the pipeline.
Log: `logs/prefix-viewpoint.log`.

## Method

* **The key**: flat 149, side view 48, perspective 35, three-quarter 20,
  top-down 12 (isometric has 4 and is under `_fit`'s floor of 5). Read in
  every state: a label outlives its image's retirement.
* **Three heads on `emb_image`**, each `facets._fit`'s recipe (scaled
  logistic, C on inner folds, folds by variant family):
  * `full` - the 1152-d vector, out of fold on the human answers;
  * `base` - the same on the 70 stored perspective directions of § 14ff;
  * `attrs` - trained on 1,833 of `attrs`' `perspective` facets outside the
    key (a model's labels, 7x the human ones), scored on the key.
* **The read is per claimed value, confident first**: the largest prefix of a
  value's claims (at least 20) whose Clopper-Pearson lower bound is >= 0.85.
  Every prefix is tried, so a pass is optimistic by the number of looks.
* **Lenient scoring** (`facets.ALIKE`: flat = side view, three-quarter =
  isometric), which is the kinder reading for every arm.
* **The non-circular subset** is the 110 key rows with no `attrs` facet:
  § 14ff's directions were fit on `attrs` labels, and the other 154 key
  images carry one.

## Result

| head | strict | lenient | majority | values clearing 0.85 |
|---|---|---|---|---|
| full | 0.648 | 0.780 | 0.564 | flat, on 120 of its 190 claims |
| base (70-d) | 0.644 | 0.788 | 0.564 | flat, on 123 of 196 |
| attrs' labels | 0.534 | 0.701 | 0.564 | flat, on 28 of 194 |

On the non-circular 110 rows: full clears on nothing (flat 0.803 [0.691,
0.888]), base on 36 flat claims, attrs on nothing.

Per claimed value, `full`, all key rows:

| claims | rows | lenient precision |
|---|---|---|
| flat / no projection | 190 | 0.847 [0.788, 0.895] |
| side view | 29 | 0.655 [0.457, 0.821] |
| perspective | 31 | 0.548 [0.360, 0.727] |
| three-quarter | 11 | 0.636 [0.308, 0.891] |
| top-down | 3 | 0.667 [0.094, 0.992] |

* **Side view and perspective are ruled out, not unresolved**: their upper
  bounds, 0.821 and 0.727, are under the bar the *lower* bound has to reach.
* **Three-quarter and top-down are unresolved**: 11 and 3 claims, intervals
  that span the bar. The probe is blind there, and they are 0.025 and 0.012
  of what the corpus would be told, so they would not make a field either.
* **The stored basis buys nothing**: 0.644 strict against 0.648. Seventy
  directions that carry perspective for `attrs`' labels (§ 14ff) do not carry
  the card's.
* **`attrs`' labels are a worse teacher than 264 human ones**: 0.534 strict,
  under the 0.564 majority, and its three-quarter claims are 0.235 [0.068,
  0.499]. `attrs`' "front-facing" is half its rows and is not a value the
  card has.
* **The corpus would be told one thing**: on 23,056 gated live rows the
  `full` head answers flat 0.736, side view 0.182, perspective 0.045,
  three-quarter 0.025, top-down 0.012. With only flat claimable, the column
  is a constant on the rows it states.
* **The rate was never the obstacle**: 243,033-378,693 rows/s scored (two
  runs, CPU), so 5.75M live rows are 15-24 s of scoring after the vectors are
  loaded.

## What it means

* **`viewpoint` stays in `NOT_SHIPPED`**, now on 264 answers and three heads
  where § 14ak had 238 and one.
* **More labels at the measured slope do not reach the bar**: strict
  agreement went .607 -> .665 over 4x the labels (§ 14ez), and `full` is
  0.648 strict here. That is an extrapolation, not a measurement, but it
  prices 0.85 far past the deck's 2,439 target.
* **The prefix has no perspective field.** The captioners are asked for the
  viewing perspective in the prose (`caption.PROMPT`), so the generator gets
  it where it applies; `docs/generation/conditioning-text.md` says so.
