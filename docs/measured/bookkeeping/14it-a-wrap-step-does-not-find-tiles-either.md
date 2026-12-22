# § 14it. A wrap step does not find tiles either: at most 5 of 48 flagged (2026-10-13)

TODO entry 57, the kill-gate for the second pass § 14is left open. Not booked.

**The score.** § 14is said why `seam` fails: it tests whether the last line
*equals* the first, and a tile's last line is the first's *neighbour*. So
`wrap` (`probes/geom_tiles.py`) is the share of pixels that change across the
wrap over the mean share that changes between two adjacent lines inside the
image, the worse of the two axes; 1 means the wrap is an ordinary step. Exact
colour inequality on the native grid, no tolerance.

**The sample.** 5,962 opaque gated live rows (`image_id % 450 = 7`), read at
220 rows/s on cores 8-19 beside the pipeline - the whole array, where `seam`
read four lines, so the 2.7M opaque rows would be ~3.4 h and not 1h53m.

| rule | flagged | share of opaque |
|---|---|---|
| `wrap <= 1` | 462 | 7.75% [7.08%, 8.46%] |
| `wrap <= 1`, border >= 0.1 | 73 | 1.22% [0.96%, 1.54%] |
| `wrap <= 1`, border >= 0.25 | 36 | 0.60% [0.42%, 0.83%] |
| `wrap` in (1, 1.5], border >= 0.5 | 175 | 2.94% [2.52%, 3.40%] |

**`wrap <= 1` alone is a sprite on a ground.** A background that is one colour
but for a stray pixel wraps for free, and that is most of the 462. So `border`:
the share of the four edge lines that is not their commonest colour.

**With the border rule it is still not a tile flag.** 48 of the 73 by
`md5(id)`, each drawn 2x2 so a seam shows as a line: **2 repeat cleanly and 3
more are arguable; at most 5 of 48 = 0.104 [0.035, 0.227]**. The rest are
scenes whose sky or floor is a flat band (one axis wraps, and the other has a
band on both edges), framed cards, screenshots and sprite sheets on a grid.
The busier set - `wrap` in (1, 1.5], border >= 0.5 - is 0 of 48 [0, 0.074]:
full illustrations, where every line changes most of its pixels and the wrap
is no worse. One eyeball, no cards, as in § 14is; the bound is on that
reading. A flag that is a tenth tiles at 1.2% of the opaque rows is at most
~3,400 tiles in 33,000 flagged, and the owner's 300 cards would be spent grading
scenes. What separates a tile from a scene with flat bands is whether the
content *continues*, which no comparison of line statistics sees.

**The titles are not labels for this.** 208 opaque gated rows have "seamless"
or "tileable" in their title or description. 131 of them are one opengameart
pack, "Cute Sprites Pack 1" - bears and clocks on a ground - because a pack's
text is not per-image (§ 2c, § 14m), and the reddit rows are posts *about*
tiles. Any AUC against that set measures one pack's background (the label rule in
CLAUDE.md), so none is quoted. Stored `seam = 0` holds 5 of the 131.

**`flat` against the owner's cards that exist.** The `bg` deck asks scene or
canvas, `fg` whether there is a main subject:

| border | `bg` said scene | `fg` said no subject |
|---|---|---|
| `flat` | 0 / 14 [0.000, 0.232] | 3 / 28 = 0.107 [0.023, 0.282] |
| opaque, `seam > 0` | 15 / 39 = 0.385 [0.234, 0.554] | 15 / 123 = 0.122 [0.070, 0.193] |

So on the cards `flat` is not a scene, in line with `scene_p` (0.098, § 14is),
at an upper bound of 0.232 - 14 cards, enough to say the flag is not wrong and
not enough to key a background removal on it. It says nothing about whether a
subject is there: 0.107 against 0.122.

Entry 57 is closed on this. `seam`, `tile_unit`, `bbox`, `fill` and `edge`
stay as written; no tile flag is stored and no deck is dealt.

Scripts: `probes/geom_tiles.py OUT_DIR` (the tables, both sheets);
`tests/test_probe_geom_tiles.py` (2, offline).
