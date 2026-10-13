## 57. Tile and sprite geometry in the `pixels` stage (low priority)

* **Status quo** - no column says whether an image tiles, what its tile unit
  is, or where the subject sits. Captions almost never say "seamless".
* **Improvement** - four facts from the decode `pixels` already does
  (§ 14dd):
  - a seamless score (opposite edges compared across the wrap);
  - the tile unit (8/16/32/64 from `native_w`/`native_h`);
  - the subject's bounding box;
  - the share of the canvas it fills, from alpha.
  Yardstick: a person checks 300 images flagged seamless for precision, and
  the stage's rate is measured before and after on the same 400 rows
  (probes/pixels_decode.py).
* **Code ready** - yes for what exists: `pad/geom.py`, `pad geom` and
  `pad geom --edges`. No for a tile test (see Left).
* **Time** - ~half a day for a `seam` that finds tiles, then a ~2h CPU pass.

**2026-10-13 (§ 14is).** The pass is run: every live row has the four columns
(4,864,419 backfilled in 1h53m, 8 unreadable). `seam = 0` turned out to be a
flat border, not a tile: 97.0% of the 705,228 opaque seam-0 rows have a
one-colour edge. That is now the `edge` fact (`flat` | `wraps`, source `geom`).
`flat` is a working solid-ground flag on 11.9% of the gated corpus. `wraps` is
frames and sprite sheets on a 48-file contact sheet, so the 300
flagged-seamless cards were not dealt. `bbox`/`fill` restate `bg:subject`
(r 0.9936).

**Left:**
- a `seam` that finds tiles: the step across the wrap against the steps
  inside the image (edge *equality* is what a frame has), a ~2h re-pass, and
  only then the owner's 300 cards, which also need a `/label` deck;
- `flat` read against the owner's `fg` / `bg` cards before anything keys a
  background removal on it;
- `bg:subject`'s `alpha` source could read the columns instead of its own
  pass - not costed.

**Closed 2026-10-13 (§ 14it).** The tile `seam` was gated on 5,962 opaque rows
before its pass: the step across the wrap against the steps inside flags
sprites on a ground, and with a busy-border rule at most 5 of 48 flagged files
are tiles, 0.104 [0.035, 0.227] by one eyeball. Not booked, no deck dealt.
`flat` against the owner's existing cards: `bg` said scene on 0 of 14
[0, 0.232] against 15 of 39 at `seam > 0`. `bg:subject` reading the columns
was never costed and nothing asks for it.
