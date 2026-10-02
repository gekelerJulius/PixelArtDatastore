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
* **Code ready** - no. `pixels.COLS` is the slot. New `stats` columns mean
  an Alembic revision, and a wider pending predicate re-pends all 5.03M live rows:
  ~31h of CPU at the rate measured on 689k (4.2h); re-measure it first.
* **Time** - ~half a day, then the CPU pass.
