## 58. Known-palette match (low priority, likely a small population)

* **Status quo** - `true_palette` is stored and never compared to anything.
* **Improvement** - tag an image with the published palette it uses
  (PICO-8, NES, Game Boy, DB16/DB32, Endesga-32, AAP-64, ... from Lospec's
  list), as a filter and a colour label the captions never state. The
  owner's prior is that palettes here are individual, so the entry is its
  kill-gate: on 5,000 uniform rows, the share with >= 90% of their colours
  inside one known palette, with tolerance for JPEG damage. Under ~2%, it
  closes.
* **Code ready** - no; a numpy pass over a stored column, plus the palette
  list as a data file.
* **Time** - ~2h, no card.

**Closed 2026-10-13.** Gate cleared at 3.05% (§ 14hm); the corpus pass is run
and the tag is on 152,590 of 5,732,745 gated rows, 2.66% (§ 14ir). `pad
palette` again covers arrivals: it is a pass, not a stage.
