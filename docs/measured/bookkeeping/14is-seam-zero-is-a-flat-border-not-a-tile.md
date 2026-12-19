# § 14is. `seam = 0` is a flat border, not a tile: 97.0% of the opaque ones (2026-10-13)

TODO entry 57. The four columns are on every live row, and the first read of
them says `seam` does not measure what the entry wanted it for.

**The pass.** `pad geom` filled 4,864,419 `image_stats` rows that `measure`
had stamped before the columns existed (§ 14hl wired them for arrivals only):
1h53m on cores 8-19 beside a running pipeline, **720 rows/s**, 8 files
unreadable and left NULL. It decodes and runs `geom.of` and nothing else. A
wider `pg.PENDING["measure"]` would have re-run the whole stage at 37.6 ms/img
for 0.26 ms of geometry, and recomputed `snow` on the rows where it is NULL,
which `pixels.run` hands to `snow.retire`. No row was retired or re-pended.
The rate is the files, not the query: reddit's early ids average 1.2 Mpx and
ran at ~300 rows/s, pixilart's carried it to 720.

**What the columns hold** (`probes/geom_read.py`, all 5,735,743 gated live
rows, so these are counts):

| | rows | share |
|---|---|---|
| `seam = 0` | 2,074,906 | 36.2% |
| opaque (`fill = 1`) | 2,721,019 | 47.4% |
| `tile_unit` not NULL | 1,868,110 | 32.6% |
| opaque and `seam = 0` | 705,228 | 25.9% of opaque |

**`seam = 0` is a border that matches itself.** On a transparent file it is
the empty margin. On an opaque one it was 95.6% [94.4%, 96.6%] one-colour
edges in a 1,500-file sample, so the border's colour count became a fact:
`edge` (source `geom`), `flat` or `wraps`, written by `pad geom --edges` on
every opaque seam-0 row - 701,700 rows in 14 minutes, 828 rows/s, none
unreadable. Of the 705,228 gated: **684,030 flat = 97.0% [96.95%, 97.03%]**,
21,198 wraps (3.0%). pixilart is 2.6% wraps, pixeljoint 4.9%, reddit:RPGMaker
6.9%.

**`flat` is a solid-ground flag, and it is the half that works.** It is exact
by construction, and it is 11.9% of the gated corpus that alpha says nothing
about. Among opaque rows, `scene_p >= 0.5` on:

| border | rows | `scene_p >= 0.5` |
|---|---|---|
| `flat` | 684,030 | 0.098 [0.097, 0.098] |
| `wraps` | 21,198 | 0.191 [0.185, 0.196] |
| `seam` in (0, 0.05) | 551,788 | 0.267 [0.266, 0.269] |
| `seam >= 0.05` | 1,464,003 | 0.572 [0.571, 0.573] |

That is agreement with the scene head, not with a person: nobody's `fg` or
`bg` cards have been read against it.

**`wraps` is not a tile flag.** A contact sheet of 48 `wraps` files drawn by
`md5(id)` from the first 212: about ten repeat at all and those read as sprite
sheets; the rest are framed UI panels, pictures with a symmetric frame, and
banded grounds. Not a rate - one eyeball, no cards - but enough that the
entry's 300 flagged-seamless cards are not worth dealing on this score. The
reason is in the definition: `seam` asks whether the last row *equals* the
first, which is what a frame does. A tile's last row is the *neighbour* of its
first, so the test that would find one compares the step across the wrap with
the steps inside the image. That is a new `seam` and a second 1h53m pass, not
run - and § 14it measured it on a sample: it does not find them either.

**`bbox` and `fill` restate `bg:subject`.** Against the stored `alpha`-source
fraction on 1,754,239 gated rows: r 0.9936, mean |diff| 0.0065. They are the
same number on every row that has both; the columns add the rows the fact
never reached and the opaque ones, where `fill` is 1.

**`tile_unit` is divisibility and was read against nothing.**

Both are passes, not stages: arrivals get the four columns from `measure`, and
the `edge` fact from `pad geom --edges` when it is run again. Its anti-join
probes `image_facts_pkey` through `attr || ''`, because with no statistics for
a new attr the planner materialised every `edge` row per batch.

Scripts: `probes/geom_read.py`; `tests/test_geom.py` (10, offline).
