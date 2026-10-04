## 16. Duplicates are tracked and worked last, never retired on a cutoff

* **Status quo** — the mechanism has run end to end (§ 14ce, § 14ci, § 14cj).
  `dupe_edges` holds every retirement by path, and `dupes.last()` is the first
  ORDER BY key of all fourteen runners (+0.2 to +0.4s a selection, pinned by
  `tests/test_pipeline.py`). The veto re-scored 147,912 edges and left **96,084
  suspects**. Every proved copy is retired (115,721 today), and inside a stage
  no original waits behind a suspect.
* **Improvement** — (1) Across stages a suspect still goes first: the CPU lane
  ran 21,190 suspects through `stats` while 2,114 originals waited in `sign`
  (§ 14ce). Whether that is worth a scheduler change is open, because the delay
  lasts about as long as those suspects take in `stats`. Yardstick: originals
  pending behind a suspect in another stage of the same lane, from
  `probes/dupes_last.py`. (2) A threshold and N-way groups set by a person in
  `/pairs`, stored as entry 73's `membership` (docs/redesign.md § 4).
* **Code ready** — no for either.
* **Time** — an hour for 1, a day for 2.

`embed-text` carries +0.21s of ordering on a ~1.74s chunk. A chunk multiplier
like `_align`'s would amortise it; measure it standalone first (CLAUDE.md,
§ 10c).

What stays closed: `copy` and `recolour` are proved predicates (99/99 and 38/38
hand cards, § 14by); `frame` against `different` cannot be handed to an
embedding at any n (§ 14bk) and is entry 39's.

**2026-10-04 - part 1 closed by measurement (§ 14gt).** No original waits
behind a suspect in any stage: every CPU stage is at 0 and the measure/vec
lanes take turns (§ 14dr), and the captioners' gate ends `AND NOT
dupes.last()`, so of 732,216 live suspects only `align` pends any (607,008,
behind its 5.18M originals). No scheduler change is built. **Left**: part 2,
a person's threshold and N-way groups in `/pairs` - which is also what lifts
a suspect out of the gate.
