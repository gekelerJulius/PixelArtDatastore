# § 14bx. The re-cut is done: 1,328 sheets, 15,623 stale cells retired, 18,970 cut from the repaired pixels (2026-09-10)


The pass § 14bw asked for, run over the union of both problems rather than
either alone — every sheet with a stale cell (1,318) plus every row of the
re-grid queue (388), which overlap to **1,328**. Deliberately over-inclusive:
the 331 re-grid rows nobody had judged are in, and so are the 4 judged **keep**
— all four are stale in the pixels, so the lattice verdict does not spare them.

`pad split --redo` over that list, pipeline stopped, 4 minutes:

```
1328 examined, 1327 sheets cut into 18970 sprites, 1 suspected sheets left whole
```

| | |
|---|---|
| cells before | 15,623 |
| cells after | 18,970 |
| corpus | 1,180,230 → 1,183,577 |
| stale cells remaining (`probes/cells_stale.py`) | **0** of 598,659 |

The new cells carry **new ids** (2,598,754–2,617,723) and are empty: 0 captions,
0 vectors, 0 cleaned. That is the point of doing it through `--redo` rather
than overwriting the cell files in place — the old captions and vectors were
answers about blurred, unrecognisable pictures, and re-using the row would have
kept them. The 15,623 old rows are out of `images` and in `rejects` under
`unsplit: parent is not a sheet`, files intact, `pad restore` away.

**The hand-judged lattice bound, at the point the pass was run:** 57 answers,
**53 recut / 4 keep** = 0.930, exact 95% lower bound **0.830**. The ~40% waste
§ 14br predicted from `dims()`' dropped-blank floor did not appear — the floor
exists, but it is not what drives this queue, and re-cutting all 388 was the
right call even priced on the lattice alone.

One wrinkle worth knowing: `rejects.path` is the primary key and these paths
had been retired once before (the 2026-09-09 `--redo`), so a re-retired cell
keeps its **first** `at` and meta. Counting "what did this pass retire" off
`rejects.at` gives 33, not 15,623; count it off `images` instead.
