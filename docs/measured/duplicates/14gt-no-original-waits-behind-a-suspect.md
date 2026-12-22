# § 14gt. No original waits behind a suspect in any stage: entry 16's cross-stage half is closed by the gate (2026-10-04)

Entry 16 part 1 asked whether a suspected duplicate, worked last *inside* a
stage by `dupes.last()`, still goes first *across* stages: on 2026-09-11 the
CPU lane ran 21,190 suspects through `stats` while 2,114 originals waited in
`sign` (§ 14ce). The yardstick was originals pending in a stage of a lane
while a stage above them in the same lane has only suspects left.

Asked again with `probes/dupes_last.py` (ported to Postgres; one aggregate per
stage's pending statement, read-only, pipeline up), 03:50 on 2026-10-04:
**732,216 of 7,865,999 live images are suspects**, and per stage:

| stage | lane | pending | suspects | originals |
|---|---|---|---|---|
| every CPU stage (`clean`, `sign`, `measure`, `split`, `arrival`, `suspects`, `medium`, `reject`) | cpu / measure / vec | 0 | 0 | 0 |
| `embed-image` | gpu | 14 | 0 | 14 |
| `caption-florence2` | gpu | 5,813 | 0 | 5,813 |
| `caption-wd-tagger` | gpu | 3,676,742 | 0 | 3,676,742 |
| `align` | gpu | 5,785,839 | **607,008** | 5,178,831 |
| `embed-text` | gpu | 4,056,564 | 0 | 4,056,564 |
| `artist-focus` | gpu | 384,193 | 0 | 384,193 |
| `neighbours` | gpu | 27,749 | 0 | 27,749 |
| `attrs` | gpu | 352,630 | 0 | 352,630 |

**Zero originals wait behind a suspect anywhere.** Two later changes removed
the case § 14ce found, and neither was made for it:

* the measure and vec lanes take turns (`pipeline.ROUND_ROBIN`, § 14dr), so a
  stage full of suspects can no longer hold its lane while a sibling waits -
  and today every CPU stage is at 0;
* the captioners' `GATE` now ends `AND NOT dupes.last()`, so a suspect never
  pends on a captioner, and with no caption it never pends on anything that
  reads one (`embed-text`, `artist-focus`, `neighbours`, `attrs`). The one GPU
  stage that holds suspects is `align`, which is not gated, and they sort
  behind its 5.18M originals - inside one stage, where § 14ce already showed
  the order works.

The count is a snapshot, not a sample, so it carries no interval; what could
make it non-zero again is a lane with a suspect-only stage above a stage with
originals, and the gate makes that impossible on the GPU lane below
`embed-image`. Part 1's scheduler change is therefore not built.

What this leaves: the 732,216 suspects are not slow, they are *held* - a skip
by SQL, lifted per pair by a `/pairs` verdict, which is part 2 (a person's
threshold and N-way groups). And `embed-text`'s +0.21s of ordering (§ 14ce)
now orders a pending set with no suspects in it.
