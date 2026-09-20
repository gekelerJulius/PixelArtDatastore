# § 14ee. Projecting colour out does not give `neighbours` better material (2026-09-20)


§ 14ed showed palette is what recolour retrieval trips over - cat@1 0.5324 ->
0.8120 with 64 colour axes projected out. The obvious application needed no
training: `neighbours` (pad/neighbors.py) reads the human text of an image's
k=16 nearest, so if those neighbours are ranked by palette rather than subject,
the stage is being fed the wrong material and one projection inside
`neighbors.topk` fixes it.

It does not. `probes/content_neighbours.py`, 407 of the hand-written subjects
that still have a live vector, against an identical 682,358-image pool
(`mod(image_id, 8) = 0`), colour basis fitted on 20,000 images / 7,685 families
disjoint from nothing here (the eval is the subject set, not the families).
The measure is the *material*: how many of the 16 neighbour texts name the
subject (`bench.subject_hit`, subj@12), **any** (§ 2g's measure, the ceiling for
any extraction) and **>= QUORUM=3** (what the stage needs before it answers).

| neighbours ranked in | any | >= quorum |
|---|---|---|
| stored vectors | 0.464 | 0.224 |
| minus 4 colour axes | 0.469 (+0.005 [-0.012,+0.022]) | 0.216 (-0.007 [-0.022,+0.007]) |
| minus 16 | 0.464 (+0.000 [-0.025,+0.025]) | 0.224 (+0.000 [-0.020,+0.020]) |
| minus 64 | 0.469 (+0.005 [-0.027,+0.037]) | 0.238 (+0.015 [-0.010,+0.039]) |
| minus 64 random | 0.455 (-0.010 [-0.025,+0.002]) | 0.216 (-0.007 [-0.017,+0.000]) |

Flat, at every rank, on both measures. The bound is the point: at rank 64 the
interval excludes a gain above **+0.037 on a 0.464 base**, and § 2g's whole
margin over qwen3-vl was 0.449 against 0.389 - 0.060 - so this rules out a
change of that size, which is the size that would have mattered. It does not
rule out +0.02. n = 407 is the ceiling on the precision available here: every
hand-written subject that still has a live vector is already in it.

The model half was deliberately never run. `keywords()` cannot name a subject
no neighbour mentions, so the material is the ceiling for any extraction, and
it costs no card to ask. Entry 4 (promotion) stays declined on § 14di's
numbers; the projection is not what was holding it back.

**Why this is not a contradiction of § 14ed.** Both are true and they are
different questions. Recolour retrieval asks for *the same sprite* under a
different palette, and palette is precisely the nuisance between a sprite and
its sibling - so removing it is worth +0.28. Neighbour text asks for *a
different picture of the same kind of thing*, and there the 1,152 dimensions
minus 64 are still ranking on everything else that is not subject: composition,
sheet layout, resolution, artist habit. Removing one named nuisance from a
space that is mostly unnamed nuisance moves nothing. That is the argument for
defining content **positively** (TODO 81) rather than as a complement, and this
null is the first evidence that the complement is not enough.
