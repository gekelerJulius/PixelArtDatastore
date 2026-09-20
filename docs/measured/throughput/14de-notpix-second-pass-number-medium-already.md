# § 14de. `notpix` was a second pass for a number `medium` already had (2026-09-14)


`medium._x` builds `V @ PROMPTS.T` over the stored SigLIP2 vectors, and
`medium.prompts()` opens with `notpix.PIXEL` (9 phrases) then
`notpix.NOT_PIXEL` (15), in order. So `max` over columns 9:24 minus `max` over
0:9 **is** `notpix.score_vectors` - `medium.evaluate` had been slicing exactly
that to report its zero-shot baseline. Two GPU stages, one number.

`probes/notpix_merge.py`, n=3,000 rows both stages had already answered:

| | max \|difference\| | p50 | over 1e-3 |
|---|---|---|---|
| `medium.notpix_of` vs `notpix.score_vectors` **run now** | **1.2e-07** | 2.2e-08 | 0.0% |
| `notpix.score_vectors` run now vs **stored `stats.notpix`** | **0.064** | 7.5e-05 | 28.5% |

The first row is float32 epsilon: the same arithmetic on the same floats. The
`notpix` stage left `STAGES` on the strength of it and `medium.score` writes
`stats.notpix` in the chunk it already had the number in. `pad notpix` stays a
command, for a store with no round to score with. Saved: one text-tower load
and ~45 min of card a corpus pass.

**The second row is the finding, and it was not what the probe was looking
for.** `stats.notpix` is stale on more than a quarter of the corpus, by up to
0.064 - more than `notpix.FLOOR` (0.049) itself, on a [-0.11, +0.08] scale.
`emb_image` was re-embedded as one encoder on 2026-09-05 (§ 14l, § 14y) and
nothing cleared this column, whose pending set is `notpix IS NULL`: a row
scored before the re-embed keeps a score read off the two-encoder mixture and
can never re-pend. `clean` does not have this problem - it deletes the whole
`stats` row when it rewrites a file - so the hole is specific to a pass that
rewrites an *input* to a stage without touching the stage's output.

**The general form is worth writing down**: "pending is a query over the
columns this stage writes" is only resumable while the stage's *inputs* are
immutable. A pass that rewrites a stored vector must clear every column
computed from it, in the same edit, the way `clean` clears `stats`, `align`
and `dupes.cos`. Merging the stage into `medium` repairs this instance for
free - every round rescores the whole corpus - and `pad notpix --redo` is the
same repair on demand. **Run, 2026-09-14**: 689,530 rows on cores 8-19 with
`PAD_DEVICE=cpu`, ~10 minutes beside a stopped pipeline, and the same probe
then reads `fresh vs stored` at max **1.0e-07**, p50 **0**.
