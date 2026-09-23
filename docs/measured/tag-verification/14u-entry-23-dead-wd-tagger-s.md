# § 14u. Entry 23 is dead: wd-tagger's confidence is a tag prior, not evidence (2026-09-05)


Entry 23 proposed storing the probability the 0.35 threshold throws away, on
the argument that it is "the strongest per-tag prior available" and that "every
ensemble below is uncalibrated without it". It costs a column, a migration and
a 4h30m corpus re-tag, and its own yardstick was a kill-gate: beat § 14p's
0.697 or do not build on it.

Measured first, on `verify.triples`' negative control, with no column and no
corpus pass - `caption.tagger(..., scores=True)` is the same forward pass over
400 images (`probes/wdprobe.py`). A word scores as the highest probability among
the tags that reduce to it, which is the mapping every other scorer in
`verify.py` is ranked through.

| draw | AUC | 95% CI | true>0 | false>0 |
|---|---|---|---|---|
| `opus` | **0.5564** | [0.540, 0.574] | 12.2% | 1.0% |
| `opus`, where either spoke (13.0%) | 0.9430 | [0.865, 0.999] | | |
| `tags` | 0.8546 | [0.824, 0.885] | 100% | 23.2% |
| `tags`, **where both spoke (23.2%)** | **0.3382** | [0.260, 0.423] | | |

**The 0.8546 is circular and must not be quoted.** On the `tags` draw "true"
*means* "the tagger wrote it", so `true>0` holds by construction: a pooled AUC
there scores the threshold decision the label was taken from, not the
probability. The only non-tautological subset is the 23.2% of pairs where the
stolen word also fired, and there the probability is **0.3382 - significantly
worse than a coin flip**, with the CI excluding 0.5.

**And it points the wrong way for a reason.** On that subset the stolen word is
systematically the *more common* one (mean log-frequency 10.14 against the true
word's 8.33), and probability correlates **+0.360** with corpus log-frequency.
`verify.freq` alone scores 0.1909 on the same rows - the same signal, inverted
and stronger. So wd's confidence is largely a **tag** prior, which the ensemble
already carries as `freq`, and not per-(image, tag) evidence at all. Entry 23's
premise was half right: it is a prior, and a prior over the wrong thing.

The `opus` row is the same shape as `agree:qwen3-vl` in § 14p - near-useless
pooled (0.5564), excellent on the 13% it speaks for (0.9430). That is a feature
with a silence term, not a verifier, and § 14p already established the
distinction. Entry 23 is deleted; no column was added and no re-tag was run.

**What it cost to find out: one 400-image forward pass, no card window, no
migration.** The entry had been sitting behind "blocked on a card slot" for the
4h30m re-tag it assumed it needed, when the number that killed it needed
minutes. Ask the kill-gate on a sample before booking the pass it gates.

### `verify.triples(source='tags')` was never seedable, and it produced a wrong number here

The `tags` branch drew with `ORDER BY random()`, which ignores `seed`. So the
argument `triples` documents as making scorers "directly comparable" did
nothing on the draw § 14p's real-population column was measured on: two runs of
`pad verify` ranked their scorers on different pairs.

It bit immediately. This probe cached its score vector under `(source, n)`, and
the second run zipped that cache against a **fresh** draw - different images,
different words - and printed **AUC 0.7940** out of nothing. The number was
plausible, sat between the two honest ones, and was pure artefact. It is § 5's
rule again: the inputs were wrong, not the model.

Fixed to a multiplicative hash over `image_id`, which is uniform, stable across
runs and processes, still a pushed predicate rather than a sort over 845,423
rows, and shifted by `seed` so a second independent draw is still available.
The probe's cache is now keyed on a hash of the draw itself, so a mismatch
cannot recur silently. **Any `tags`-column number in § 14p predates this and is
not reproducible from its stated command**; the scorers were ranked against
each other within a run, which is what those rankings claimed, but the pairs
are gone.
