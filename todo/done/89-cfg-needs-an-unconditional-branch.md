## 89. CFG needs an unconditional branch, and the sprite stages have no aspect buckets

* **Status quo** - [conditioning-text.md](../../docs/generation/conditioning-text.md)
  drops each prefix field independently ~20% of the time. With ~6 fields the
  whole condition is empty 0.2⁶ ≈ 0.006% of steps, the prose caption's own
  drop is unspecified, and CFG needs an unconditional prediction to subtract.
  [sprite-model.md](../../docs/generation/sprite-model.md)'s resolution stages
  (32→64→128) are square, and `facets.aspect` already labels the non-square
  sprites that would be squashed or padded into them.
* **Improvement** - two design edits, from an outside design review (2026-09-22). (1) Keep the
  per-field drop, add a whole-condition drop of ~10% (prefix and prose
  together), and state the prose drop. Sample the prose's *length* too -
  tags only, or tags plus the subject phrase for the sprite model (which
  takes no paragraphs), up to the full `merged` for the scene model - so a
  short user prompt is in distribution. Every length is cut from the
  reconciled facets, never from raw `captions` rows, which lose to the
  merge. (2) Bucket each resolution stage by
  `facets.aspect` and condition on native w×h. Yardstick: the design's
  first training run logs the realised empty-condition rate (target 10% ±1)
  and the per-bucket sample count, and no bucket under 1% of a stage is
  given its own shape - those are padded.
* **Code ready** - no code; doc edits to two files.
* **Time** - ~30 min.

**Done 2026-09-28** (§ 14fh). Both design edits are in: the three drops and
the prose-length table in `conditioning-text.md`, and the stages as s² budgets
with measured buckets in `sprite-model.md`. The bucket half has been measured
on the store, not only specified: +7.6% of the train tier is admitted, and
fill moves 0.680 -> 0.702. The empty-condition rate is still the first
training run's to log. Side fix: `facets.drawn()` no longer divides the
restored grid by the upscale.
