# § 14fj. Near-binary alpha is 6.65% of the train tier's transparent files, and it is a fringe (2026-09-28)

Entry 88 asked whether any lossless file keeps a soft edge that `clean`
leaves alone. `clean.restore` binarizes alpha on lossy files only. If such
edges exist, a sprite model trained on them learns to make one and then fails
its own alpha-correctness metric.

**The count.** `probes/alpha_levels.py near` samples `has_alpha AND NOT
was_lossy` rows and reads `clean_path`, which is the file a `gen_set_*`
export would copy. Each class is 2,000 rows drawn by `TABLESAMPLE BERNOULLI`.
A first draw with `SYSTEM` took whole pages, so it was clustered and its
interval understated. A file is *near-binary* when it has a pixel with
0 < a < 255 and such pixels are under 2% of the visible ones.

| | any semi | near-binary | near-binary, semi mostly on the edge |
|---|---|---|---|
| live | 0.2545 [0.2355, 0.2742] | 0.0690 [0.0583, 0.0810] | 0.0220 [0.0160, 0.0294] |
| train tier | 0.2600 [0.2409, 0.2798] | **0.0665 [0.0560, 0.0783]** | 0.0310 [0.0238, 0.0396] |

The kill bar was < 1% with an upper bound < 2%. The lower bound is 5.6%, so
the entry passes.

**What they are.** A contact sheet of 30 near-binary train-tier files, with
alpha drawn as a map, shows two kinds:

- **Cut-out figures with an anti-aliased outline.** These are visual-novel
  standing sprites and painted portraits with 250-254 alpha levels, 0.6-0.9 of
  them on the silhouette edge. This is the export-filter fringe that
  [alpha.md](../../generation/alpha.md) had assumed away. Most of them are
  not pixel art at all, which is a tier question and not this one.
- **Opaque scenes and sprites with a handful of stray semi pixels.** These
  have 1-20 levels and are often under 0.1% of visible pixels.

Neither kind is a deliberate glow. A glow is the > 2% case that § 14ep
counted: 17.1% of live transparent files, median 17 levels, mostly
interior.

**Consequence.** Binarization goes into the `gen_set_*` export and not into
`clean`, which writes the store and keeps a real semi-transparent effect. It
applies only to near-binary files: threshold at 128 when semi pixels are
under 2% of visible ones, and keep the channel otherwise. The rule is in
[alpha.md](../../generation/alpha.md). The 2% cut is the entry's own, and the
contact sheet showed no glow below it. Nobody has read a sample near the cut.
