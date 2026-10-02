## 88. Near-binary alpha on lossless files is never binarized - is there any?

* **Status quo** - `clean.restore` binarizes alpha only on lossy files
  (`small[..., 3] = np.where(... > 127, 255, 0)`); a lossless PNG keeps its
  alpha as drawn. [alpha.md](../../docs/generation/alpha.md) and the evaluation
  table assume "alpha in pixel art is binary", so a training set with a soft
  edge from a resize or an export filter would teach the sprite model to
  make one - and then fail its own *alpha correctness* metric.
* **Mostly answered by § 14ep** (2026-09-24): 31.1% of live transparent
  files hold semi-transparent pixels, median 17 levels, and a median 0.09 of
  them sit on the edge - glows and shadows inside the sprite, not resize
  fringes. The generated fakes are the ones near 1-bit. What is left is the
  count below, off `probes/alpha_levels.py`'s output, not a new pass.
* **Improvement** - measure before assuming. Over 400 live lossless rows with
  `has_alpha`, count the share whose alpha has values outside {0, 255}, and
  of those the share where such values are < 2% of pixels (near-binary: an
  edge artefact) against the rest (genuine glow, smoke, glass). **Kill if**
  the near-binary share is < 1% (ub < 2%). Pass, and binarization goes into
  the `gen_set_*` export - not into `clean`, which writes the store and
  should keep a real semi-transparent effect.
* **Code ready** - no. One probe over `clean_path`, ~20 lines.
* **Time** - ~30 min, CPU only.

**Done (2026-09-28), § 14fj: passed.** Near-binary is 0.0665 [0.0560,
0.0783] of the train tier's lossless transparent files, against a kill bar of
1% (ub < 2%). A contact sheet shows anti-aliased cut-out outlines and stray
pixels, not glows. The threshold-at-128 rule for near-binary files is in
[alpha.md](../../docs/generation/alpha.md) and runs in the `gen_set_*` export
at build step 1. `clean` is unchanged.
