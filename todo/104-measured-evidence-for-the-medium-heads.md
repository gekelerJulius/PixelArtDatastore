## 104. Measured pixel evidence for the medium heads: across sources, and as a label audit

* **Status quo** - the pixel-art and kind heads read SigLIP2 and prompt
  cosines only. The file measurements were tried once (§ 4g, 2026-09-14,
  5,645 labels): 35 scalars - `true_colors`, `aa`, `dither`, `pixel_scale`,
  `was_lossy`, `sheet`, format, aspect, `outliers.AXES` - moved P(pixel art)
  0.9870 -> 0.9875, equivalent within ±0.0024, and kind +0.006 inside the seed
  spread; alpha levels +0.0019 (§ 14ep). The vector already sees palette,
  dither and AA. But § 4g was scored pooled, and the head's real failure is
  sources it has few labels from: r/IndieDev 0.919 against 0.987 pooled, and
  `spriters` has 210 labels for 4.42M rows, `pixilart` none for 2.10M
  (§ 14eb). An embedding shifts between sources; a palette count or an exact
  grid means the same thing on every site. **Part 1 is done (§ 14fa): the
  scalars do not lift a held-out source either.** Pixilart is +0.0015
  [-0.010, +0.014] complete-case, and nothing clears zero on live rows. A
  first run's +0.049 was retired rows' missing columns naming their label,
  which parts 2-4 have to score around as well. And **outline has no detector**:
  it is a learned head on 177 labels.
* **Improvement** -
  1. ~~**Leave-one-source-out refit**~~ (done, § 14fa, `probes/medium_loso.py`), with and without § 4g's scalars, on
     today's labels: per held-out source AUC, paired. The pooled bound is
     already known; this is the question § 4g did not ask.
  2. **An outline detector** in `pixels`: on sprites with alpha, the share of
     boundary pixels darker (in luma) than the pixel just inside them, and the
     boundary's colour count. Scored against the 177 outline answers, on the
     band where it abstains too (§ 14u).
  3. **Rules as a label audit, whether or not they lift an AUC**: a label that
     contradicts strong evidence ("lossless, > 256 colours, no grid" called
     pixel art; "exact grid, 12 colours, no AA" called not) goes to the front
     of entry 100's `medium:again` ranking.
  4. For kind: transparency, `sheet`, native size and tile periodicity
     (entry 57) as the same leave-one-source-out test.
* **Yardstick** - per held-out source AUC with the scalars minus without,
  paired over images; adopt if the worst held-out sources rise with no source
  falling. The outline detector: accuracy on the outline answers against the
  learned head's .7589. The audit: its flip rate against entry 100's uniform
  one.
* **Code ready** - partial. Every scalar but outline is a stored column;
  `probes/medium_loso.py` is the source-held-out harness, complete-case and
  with a `--live` control, and part 4 is its kind-head twin. The outline measure is new code in `pixels`.
* **Time** - the outline detector ~half a day plus a
  corpus-wide CPU pass whose rate is measured before it is booked.
