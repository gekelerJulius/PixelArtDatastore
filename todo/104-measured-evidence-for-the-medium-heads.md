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
  which parts 2-4 have to score around as well. **Part 2 is done (§ 14fb)**:
  an outline detector from the pixels ties the learned head, blind at ±.09
  accuracy on 177 answers, and its corpus pass is not booked. **Part 3 is
  dealt (§ 14fc)**: 61 medium labels the file contradicts sit at the front of
  `/label?q=again`, 15 of them cards cleanlab had not dealt.
* **Improvement** -
  1. ~~**Leave-one-source-out refit**~~ (done, § 14fa, `probes/medium_loso.py`), with and without § 4g's scalars, on
     today's labels: per held-out source AUC, paired. The pooled bound is
     already known; this is the question § 4g did not ask.
  2. ~~**An outline detector**~~ (done, § 14fb, `probes/outline_detector.py`):
     ring darkness and ring colours, abstaining where there is no background.
     Re-score it when the outline answers have grown; it is a minute of CPU.
  3. ~~**Rules as a label audit**~~ (dealt, § 14fc, `answers.AUDIT`, `pad reask
     --deal medium --audit`). Left: answer the 61 cards, then read `pad
     reask`'s audit band against the uniform one.
  4. ~~**For kind**~~ (done, § 14gu, `probes/kind_loso.py`): transparency,
     `sheet`, native size and § 14fa's scalars, the same leave-one-source-out
     test. Tile periodicity waits on entry 57.
* **Yardstick** - per held-out source AUC with the scalars minus without,
  paired over images; adopt if the worst held-out sources rise with no source
  falling. The outline detector: accuracy on the outline answers against the
  learned head's .7589. The audit: its flip rate against entry 100's uniform
  one.
* **Code ready** - yes for part 4 except tile periodicity. Every scalar but outline is a stored column;
  `probes/medium_loso.py` is the source-held-out harness, complete-case and
  with a `--live` control, and part 4 is its kind-head twin. Tile periodicity
  waits on entry 57.
* **Time** - the audit's read is 61 cards of the owner's time.

**2026-10-04 - part 4 done (§ 14gu).** The kind head gets nothing from the
scalars on a held-out source. Pooled held-out accuracy moves +0.0040 [-0.0050,
+0.0126] on complete cases and +0.0036 [-0.0085, +0.0145] on live rows, and
no source clears zero in the live control. Pixilart, the worst source, goes
the wrong way (-0.064 [-0.228, +0.028]), so the gate fails. Tile periodicity
is the one input left untested, and it waits on entry 57.

Left: the owner answers the 61 audit cards, then `pad reask`'s audit band is
read against the uniform one.
