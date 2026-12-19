# 14ff. The axis catalogue: five more named directions, and two of them are not clean (2026-09-28)

TODO 82 asked for the recipes of § 14ec (a fitted head, folded) and § 14ed (an
exact-pair residual) to be run over every axis we already hold a handle on, so
that "content" is the remainder of a catalogue and not of two things. It
now covers seven axes. **Dither, aa and perspective are axes by the entry's
two-sided test. Background is one as well, but it overlaps colour. Chirality
(the flip) is not an axis: removing it costs recolour retrieval -0.026. Pixel
scale needs no axis, because integer NEAREST enlargement is near-invariant.**
Every basis is stored for entries 79, 101, 103 and the generator.

Script: `probes/axes_catalogue.py` (`embed` on the GPU, `fit` on the CPU).
Logs: `logs/pad-job-axes-embed.log` and `logs/pad-job-axes-fit.log`. Output:
`STORE/axes/v1.npz` holds one orthonormal basis per axis, rows best-first.
`v1.json` holds every number below and each axis's `rank`.

## Method

* **The sample**: 20,000 live rows per axis, ordered by `md5(id)` and split
  into fit and eval halves by the *last* md5 byte. The first draft split on the
  first byte. Because the sample is already sorted by md5, that byte is about
  0 across the whole sample, and the flip split came out 19,503 : 497.
* **Detector heads (dither, aa)**: fit on the detector's tails and scored by
  INLP. The loop refits a balanced logistic head, removes its directions, and
  repeats until the held-out AUC's CI covers 0.5. The ranks are 23 and 25.
  The control is a random orthonormal removal at matched rank. Both evals the
  owner asked for are here:
  * the human SEEN answers: the `dither` attribute, and `edges` for aa;
  * the § 14u check, a Spearman correlation between the head and the detector
    on the band where the detector abstains.
* **Perspective**: `image_facets.perspective`, with a class-balanced
  multinomial logistic head fit by the same INLP loop. `back view` has 42 rows
  and is missing from one half, so it was dropped, leaving 6 classes (chance
  1/6). C was chosen once by 3-fold CV, not 5-fold.
* **Exact pairs (flip, bg)**: re-embed the original and a copy that changes
  one thing, then take the SVD of the within-set residuals on the fit half.
  * The bg copies are composited onto black, white and grey, and the residuals
    are pooled with the stored RGB-under-alpha. The sample is limited to
    `alpha_ratio > 0.05`.
  * Each re-embedded original matches its stored vector at cos ≥ 0.9999, so
    the copies are compared through the stored pipeline.
  * **The read is the share of held-out difference energy that falls inside
    the subspace, against the same read for a random subspace.** The first
    read was "1-cos gap closed after removal". It went *negative* (-0.30):
    removing shared energy and renormalising inflates whatever difference is
    left. That read was rejected.
  * Pairs whose copy equals the original are excluded from the read. That is
    0.4% of flips, which are symmetric sprites, and 19.1% of bg copies, whose
    background already matched.
* **Survival reads**: each axis is removed at its rank, and three reads are
  scored as paired bootstrap deltas against a random basis of the same rank:
  * recolour cat@1 on § 14ed's eval families (stored baseline 0.6941);
  * KnownWorld cat@1 (0.8476);
  * the folded medium kind head (0.7190).
* **"Survives" is an equivalence bound, not "CI touches zero"**: the recolour
  delta's lower bound must be ≥ -0.01, a nineteenth of colour's own +0.19.
  * At this n the recolour read resolves 0.001. The literal rule failed
    medium on -0.0005 and dither on -0.0020.
  * KnownWorld has 105 items and is blind inside ±0.05. It is reported but
    not gated on.

## The axes

| axis | rank | own read after removal | random at same rank |
|---|---|---|---|
| dither | 23 | AUC 0.9766 → 0.5090 [0.4980, 0.5195] | 0.9761 |
| aa | 25 | → 0.5011 | 0.9787 |
| perspective | 70 | bal. acc 0.447 → 0.1931 [0.1633, 0.2210], chance 0.167 | 0.4801 |
| flip | 64 (never reaches 0.5) | held-out diff share 0.031 @1, 0.185 @16, 0.376 @64 | 0.056 @64 |
| bg | 32 | 0.133 @1, 0.433 @16, **0.518 @32**, 0.618 @64 | ≈ r/1152 |

The held-out 1-cos for flip is 0.0085 (p95 0.0228), and for bg it is 0.0260
(p95 0.0801). Chirality is a small move spread over many directions.

**The detectors beat their heads on human labels, and the heads are still
real.**

| detector | human n (pos) | head AUC | detector AUC | band Spearman |
|---|---|---|---|---|
| dither | 765 (330) | 0.8183 [0.7892, 0.8455] | 0.9078 [0.8840, 0.9302] | 0.3802 [0.3574, 0.4058] |
| aa (`edges`) | 456 (260) | 0.7149 [0.6679, 0.7572] | 0.7844 [0.7457, 0.8227] | 0.4682 [0.4466, 0.4868] |

Both heads do more than restate the detector's threshold: each is well above
chance on the human labels, and it still tracks the detector inside the band
where the detector says nothing. The head sits about 0.07-0.09 AUC below the
column, so where the column exists, the column is the label.

**Perspective is a rank, not a narrow axis**: 70 directions to reach chance.
That is wide, like colour, and unlike medium's 6.

## Survival (paired Δ at each axis's rank; random in brackets)

| axis | recolour | KnownWorld | kind head |
|---|---|---|---|
| colour r64 | +0.1900 [+0.1844, +0.1955] (rnd -0.0004) | -0.019 [-0.067, +0.029] | -0.0613 [-0.0774, -0.0457] (rnd +0.0073) |
| medium r6 | -0.0005 [-0.0010, -0.0000] | 0 | -0.6431 (its own read) |
| dither r23 | -0.0020 [-0.0035, -0.0006] | +0.019 [0, +0.048] | +0.0031 [-0.0156, +0.0208] |
| aa r25 | +0.0011 [-0.0005, +0.0026] | +0.019 [0, +0.048] | -0.0234 [-0.0369, -0.0104] (rnd -0.0083) |
| perspective r70 | +0.0004 [-0.0014, +0.0022] | +0.019 [-0.019, +0.067] | -0.0535 [-0.0712, -0.0364] (rnd -0.0052) |
| **flip r64** | **-0.0258 [-0.0287, -0.0230]** | +0.0381 [+0.0095, +0.0762] (rnd +0.0095) | -0.0577 [-0.0727, -0.0416] |
| bg r32 | +0.0069 [+0.0041, +0.0096] | 0 [-0.029, +0.029] | -0.1184 [-0.1372, -0.0997] (rnd +0.0052) |

* **Flip fails.** Chirality's 64 directions carry part of what makes two
  recolours one family.
* **bg costs the kind head -0.118.** Transparency is part of how the medium
  head tells pixel art from not-pixel-art, which is what alpha looks like in
  pixel art (§ 14ep). So bg is an axis that is *entangled* with medium, not
  one that is independent of it.
* **Colour's -0.061 on the kind head** is new since § 14ed. That section read
  retrieval, not kind.

## Scale: verified, nothing fitted

`caption.prepare`'s integer NEAREST enlargement makes a 2x or 3x copy nearly
the same input, so no axis is fitted for it. A difference remains only where
the processor's final resize differs. That happens for large images, and for
sizes whose enlargement factor changes when they are scaled.

| copy (n=2,000) | cos mean | p5 | min | share ≥ 0.999 |
|---|---|---|---|---|
| 2x | 0.99828 | 0.99069 | 0.93763 | 0.748 |
| 3x | 0.99697 | 0.98673 | 0.91489 | 0.470 |

## The catalogue against itself

Principal angles are computed with `scipy.linalg.subspace_angles`. Each
figure is the energy share of the row axis's subspace that falls inside the
column axis's subspace, with chance r/1152 in brackets.

* **Flip and bg sit largely inside colour.**
  * flip ⊂ colour: 0.502 [0.056], median angle 41.9°.
  * bg ⊂ colour: 0.629, 30.1°.
  * bg ⊂ flip: 0.610, 32.5°.
  * The three exact-pair axes share directions, so for them the catalogue is
    not a decomposition. Removing colour-64 already removes half of
    chirality.
* **Medium is orthogonal to everything**: ≤ 0.119, at 71-82°.
* **Dither and aa** overlap each other at 0.136 / 0.125 [0.02], and each
  keeps 0.21 inside colour [0.056]. Both are modestly entangled.
* **Perspective** keeps 0.184 inside colour and 0.193 inside flip [0.056].
  That is three times chance, and far from contained.

## What it means

* **Downstream can condition on colour, medium, dither, aa and perspective as
  separate handles.** Each one dies when removed, survives the recolour bound,
  and beats a random removal.
* **Background is usable, but not independently of colour and medium.**
* **Chirality should not be removed or conditioned on as an axis.** It fails
  survival, and half of it is colour.
* **Pixel scale is not a direction of `emb_image`**, up to the processor's own
  resize.
* **A future "content = remainder" reading** should subtract the union of
  the five clean bases, not the flip. Entry 81's linear span is already ruled
  out (§ 14fd).
