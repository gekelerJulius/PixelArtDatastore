# § 14ep. Pixel art's alpha is not 1-bit, and alpha levels add nothing the heads can use (2026-09-23)

The question was whether pixel art's transparency is 1-bit, and if so whether
a semi-transparent pixel marks an image as not pixel art. The heads cannot
see this themselves: `emb_image` is fed through `convert("RGB")`, so how an
image is cut out never reaches the vector.

**Resampling.** An integer NEAREST upscale keeps alpha exactly, so a 1-bit
file stays 1-bit. Any averaging resize (BOX, or the processor's bilinear to
384) puts fractional alpha on every silhouette edge. An alpha channel given to
an encoder is therefore continuous whatever the file was.

**The files.** These are originals with no resample. The sample is
`has_alpha` and not JPEG, and the script is `probes/alpha_levels.py`.

| | n | any 0<a<255 | semi >5% of visible | semi files: median levels | semi files: median share on the edge |
|---|---|---|---|---|---|
| live | 1,500 | 31.1% | 17.1% | 17 | 0.09 |
| `generated` rejects | 1,080 | 12% | - | 2 | 1.00 |

Pixel art in the corpus is not 1-bit. A third of its transparent files have
semi-transparent pixels inside the sprite, such as glows, shadows and bubbles;
`spriters` alone is 762 of the 1,401 above 5%. A contact sheet of them mixes
real pixel art with painted icons and 3D renders. The generated fakes are the
ones closest to 1-bit, so the signal points the wrong way for them.

**Against a person's labels, alone.** `alpha_levels.py labelled` scores
`is_pixel_art` answers that carry alpha (n=665, 44.5% pixel art):

- the number of alpha levels scores AUC **0.648**;
- 36.5% of files with any semi pixel are pixel art, against 73.9% of 1-bit
  files;
- on `reject_suspect` (n=1,671) every feature is 0.54-0.56.

**Added to the heads.** Three columns go onto each head's own features: semi
share of visible, level count, and edge share. Both arms are fitted with the
head's folds and `suspects.LGBM`, over five fold seeds, with a paired
bootstrap over rows (`probes/alpha_heads.py`).

| head | rows | base AUC | +alpha | diff [95%] |
|---|---|---|---|---|
| medium, P(pixel art) | 2,230 (79.7% pixel art) | 0.8930 | 0.8948 | **+0.0019** [-0.0011, +0.0045] |
| suspects | 1,152 hard (0.4% rejected) | 0.8659 | 0.8715 | blind, see below |

For the medium head the gain is bounded at **+0.0045 AUC**. That is 4% of
the 0.107 left to a perfect score, and within the head's seed-to-seed spread
(0.8904-0.8969). On the same rows the level count alone scores 0.794, so the
information is real, but the vector already carries it: a painted icon looks
painted without its alpha. This agrees with DINOv3's +0.0009 in § 14dh.

The suspects comparison is blind, and not a result. Only rows whose file still
exists can be read, and `pad purge` took nearly every reject's file (§ 14ds).
That leaves about five rejects among 1,152 cards. The rows are also the reason
neither test pools the purged or the no-alpha images: "the file is still
there" would stand in for "kept".

**Not adopted, and the corpus pass is not booked.** Reading the stats costs
31-76 ms per file per core with the clean lane on the same cores. Over the
3.70M live transparent files that is about 6 hours on 12 cores, for columns
whose upper bound is +0.0045 AUC. The same bound weighs against fine-tuning
SigLIP with alpha as a fourth input channel: the heads already see what that
channel would add.

A trap found on the way: LightGBM's default `n_jobs` under `taskset -c 8-19`
took **241 s** for one fit that is **2.8 s** at `n_jobs=4`. Without `taskset`
the default is 4.9 s. The probe pins 4 threads.
