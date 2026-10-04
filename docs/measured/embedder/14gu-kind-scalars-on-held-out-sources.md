# § 14gu. The file scalars on the kind head, held out by source: nothing (2026-10-04)

This is TODO entry 104 part 4, the kind-head twin of § 14fa. The kind head
(`medium._kind_head`, balanced logistic regression over `medium._x`: 122
prompt cosines plus the vector) is fitted on every source but one. It is then
scored on the held-out source twice: once as shipped, and once with 33
scalars appended. The scalars are § 14fa's 32 plus `sheet`. They cover
transparency (`has_alpha`, `alpha_ratio`), native size, log area and aspect,
the format flags, palette and grid, and the `outliers` axes, which are the
columns a kind should show the same way on any site. Tile periodicity waits
on entry 57. The labels are the kind answers `medium.fit` trains on, with the
same `MIN_KIND` and exclusions. Only complete cases are used, and `--live` is
§ 14fa's control. A source is held out if it has at least 30 answers in at
least 2 kinds. The score is balanced accuracy, with a bootstrap 95%
interval that resamples within each kind and is paired over the held-out
images. `probes/kind_loso.py` ran on the CPU cores while the pipeline kept
running.

**Complete case**: 2,072 answers, of which 544 were dropped for a missing
scalar (`sheet` is NULL on 20.7%).

| held out | n | bal. acc. without | with | diff [95%] |
|---|---|---|---|---|
| pixilart | 169 | 0.3129 | 0.2486 | -0.0644 [-0.2276, +0.0276] |
| reddit-authors | 33 | 0.4392 | 0.5392 | +0.1000 [+0.0000, +0.2000] |
| spriters | 416 | 0.4323 | 0.4304 | -0.0019 [-0.0162, +0.0121] |
| hf:opengameart | 97 | 0.4947 | 0.4864 | -0.0083 [-0.0425, +0.0320] |
| reddit:PixelArt | 177 | 0.4901 | 0.5125 | +0.0223 [+0.0023, +0.0546] |
| reddit:gamedevscreens | 351 | 0.4940 | 0.4885 | -0.0054 [-0.0181, +0.0063] |
| reddit:IndieDev | 740 | 0.5208 | 0.5155 | -0.0053 [-0.0284, +0.0153] |

Pooled held-out accuracy goes 0.5724 -> 0.5764, **+0.0040 [-0.0050,
+0.0126]** on 1,983 rows.

**Live only**: 895 answers. No `borderline` answer survives this filter: none
is on a live row that has every scalar.

| held out | n | without | with | diff [95%] |
|---|---|---|---|---|
| spriters | 134 | 0.4447 | 0.4837 | +0.0390 [-0.0049, +0.0869] |
| reddit:IndieDev | 343 | 0.5191 | 0.5286 | +0.0095 [-0.0206, +0.0493] |
| reddit:gamedevscreens | 232 | 0.5318 | 0.5318 | +0.0000 [-0.0096, +0.0107] |
| hf:opengameart | 45 | 0.6020 | 0.6020 | +0.0000 |
| reddit:PixelArt | 73 | 0.6696 | 0.6696 | +0.0000 |

Pooled held-out accuracy goes 0.6457 -> 0.6493, **+0.0036 [-0.0085,
+0.0145]** on 827 rows.

**Verdict.** The owner's gate is that the worst held-out sources rise and
none falls, and it fails. On complete cases the worst source, pixilart,
moves the wrong way, -0.064, with an interval 0.26 wide on 169 rows. The one
interval clear of zero there is reddit:PixelArt's, and it is +0.000 on live
rows. In the live control no source clears zero either way. The pooled gain
is bounded at +0.013 accuracy on complete cases and +0.015 on live rows,
against a held-out error of 0.43 and 0.35. That is under a twenty-fifth of
what the head gets wrong. The scalars stay out of the kind head. As § 14ey
found, the head is limited by its labels: 21-137 answers for each kind but
3d render, borderline and UI.
