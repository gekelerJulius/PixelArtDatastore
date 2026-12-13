# § 14fa. The file scalars on a source the head never saw: nothing, once retirement stops leaking (2026-09-27)

§ 4g scored the file scalars pooled. The medium head's failure is the held-out
source, and a palette count or a grid should mean the same thing on every
site while an embedding drifts. So TODO entry 104.1 held out each source with
at least 10 of each class and fitted the P(pixel art) head on the rest. The
head is today's (`medium._x`: all 122 prompt cosines plus the vector, suspects'
LightGBM, three seeds averaged), once without and once with the scalars. The
difference is paired over the held-out images, with a stratified bootstrap 95%
interval. The labels are `medium.labels` hard, 12,541 images, 5,256 not pixel
art. `probes/medium_loso.py`, on the CPU cores beside a running pipeline.

**The first run was a leak.** Six held-out sources rose, three of them clear
of zero: pixilart **+0.0494 [+0.0358, +0.0650]**, reddit-authors **+0.0577**,
spriters +0.0184. The gain came from which values were missing. A person's
"not pixel art" is what retired most of the negatives, and a retired row keeps
whatever columns it had when it left:

| scalar | missing, pixel art | missing, not pixel art |
|---|---|---|
| the `outliers` axes (`brightness` … `dom_share`) | 0.4% | 10.1% |
| `aa`, `dither` | 0.2% | 10.0% |
| `sheet` (NULL until `split` runs) | 13.5% | 28.8% |
| `emb_iso` (recomputed over the live corpus) | 9.8% | 30.3% |

LightGBM routes a missing value like any other, so the missing value alone
predicted the class. Dropping `emb_iso`, `cap_iso` and `sheet` (state-dependent,
and the two iso scores are neighbourhood scores, not file evidence) and
keeping only rows that have all the other 32:

| held out | n | not pixel | without | with | diff [95%] |
|---|---|---|---|---|---|
| pixilart | 723 | 367 | 0.8264 | 0.8279 | +0.0015 [-0.0101, +0.0140] |
| spriters | 3,130 | 2,028 | 0.8272 | 0.8374 | **+0.0102 [+0.0074, +0.0131]** |
| reddit-authors | 434 | 414 | 0.8693 | 0.8758 | +0.0065 [-0.0105, +0.0231] |
| reddit:IndieDev | 1,105 | 886 | 0.8904 | 0.8918 | +0.0014 [-0.0037, +0.0068] |
| reddit:gamedevscreens | 528 | 419 | 0.8914 | 0.8987 | +0.0073 [-0.0008, +0.0151] |
| itch | 70 | 22 | 0.8977 | 0.8939 | -0.0038 [-0.0208, +0.0142] |
| reddit:PixelArt | 2,577 | 256 | 0.9663 | 0.9702 | +0.0040 [+0.0000, +0.0082] |
| hf:opengameart | 891 | 157 | 0.9754 | 0.9763 | +0.0009 [-0.0012, +0.0030] |

**Live rows only** (`--live`, 6,436 images, 1,998 not pixel art) is the control
with no retirement in either class, and no source clears zero either way:
spriters +0.0020 [-0.0013, +0.0053], pixilart +0.0091 [-0.0071, +0.0258],
reddit-authors -0.0095 [-0.0430, +0.0215], reddit:PixelArt -0.0053
[-0.0129, +0.0017]. The complete-case gain on spriters has a lower bound of
+0.0074, above the whole live-only interval. A retired row that has every
column can still be stale: it was measured before the `STATS_MAX` cap and
never re-measured. So spriters' gain rides on retired rows too, and it cannot
be credited to file evidence.

**Verdict.** The owner's gate (the worst held-out sources rise, none fall)
fails. The worst source, pixilart, is bounded at +0.014 on complete cases and
+0.026 on live rows, against a held-out gap of 0.16 to the pooled 0.985: under
a tenth and a sixth of what the source costs. The scalars stay out of
`medium.fit`, and § 4g's call is now made on the question it did not ask. As
in § 14ey, the head is limited by its labels, and pixilart's 723 usable labels
are its weakest point.

**The method lesson.** A column is evidence only if every class had the same
chance to have it written. Any feature table that a label-driven `retire`
freezes has to be scored complete-case and against a live-only control, or
the missing value becomes the label.
