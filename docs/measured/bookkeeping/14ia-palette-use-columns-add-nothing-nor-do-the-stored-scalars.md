# § 14ia. How a file uses its colours adds nothing to either gate, and neither do the scalars already stored (2026-10-11)

§ 14hz said the colour count is two measurements in one number. `pad/palette_use.py`
splits it into fourteen columns (coverage counts `c50`-`c99`, `top16`/`top64`,
`fringe`, `q5`, colours per 8x8 tile, run lengths, semi-transparency) and
`probes/palette_features.py` asks the kill-gate question on the labelled rows
before any column or re-measure: both models refit out of fold by family, with
and without them. LightGBM on the CPU - its OpenCL build was 12.1s against 6.9s
on 8 cores for the same fit, and the wheel has no CUDA learner.

Only rows whose file is on disk, in every arm (a missing column would be a
label): 24,508 of 52,102. Paired bootstrap, 2,000 draws.

**The first medium run was § 14fa's leak again.** It left a missing stored
scalar to LightGBM and read **+0.0089 [+0.0074, +0.0105]** AUC for the stored
scalars, which this section first reported as the refit to make. On its 11,418
rows the `measure` columns were missing on 0.4% of the pixel art and 7.8% of
the rest, and `sheet` on 0.6% against 25.8%: a person's "not pixel art" retired
the row before the stage reached it, so the NaN was the label. The palette
columns were never part of it - the probe reads them off the file for every
row. Redone as § 14fa prescribes, without `sheet` and on complete cases:

**Medium, P(pixel art)** - 10,885 answered rows with every scalar, v4's
prompts; `caught` is the not-pixel-art under the cut that loses 5% of true
pixel art (196 rows):

| arm | AUC | log loss | caught |
|---|---|---|---|
| vector (deployed) | 0.9599 | 0.2432 | 0.935 |
| + palette | 0.9607 | 0.2380 | 0.945 |
| + stored scalars | 0.9611 | 0.2376 | 0.930 |
| + stored + palette | 0.9614 | 0.2370 | 0.922 |

* Palette over the vector: AUC **+0.0008 [-0.0002, +0.0019]**, log loss -0.0052
  [-0.0082, -0.0024]; over the stored scalars +0.0003 [-0.0007, +0.0012].
* The stored scalars (`reject.SCALARS` + `STATS` less `sheet`, alpha, lossy,
  aspect, bytes per pixel; no source): AUC **+0.0012 [+0.0002, +0.0023]**, a
  seventh of the leaked figure, log loss -0.0057 [-0.0084, -0.0029]. `caught`
  moves for neither within what 196 true rows can see ([-0.029, +0.022] and
  [-0.054, +0.028]).
* Live rows only (5,552; 1,270 not pixel art; no retirement in either class):
  stored +0.0017 [+0.0003, +0.0031], palette +0.0012 [-0.0002, +0.0026], both
  together +0.0013 [-0.0002, +0.0029]; no log-loss gain clears zero.
* A second-stage booster on the head's p is no better with the stored scalars
  (+0.0004 [-0.0006, +0.0014]) and worse with palette, -0.0015 [-0.0026, -0.0005].
* One column alone: `top64` 0.793 against `true_colors` 0.798 and `n_colors`
  0.794. Cleaner to the eye, not more separating.

**On a source the head never saw** (`probes/medium_loso.py` re-run on today's
17,501 complete-case labels, § 14fa's test): the head's three worst sources are
spriters 0.8551 -> 0.8640 (**+0.0090 [+0.0069, +0.0110]**), reddit:gamedevscreens
+0.0040 [-0.0048, +0.0122] and reddit:IndieDev -0.0029 [-0.0098, +0.0037];
pixilart -0.0008 [-0.0058, +0.0043]. Live only, spriters is **-0.0002 [-0.0039,
+0.0035]** and nothing moves but reddit:PixelArt, +0.0025 [+0.0002, +0.0053] on
0.9804. So spriters' gain rides on its retired rows as it did in § 14fa (stale
columns from before the `STATS_MAX` cap), and § 14fa's verdict holds with 40%
more labels: the upper bound pooled is +0.0023, a fortieth of the 0.10 a
held-out source costs the head.

**Reject, `gate_five.py`'s binary recipe** - 19,202 scored rows with a file,
cut where 1% of the 4-5s are lost:

| arm | AUC 1-2 v 4-5 | ret 1 | ret 2 | ret 3 | ret 4 | ret 5 |
|---|---|---|---|---|---|---|
| deployed recipe | 0.9951 | 94.3% | 57.0% | 9.4% | 1.7% | 0.1% |
| + palette | 0.9952 | 95.0% | 59.7% | 11.0% | 1.6% | 0.1% |

AUC +0.0001 [-0.0001, +0.0003]; 1-2 retired **+0.0098 [-0.0079, +0.0204]**, at
most two points on 90. The best palette column is 31st of 64 by gain (`q5`,
0.4%). Dropping the file-less rows from the fit costs the recipe nothing
(94.4% / 57.4% with them).

**Not adopted, either set**: no `image_stats` column, no corpus re-measure, and
no stored scalar in `medium.fit` - its comment at `EXTRA_PROMPTS` stays right.
`pad/palette_use.py` stays as the probe's reader. The reject gate does read the
stored scalars with missing values left in; both of its arms above do, so the
palette difference is unaffected, but its out-of-fold levels on retired rows
carry the same pattern and have not been re-read complete-case.

**The purged files** (owner, same day). Of the 27,594 rows without one:
24,225 are sheet cells, and no cell file survives anywhere (0 live). For 600
labelled cells whose parent is on disk, a plain grid crop at `meta.cell`
= [row, col] has the row's size and colour count in **566 = 0.943 [0.922,
0.960]** - pixels, not the row's bytes. About 2,276 of the 7,541 labelled cells
have a parent on disk; the other parents were purged too (4,251) or have no
row (1,072). `pad refetch` brought back 44 labelled files (37 urls of 132
harvested, the rest from the HF zips). 272 PixelGPT test files are gone from
the dataset directory and have no url. The 2,636 opengameart rows of the
manual_review sample are in the HF cache but `refetch` reads labelled rows only.
