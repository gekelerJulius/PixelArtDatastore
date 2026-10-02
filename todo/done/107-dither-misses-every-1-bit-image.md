## 107. `stats.dither` scores every 1-bit image 0

* **Status quo** - `dither.of` counts 2x2 checkerboard windows, but only those
  whose two colours are within `dither.NEAR` (120, |dRGB|_1). That limit stops
  a chequered floor tile in a 64-colour image from counting as dither. In a
  1-bit image, though, black against white is the only checkerboard there can
  be, so all 14,236 live dark+light two-tone images score 0, however much
  shading they carry. `probes/onebit.py` finds the dithered ones by another
  route: 1,186 images, about 27 of a random 32 correct by eye. They are tagged
  `image_facts` `onebit`, and /images filters them with "1-bit dithered".
* **Improvement** - make the limit depend on the colour count: no limit at
  2-4 colours, NEAR from some palette size up. An optional second change counts
  only 3x3 checker patches, so a 1px diagonal outline no longer counts.
  **Yardstick:** AUC on the human `dither` deck must not drop past -0.005,
  and on a low-colour deck the change must credit the dithered images and not
  the outlines.
* **Code ready** - partial. `probes/dither_ncol.py` scores every policy from a
  single decode. `deal` writes the low-colour deck. The change to `dither.of`
  is not written.
* **Time** - ~20 min of labelling and ~1h of code. After that, a re-measure of
  `stats.dither` (~15h CPU) and a refit of whatever reads it, which is the
  owner's call.

**2026-10-01 - the existing deck cannot see the change.** It has 694 labelled
images (330 dithered), and only 19 of them have 4 colours or fewer. Every
policy ties the current rule:

| policy | AUC | minus now [95% CI] |
|---|---|---|
| NEAR=120 (now) | 0.895 | |
| no limit | 0.894 | -0.001 [-0.007, +0.006] |
| <=4 free, 120 from 16 | 0.891 | -0.003 [-0.007, +0.001] |
| <=4 free, 120 from 64 | 0.890 | -0.005 [-0.009, -0.000] |
| 3x3 patches, NEAR=120 | 0.881 | -0.014 [-0.030, +0.002] |
| 3x3 patches, no limit | 0.885 | -0.010 [-0.026, +0.006] |

The interval for "no limit" is ±0.007, so on the images the deck holds the
limit is worth less than that. But the deck says nothing about the images the
change is for. `dither_ncol.py deal` therefore writes 100 cards to the
`/label` worklist from a 20,000-image md5 sample of live 2-4-colour stills. The
draw is stratified by where the rules disagree: onebit 25, credited only by 3x3
patches 25, "outline-like" (2x2 windows but no 3x3 patch) 25, credited now 15,
zero 10. Each card's cell is kept in `scratchpad/dither_lowcol-deck.json`, so
the tally can weight each cell back to its share of the population.

The 20,000 sample split onebit 110, credited only by 3x3 patches 2,305,
outline-like 12,028, credited now 1,696, zero 3,861 (all at <=4 colours).

Left: the owner answers the cards (`/label?q=attrs&focus=dither`), then tally
the policies on them and propose the change to `dither.of`.

**2026-10-02 - the owner's answers pick the rule** (`dither_ncol.py tally`).
94 of the 100 cards were answered (6 unclear) and 23 were dithered: onebit
15/19, credited only by 3x3 patches 8/25, outline-like 0/25, credited now 0/15,
zero 0/10. So every image today's rule credits at <=4 colours is a false
positive, and so is every image that only the 2x2 no-limit rule adds. AUCs are
weighted back to the 2-4-colour population; the bootstrap resamples within
each cell:

| policy | low-colour AUC | dithered credited | not dithered credited |
|---|---|---|---|
| NEAR=120 (now) | 0.456 | 0% | 9% |
| no limit (2x2), any palette split | 0.933 | 100% | 80% |
| 3x3 patches, no limit | 0.990 | 99% | 11% |

The palette-size taper never mattered. At <=4 colours every split gives the
same scores, so the 2x2-versus-3x3 choice is what counts. 3x3 everywhere costs
the old deck -0.010 [-0.026, +0.006], so the proposal is a **hybrid**: 3x3
patches with no limit at <=4 colours, and today's rule above that. On the
original 694 cards it ties at **-0.000 [-0.001, +0.000]** against the -0.005
floor. On the low-colour deck it is +0.534 [+0.518, +0.543].

**Written into `dither.of`** (`FEW = 4`). It matches the probe's hybrid score
on all 100 deck images, and it costs 7.38 against 7.32 ms/img on 400 live
images: `getcolors` gives up at the fifth colour. From now on, new rows are
measured with it.

**Stored rows re-measured** (2026-10-02, `probes/dither_ncol.py rescore`).
`true_colors` is counted on RGBA at full size, and `dither.of` reads RGB after
a NEAREST shrink. Both steps only drop colours, so a row above 4 can still take
the new branch: 6 rows in an 8,000-row sample at 6-256 colours did, at up to 30
colours. The pass therefore covered every live row at <=32 true colours:
**4,714,950 read, 64,806 scores moved**, about 80 minutes on the CPU. Roughly
about 49,700 of the moves were at <=4 colours and 14,500 at 5; from 6 colours
up it found about 640 (read off the 20,000-row progress lines).

**Confirmation deck dealt** (`dither_ncol.py bands`, `/label?q=attrs&focus=dither`).
A fresh 20,000-row sample at <=4 colours, scored with the new rule: 20 cards at
score 0 and 20 from each positive quartile (cuts 0.0001, 0.0005, 0.0047).
`tally2` scores it once answered. Left: that tally, and refitting whatever reads
`stats.dither`, which is the owner's call.

**2026-10-02 - the bands deck confirms it and the entry is closed (§ 14gn).**
96 cards answered, 29 dithered. Weighted to the population, the shipped rule
reads AUC 0.977 against 0.576 for the old rule (+0.401 [+0.298, +0.504]).
Score 0 held 0/20 dithered. Precision rises by quartile from 0.11 to 0.70, so
a reader must not treat > 0 as a tag. Refitting what reads `stats.dither`
stays the owner's call.

**2026-10-03 - the reject gate needs no refit.** `reject.py` is the one reader
of `stats.dither` as a value, through its frozen LightGBM. On 6,000 live rows
at <=5 true colours with dither > 0, p with the stored score against p with
dither = 0 (what the old rule gave most of them) moves by 0.015 on average
(p95 0.043). Across the cuts, 106 rows fall under and 7 rise over, so the
change retires fewer, not more. The deck sampler's `bdi` bin already reads the
score as a rank (log bins).
