# § 14dl. Entry 37's kill-gate: `emb_pixel_img` moves one threshold, pushes recolours toward the veto, and changes no per-image head (2026-09-15)


Every cut calibrated on SigLIP2 cosines, re-read on both towers by the method
that set it; the siglip2 column is the check that the method reproduces the
shipped number. Nothing written to the store's tables. Embeds are fresh
`pixel_img` forwards on the sets below (27.7-55.4 img/s including model load;
not a throughput figure - § 14v's 61.5 img/s is).

**`align.GATE` (0.109)** - own caption against another image's from the same
set, balanced-accuracy optimum, the lower of the two sets
(`probes/pixel_img_gate.py`):

| set | tower | n | AUC | optimum (bal. acc.) |
|---|---|---|---|---|
| pixelgpt | siglip2 | 500 | 0.9993 | 0.1275 (0.992) |
| pixelgpt | pixel_img | 500 | 0.9994 | 0.1292 (0.988) |
| gt:knownworld | siglip2 | 143 | 0.9371 | **0.1151** (0.872) |
| gt:knownworld | pixel_img | 143 | 0.9384 | **0.1051** (0.872) |

The method gives 0.1151 on siglip2 against the shipped 0.109 - the same
neighbourhood, set on 143 images - and 0.1051 on pixel_img: a cutover moves
`GATE` down by about 0.01 at unchanged separation.

**`attrs.ARTIST_GATE` (0.148)** - does the artist's text name the hand-written
subject: 123 images, 46 that do. siglip2 AUC 0.7397, optimum 0.1993 (0.718);
pixel_img AUC 0.7425, optimum 0.1708 (0.709). Precision at the shipped cut
0.471 / 0.463 against 0.158 / 0.195 below it. **The method does not reproduce
0.148 on this set** (0.199), so at n=123 the optimum is noise and neither
tower's number is a recalibration; the AUCs are equal.

**`neighbors.FLOOR` (0.15)** - no labels left, carried as a quantile: the share
of labelled images whose 16th neighbour is below 0.15 is **0.0000 on both
towers**, so the carry is degenerate (the 0.3538 it printed is just the minimum)
and the cut binds nowhere on the labelled set with either tower.
**`groups.SHEETNESS_MIN` (0.02)** - share below 0.4165 on siglip2, carried to
**0.0181** on pixel_img: a stand-in, not a calibration (the 118 hand-checked
sheets were never stored).

**`dupes.VETO` (0.99)** - `probes/dupes_sep.py --pop proved --heldout`, 600
proved pairs on 998 images:

| tower | copy p50 | recolour p25 / p50 / p75 | different p50 | AUC copy vs recolour |
|---|---|---|---|---|
| siglip2 | 1.00000 | 0.93772 / 0.96094 / 0.97927 | 0.66979 | 0.9897 [0.9793, 0.9976] |
| pixel_img | 1.00000 | 0.97128 / **0.98295** / 0.98967 | 0.63968 | 0.9882 [0.9745, 0.9995] |

Exact relation against not is 1.0000 on both. Copy-against-recolour separation
is unchanged within +-0.012. What moves is placement: **pixel_img pulls the
median recolour to 0.983 and its upper quartile to 0.9897, a hair under the
veto**, where siglip2's upper quartile is 0.979. The share of recolours at or
above 0.99 on either tower is not printed by the probe, only that it is under a
quarter on pixel_img. `VETO` would need re-reading before a cutover, not
carrying.

*Corrected by § 14dn: `--pop proved` ignored `--heldout`, so these recolours
were mostly families pixel_img trained on. Held out (230) the median is
0.98293 and the placement stands; 25.7% sit at >= 0.99 against siglip2's 12.6%.*

**The per-image heads** - entry 51's harness with the vectors *replaced*
(`probes/multitask.py --extra pixel_img_labelled.npz --replace`; folds and the
near-copy exclusion still on SigLIP2, so the rows are identical), paired
against the SigLIP2 run by `probes/multitask_compare.py`, three seeds:

| task | lgbm | stack | solo MLP | shared MLP |
|---|---|---|---|---|
| reject (AUC) | +0.0001 [-0.0017, +0.0017] | +0.0001 [-0.0015, +0.0016] | -0.0011 [-0.0037, +0.0016] | -0.0015 [-0.0037, +0.0006] |
| pixel art (AUC) | -0.0001 [-0.0006, +0.0004] | -0.0002 [-0.0007, +0.0004] | -0.0001 [-0.0017, +0.0014] | +0.0003 [-0.0004, +0.0010] |
| kind | +0.0055 [-0.0131, +0.0264] | +0.0064 [-0.0154, +0.0293] | +0.0111 [-0.0140, +0.0364] | +0.0112 [-0.0131, +0.0374] |
| outline | -0.0098 [-0.0539, +0.0344] | -0.0163 [-0.0572, +0.0262] | -0.0098 [-0.0425, +0.0229] | -0.0033 [-0.0458, +0.0392] |
| viewpoint | +0.0152 [-0.0203, +0.0520] | +0.0152 [-0.0215, +0.0520] | +0.0089 [-0.0241, +0.0406] | +0.0279 [-0.0089, +0.0672] |
| dither | -0.0012 [-0.0169, +0.0156] | +0.0000 [-0.0152, +0.0152] | -0.0070 [-0.0259, +0.0115] | -0.0111 [-0.0304, +0.0070] |
| edges | +0.0108 [-0.0153, +0.0370] | +0.0013 [-0.0223, +0.0255] | -0.0025 [-0.0293, +0.0236] | +0.0045 [-0.0217, +0.0319] |

On reject and pixel art this is **an equivalence**: within +-0.0017 and
+-0.0007 AUC, a fortieth and a hundredth of § 4g's held-out-source cost. On the
SEEN four it is blind at +-0.02 to +-0.05. Edges inside `reddit:PixelArt`: the
lgbm reads 0.573 on 235 against 0.557 on siglip2 and a 0.570 majority - three
cards.

**What a cutover buys and costs, on this gate:** no head, no retrieval
(§ 14bg) and no text gate gets better; the one win stays § 14bg's duplicate
cosine, and it arrives with a `VETO` that now sits on the recolour
distribution. The cost is ~6.1h of card for the image table plus re-reading
`GATE` (~0.105), `VETO` and `SHEETNESS_MIN`. Not wired; the owner's call.
