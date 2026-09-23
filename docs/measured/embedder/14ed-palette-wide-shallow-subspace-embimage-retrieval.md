# § 14ed. Palette is a wide, shallow subspace of `emb_image`, and it is what retrieval trips over: removing 64 directions is +0.28 cat@1 (2026-09-20)


`probes/colour_axes.py 20000`, CPU, no card, stored vectors only.

§ 14ec needed a fitted head to name its axes. Colour needs no labels: a
`groups.kind='variant'` family is an exact palette bijection (`variants.py`),
so *everything* that differs inside one is colour by definition. The
within-family residual `V - mean(V)` is a pure colour difference and its top
right singular vectors are the colour subspace. Fit and evaluation use disjoint
families - odd/even in the fixed md5 order, 7,717 and 7,716 - or the subspace
would be fitted on the residuals it is scored on.

Unlike medium, this has a **signed** prediction: `--set variants` scores exactly
these families, so removing colour should *raise* cat@1. It does.

    stored vectors        cat@1 0.5324                              mAP 0.6110
    minus  1 axes (0.007) cat@1 0.5704 (+0.0380 [+0.0354,+0.0408])  mAP 0.6511
    minus  4 axes (0.022) cat@1 0.6619 (+0.1295 [+0.1245,+0.1342])  mAP 0.7369
    minus 16 axes (0.142) cat@1 0.7421 (+0.2097 [+0.2037,+0.2155])  mAP 0.8104
    minus 64 axes (0.526) cat@1 0.8120 (+0.2796 [+0.2731,+0.2858])  mAP 0.8689

(the bracketed number is the share of a unit vector's energy in the removed
subspace; the interval is a paired bootstrap over items.)

**The control is the load-bearing part**, because 64 axes take 52.6% of the
energy with them and "removing directions helps" would explain the whole table.
The same ranks drawn as random orthonormal directions move nothing:

    minus 64 random axes  cat@1 0.5340 (+0.0006 [-0.0003,+0.0015])  mAP 0.6126

Every interval in the control covers zero, at ranks where the fitted axes are
worth +0.04 to +0.28. So it is the *colour* directions, not the dimension
count.

And it is not medium: the kind head of § 14ec reads 0.774 on stored vectors and
0.774 / 0.773 / 0.757 / 0.716 at 1 / 4 / 8 / 64 colour axes removed, against
0.774 / 0.773 / 0.757 / 0.706 for the random control at the same ranks - i.e.
the whole decay is the dimension count, and the colour subspace costs the
medium head nothing distinguishable from noise. Medium (§ 14ec) and colour are
separate flats, and content survives both.

Two things follow.

* **Palette is the dominant confounder in near-duplicate retrieval.** The
  errors the fine-tune in entry 78 was aimed at are largely one linear
  projection away: 0.53 -> 0.81 cat@1 for no training at all. Anything asking
  "find me the rest of this sheet" should search the projected vector.
* Colour is wide where medium is narrow - rank 6 and 1.6% of the energy there,
  no clean cutoff and half the energy here, with the residual spectrum decaying
  smoothly (7.9 6.6 5.8 4.8 4.0 3.7 3.3 3.2 ...). "How many axes" is a
  parameter of the use, not a fact about the space: 16 is 0.14 of the energy
  for +0.21, and past that the return per unit of energy falls off.

Both § 14ec and this are TODO entry 79's foundation - the decoder gets
`V - proj(V)` as a content prior and has no medium or palette signal left to
spend words on.
