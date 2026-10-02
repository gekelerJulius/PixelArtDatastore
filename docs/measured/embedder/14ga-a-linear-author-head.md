## 14ga. A linear author head: +0.024 mAP@10 on pixilart, +0.057 on reddit, and it does not cross sites

`probes/author_space.py`, entry 109, 2026-10-02, on CPU. Within-class
whitening (Sw shrunk by 0.1 of its mean eigenvalue) and then the top
between-class directions, fit on authors that are not held out, on
`image_author`'s labels, one image per group. The shrinkage and the rank were
picked on a tenth of the *training* authors; the eval sets were scored once.
Intervals are a bootstrap over authors.

| eval set | images / authors | SigLIP2 | head | difference |
|---|---|---|---|---|
| frozen (pixilart held-out, raw labels) | 12,205 / 1,500 | 0.2471 | 0.2712 | **+0.0240 [+0.0186, +0.0289]** |
| cleaned (same rows, reposts out) | 12,183 / 1,500 | 0.2474 | 0.2712 | +0.0238 [+0.0185, +0.0292] |
| reddit held-out, pixilart head | 12,968 / 1,612 | 0.4158 | 0.4235 | +0.0077 [+0.0019, +0.0135] |
| reddit held-out, reddit head | 12,968 / 1,612 | 0.4158 | 0.4724 | **+0.0566 [+0.0499, +0.0631]** |

* **The head is worth two thirds of VISReg's stack** (+.037 [+.033, +.041],
  entry 98) for two eigendecompositions and no card. Rank 64 on pixilart
  (19,736 authors, 162,132 images), rank 128 on reddit (14,550 and 116,826);
  the full-rank whitening, in a first grid the script no longer carries, was
  *worse* than SigLIP2 on the dev authors (0.195 against 0.208), so the gain
  is the rank cut and not the whitening.
* **It does not transfer.** The pixilart head keeps 14% of what a reddit-fit
  head gains on reddit (+0.008 of +0.057). "Author directions" are site
  directions to a large part, which is why the fit is per source.
* **Cleaning the labels does not move the yardstick**: 22 of 12,205 frozen
  rows were proved reposts and SigLIP2 goes 0.2471 -> 0.2474. The frozen set
  and the cleaned one are interchangeable at this resolution; what the copy
  rule cannot see (several hands on one account) is the hand deck's number.

### Same handle on two sites (`probes/author_merge.py score`)

777 handles are a person on two site families with a live image on both
(617 of them pixilart-reddit). Scored by the cosine of the two centroids
against a null of the same keys paired with the next handle's:

| space | candidates p50 | null p50 | null p95 | AUC | candidates above null p95 |
|---|---|---|---|---|---|
| SigLIP2 | 0.794 | 0.746 | 0.877 | 0.633 | 24.6% |
| pixilart head | 0.917 | 0.889 | 0.950 | 0.647 | 26.9% |
| reddit head | 0.854 | 0.823 | 0.915 | 0.622 | 25.1% |

The three spaces are within 0.025 AUC of each other and none has an interval,
so this ranks nothing; the pixilart head is used because one had to be. The
AUC is against a mixture (an unknown share of same-handle pairs are two
people), so it is a floor on separation and not an accuracy. **About a quarter
of the candidates stand clear of the null** - the excess over the 5% the null
itself puts there is ~20%, a floor on how many same-handle pairs are one
person. Which ones, and whether any cut meets the owner's bar (95% upper bound
of wrong merges <= 5%), is 150 cards in the hand deck; `apply` writes the
alias rows from them. No merge has been written.
