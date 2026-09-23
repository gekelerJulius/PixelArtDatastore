# § 14ad. The probe ladder on 110 labelled images: `outline` is real, the other three are not (2026-09-06)


§ 14ab ran the probe on 85 rows and could only say "`outline` is the one that
moves". 25 more images later it resolves, and two of the four columns are now
answered in the other direction as well.

Two things changed in how it is scored, and both matter more than the extra
rows:

* **Folds are grouped by `images.variant_id`.** A recolour of a training image
  landing in the test fold is a memorised answer, not a prediction, and this
  corpus is full of them (§ 13). `outline` came out *higher* under grouping
  (0.696 -> 0.717), so the earlier number was not inflated by leakage - but that
  was luck, not method, and nothing below is ungrouped.
* **Features are standardised.** `dith2.peak` is in the thousands and a
  normalised SigLIP2 vector is not, so one un-scaled column owned the whole L2
  penalty: the 4-feature dither probe scored AUC 0.390 before the scaler and
  0.683 after, on identical inputs.

| attribute | n (excl. `unclear`) | majority | SigLIP2 probe | McNemar vs majority | AUC |
|---|---|---|---|---|---|
| `outline` | 92 | 0.543 | **0.717** [0.614, 0.806] | 29/13, **p=0.020** | **0.789** |
| `viewpoint` (5 classes) | 69 | 0.638 | 0.710 [0.588, 0.813] | 6/1, p=0.125 | - |
| `edges` | 51 | 0.745 | 0.725 [0.583, 0.841] | 1/2, p=1.000 | 0.482 |
| `dither` | 92 | 0.902 | 0.902 [0.822, 0.954] | - | 0.455 |

**McNemar is the test, not the overlapping CIs.** The probe and the majority
classifier are scored on the same rows, so their unpaired intervals overlap by
construction - § 14ab read that overlap as "nothing is established" and for
`outline` that was the wrong reading. The paired count is 29 rows the probe gets
right and majority gets wrong against 13 the other way.

**The learning curve says `outline` is finished, not starving.** Same CV at
growing n, 20 subsamples each:

| n | `outline` | `viewpoint` | `edges` |
|---|---|---|---|
| 30 | 0.692 +-0.091 | 0.625 +-0.072 | 0.710 +-0.076 |
| 45 | 0.689 +-0.082 | 0.678 +-0.048 | 0.722 +-0.035 |
| 60 | 0.707 +-0.040 | 0.667 +-0.039 | - |
| 75 | 0.698 +-0.034 | - | - |
| all | 0.717 | 0.690 | 0.725 |

Flat from n=30. **§ 14ab's "~120 labels to resolve `outline`" was answered by 92
and the extra ones would not have bought accuracy** - they bought the *test*,
not the classifier. A linear probe on frozen SigLIP2 tops out near 0.72 here;
past that the representation is the limit, not the key, and the next lever is a
different feature (`emb_naflex`, the entry-1 fine-tune) rather than more cards.

**`edges` and `dither` are not weakly sighted, they are blind.** Both SigLIP2
AUCs are *below* 0.5 on their minority class (0.482, 0.455) - the semantic
embedding does not encode "did the artist anti-alias" or "is this dithered" at
all, which is unsurprising: it was trained to be invariant to exactly that. For
`dither` the deterministic features remain the only signal and § 14ab's ranking
holds on the larger key (`checker_ms` AUC 0.772, `quarter` 0.754, `specks`
0.701, `peak` 0.408 - `peak` is worse than a coin and its FFT idea is dead).

**wd-tagger tags are worth nothing here.** A one-hot over every tag on >=3 of
the labelled images (39 features for `outline`) scores 0.554 against a 0.543
baseline, McNemar 23/22. Ungrouped it looked like 0.652 - the entire apparent
signal was variant leakage, which is the cleanest demonstration of why the
grouping went in. Rung two of the ladder is retired.

**What `dither` needs is positives, not rows.** 9 of 92 at a ~10% base rate
means 300 more random cards buys ~30, and the recall CI stays +-20pp. The deck
is uniform-random by construction; ranking a sample by `checker_ms` and labelling
the top of that list is the same labour spent where the positives are. That is a
biased sample and cannot produce a base rate - it can produce a *threshold*,
which is what entry 32 actually wants.

Repro:

```bash
env PYTHONPATH=$PWD .venv/bin/python probes/probe.py
```
