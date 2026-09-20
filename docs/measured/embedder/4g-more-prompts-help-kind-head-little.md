# § 4g. More prompts help the kind head a little; the file scalars help neither (2026-09-14)


After the v1 deck: 5,645 labelled, 937 not pixel art, 497 with a kind
(`probes/medium_features.py`). 122 prompts = notpix's 24, every kind name,
one-liner and example in `attrs.MEDIA_MEANS`, and 36 hard cases. The 35
scalars are `outliers.AXES` plus `pixel_scale`, native size, `true_colors`,
`was_lossy`, `aa`, `dither`, `sheet`, format and aspect. Paired bootstrap 95%
against v1's features:

| features | P(pixel art) AUC, family folds | kind balanced acc., logistic |
|---|---|---|
| 24 cosines + vector (v1) | 0.9870 | 0.708 |
| 122 cosines + vector | 0.9871 [-0.0004, +0.0011] | 0.721 [-0.002, +0.034] |
| 24 cosines + vector + scalars | 0.9875 [-0.0000, +0.0014] | 0.706 [-0.019, +0.029] |
| 122 cosines + vector + scalars | 0.9869 [-0.0003, +0.0013] | 0.727 [+0.000, +0.040] |

The binary head is equivalent within +-0.0024 AUC on every set, a tenth of
what a held-out source costs it (r/IndieDev 0.919 vs 0.987 pooled). Per held
out source the scalars moved r/gamedevscreens 0.886 -> 0.904 in one set and
not in the other, so one fit each is noise. On the kind head the scalars'
share over 122 prompts is +0.006, inside the seed spread (0.707-0.729): they
stay out, since they would put a join over two tables on every scored chunk.
The prompts stay in - free once frozen. A logistic over the vector could
already form any cosine, so what they add is a prior through the scaler, not
information. LightGBM as the kind head: 0.712 on 122 + vector, no better.

What moved the kind head was labels: 0.632 -> 0.708 on identical features,
from the v1 deck. Weakest still: vector/flat 7/19, screenshot 22/38, digital
painting 21/36.
