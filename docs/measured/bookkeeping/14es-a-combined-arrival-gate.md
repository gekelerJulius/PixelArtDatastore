## 14es. A combined arrival gate ties the label-only head on ranking and wins at the strict end

*2026-09-23, `probes/gate_combined.py` (fit, report, freeze to
`.gate_combined.pkl`) and `probes/gate_deck.py` (the decks).*

The question: does one model over everything known about an image - medium v4,
head77, a logistic head fit on people's answers, a pref ridge, the file
scalars, `image_stats`, pixilart metadata - reject more of the bad arrivals
than the narrow heads, without losing the good ones? The label is a person's
answer only (the rules and the yardstick are in the probe's docstring);
retirements by rule are never a label, so the § 14u circularity is closed.
LightGBM stacked on out-of-fold level-1 heads, folds grouped by variant family.
43,121 rows: 23,929 answered (0.632 bad) plus 19,192 `manual_review` rows as
an optional extra positive, never scored on.

**No deck before this one sampled arrivals**, so `gate_deck.py` dealt 400 cards
uniform over live embedded rows added in the last 14 days with no reject
verdict (`certify:arrivals:uniform`); 393 answered, **0.440 bad** [0.39, 0.49].

| gate | AUC all | after v4 | uniform tier | **arrivals** | bad caught at pref>=4 loss 0.5 / 1 / 2% | same cuts on arrivals: bad caught, keeps lost |
|---|---|---|---|---|---|---|
| medium 1-P(pixel) | 0.7669 | 0.8419 | 0.7579 | 0.7160 | 0.301 / 0.355 / 0.396 | 0.08,0.00 / 0.10,0.00 / 0.22,0.04 |
| head77 | 0.9354 | 0.9001 | 0.8248 | 0.8453 | 0.856 / 0.894 / 0.941 | 0.48,0.07 / 0.58,0.11 / 0.69,0.18 |
| vec head (labels only) | 0.9505 | 0.9296 | 0.8643 | 0.8984 | 0.822 / 0.907 / 0.937 | 0.43,0.03 / 0.57,0.06 / 0.71,0.11 |
| pref ridge | 0.8899 | 0.8583 | 0.7889 | 0.8890 | 0.789 / 0.824 / 0.874 | 0.68,0.13 / 0.77,0.18 / 0.86,0.27 |
| combined | 0.9860 | 0.9448 | 0.8630 | 0.8968 | 0.916 / 0.941 / 0.965 | 0.41,0.01 / 0.55,0.02 / 0.70,0.09 |
| **combined + MR (frozen)** | 0.9859 | 0.9447 | 0.8645 | **0.9013** | 0.931 / 0.944 / 0.968 | **0.48,0.02** / 0.58,0.03 / 0.71,0.08 |

Goods at pref >= 4: n=919. `after v4` is the 6,908 answered after medium v4
froze, where its score is not in-sample. Top features by gain: the vec head
0.31, head77 0.15, contrast 0.10, p_pix 0.07, sat_std 0.05.

Arrivals AUC, paired bootstrap (2,000 resamples), combined minus:

| vs | mean | 95% |
|---|---|---|
| head77 | +0.052 | [+0.020, +0.084] |
| vec head | **-0.002** | **[-0.024, +0.020]** |
| medium | +0.180 | [+0.133, +0.228] |

**Against the label-only vec head it is equivalent on ranking within ±0.024 AUC**
- under half the +0.052 by which the same deck separates it from head77 - so the metadata and scalars add nothing to the *ranking* of arrivals.
Where it differs is the strict cut: at the same pref>=4 loss it loses
**2% of arrival keeps against the vec head's 3% and head77's 7%** for as much
bad. That is ~4 of 220 keeps and cannot be told apart at this n; it is why the
frozen model is the one taken forward but not a result in itself.

What 0.48 caught at 2% lost means: roughly a fifth of arrivals retired. Too
thin to arm - the uniform deck has ~10 cards in any top band - so the second
deck is dealt from the frozen model's own quantiles, § 14en's method: 200,000
arrivals scored (4.41M live embedded arrivals in the window), six bands over
the top 30%, 120 cards each, interleaved (`certify:arrivals:band`):

| band (top %) | 0-5 | 5-10 | 10-15 | 15-20 | 20-25 | 25-30 |
|---|---|---|---|---|---|---|
| P(bad) | 0.973-0.999 | 0.926-0.973 | 0.856-0.926 | 0.769-0.856 | 0.668-0.769 | 0.562-0.668 |

Open: the band answers, which set the cut (TODO entry 96).
