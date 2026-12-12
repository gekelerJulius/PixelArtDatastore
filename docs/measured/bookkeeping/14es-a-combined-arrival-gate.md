# 14es. A combined arrival gate ties the label-only head on ranking and wins at the strict end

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
- under half the +0.052 by which the same deck separates it from head77 - so the metadata and scalars add nothing to the
  *ranking* of arrivals.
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

### Look one: the band read-out, and the cut the owner took

`probes/gate_bands.py`, 2026-09-23: all 720 answered (`:notpix` is bad, the
latest verdict per card counts). Per band, entry 43's one-sided 95% bound;
cumulative from the top, § 14en's stratified normal approximation (equal 5%
weights); bad caught and keeps lost as shares of all arrival bad / good, off
the uniform deck's 0.440; pref>=4 lost from the out-of-fold `combined + MR`
score at the band's p edge, because the band cards carry no pref answer.

| band (top %) | bad | lb95 | p >= | cum. prec | lb95 | bad caught | keeps lost | pref>=4 lost |
|---|---|---|---|---|---|---|---|---|
| 0-5 | 112/120 = 0.933 | 0.883 | 0.973 | 0.933 | 0.896 | 10.6% | 0.6% | 0.1% |
| 5-10 | 107/120 = 0.892 | 0.833 | 0.927 | 0.912 | 0.883 | 20.7% | 1.6% | 0.2% |
| **10-15** | **104/120 = 0.867** | 0.805 | **0.857** | **0.897** | **0.871** | **30.6%** | **2.8%** | 0.3% |
| 15-20 | 102/120 = 0.850 | 0.786 | 0.770 | 0.885 | 0.862 | 40.2% | 4.1% | 0.3% |
| 20-25 | 86/120 = 0.717 | 0.641 | 0.669 | 0.852 | 0.828 | 48.4% | 6.6% | 0.8% |
| 25-30 | 81/120 = 0.675 | 0.598 | 0.563 | 0.822 | 0.799 | 56.1% | 9.5% | 1.1% |

**No band clears 0.95, the top one included** - the frozen p of 0.973-0.999
reads 0.933, so the booster is overconfident at its top and only its rank is
worth quoting, as with head77. Unlike head77's top (0.99+ for its first 1%),
this gate's precision is flat at 0.85-0.93 over the whole top 20% and then
drops to 0.72, so there is no clean edge: a cut here is a price, not a
certification. The 8 keeps in the top band are 7 spriters, 1 pixilart.

The owner took **the top 15%, p >= 0.856** (the look's band floor), on the
same day: 31% of arrival bad for 2.8% of arrival keeps. Stored as
`reject.CUT`, a p and not a share, because the share moved within hours: the
look-two sample, drawn nine hours later from the same 14-day window, put
p >= 0.856 at **20.3%** of arrivals (7.6 / 6.9 / 5.8% in the three ranges),
where look one had it at 15%. The window's source mix moves faster than a
deck is answered, so a cut stated as a quantile would drift with it.

Look two is dealt by look one's p ranges, not quantiles - 360 cards,
`certify:arrivals:band2`, seed `gate3` - and `gate_bands.py
certify:arrivals:band2` reads it. The stage (`pad/reject.py`, pipeline `reject`)
scores in shadow until it confirms.

Two things found on the way. `score()` ran 862 rows/s, and the whole of that
was `suspects.vectors`' IN form (~870 ids/s); through `suspects.fetch`'s range
scan the model half is 1,942 rows/s on a 20k chunk (6.7s fetch, 3.6s features
and model). In the stage, beside the running pipeline, a chunk was 57.5s: 26s
of it the 20k-row `executemany` that stamps `reject_p`, which as one
`UPDATE ... FROM unnest()` is gone - **~20s a 20k chunk, ~1,000 rows/s**, so
the 6.56M corpus is ~1.8h of `vec` lane and a day's arrivals are minutes. And 5
of the 720 cards score differently now, by up to 0.65: all five were re-cleaned
hours after the deal, which drops the vector and the stats they were scored on
- so `clean` now clears `reject_at` with `measured_at`.

## Look two: the cut does not hold

All 360 answered on 2026-09-23, 13:58-14:05 (`gate_bands.py
certify:arrivals:band2`):

| range | n | bad | lb95 |
|---|---|---|---|
| p 0.973-1.0 | 120 | 0.708 | 0.633 |
| p 0.926-0.973 | 120 | 0.733 | 0.659 |
| p 0.856-0.926 | 120 | 0.708 | 0.633 |

Cumulative at p >= 0.856: **0.717 (lb 0.678)** against look one's 0.897 over
the same three ranges, a gap of 0.18 at z ~6 - not the draw. It is flat: the
top range reads no better than the third, where look one fell 0.933 -> 0.867.
At 0.717 the cut would cost 10.3% of arrival keeps, not 2.8%.

It is not the arrivals: look two was drawn from the same added days, and both
sources fell - pixilart 0.889 -> 0.811, **spriters 0.899 -> 0.614**, which is
most of the gap. Nor the page: every verdict is its own keystroke (no
same-second bursts over 3), and every card answered twice was a correction
(56 of 56 flipped). What differs is the keeps. Look one's 15 spriters keeps
were whole sheets (median long side 1,658px, 22.6k colours); look two's 68 are
mid-sized (534px, 13.0k colours), the size look one rejected (201-256px
median for the bads of both). Look two was answered at 1.3s a card against
look one's 2.1s. Whether the standard for mid-sized spriters images moved
between the two sessions, or look one under-drew them, these cards cannot
say; the gate stays in shadow.
