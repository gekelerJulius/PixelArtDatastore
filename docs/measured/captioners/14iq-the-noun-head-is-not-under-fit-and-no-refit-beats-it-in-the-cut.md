# § 14iq. The noun head is not under-fit, and no refit of it beats the stored one in entry 140's cut (2026-10-13)

§ 14ib and § 14ic closed every decoder on top of the noun head and left
entry 140's (c) as "a better fit of the head itself". The head as stored
(`content_heads.fit`) is 300 full-batch Adam steps from zero: its biases
never arrived (§ 14ib) and nothing said its weights had. `probes/noun_refit.py`
refits the same 1152 x 2,000 linear layer on the same rows to the end -
minibatches of 4,096, the bias started at each noun's training log-odds,
stopped when the held-out tail's loss has not improved for three epochs - and
reads it where the stored one is read. CPU only, cores 8-19 beside the
pipeline, no file opened.

* **stored** - `content_heads`' plain arm, the head in entry 140's cut.
* **weight**, **cap 50k**, **vlm 50k** - the other stored fits: agreement as
  a sample weight, and `content_distill`'s two on its 50k asked rows (caption
  label; qwen3-vl's P(yes)). **stored + vlm** is their mean logit.
* **long** - the refit on the 200k caption-labelled rows: stopped at epoch 25,
  held-out loss 20.29 -> 18.13 a row.
* **long vlm** - the refit on the 50k P(yes) rows: epoch 89, 26.90 -> 19.84.
* **rate out** - a refit less each noun's training log-odds, since a converged
  bias is the caption rate. **long + long vlm** is the mean of the two with
  the rate out.

A training row whose vector is a deck image's (cosine >= 0.99999; the 200k
cache kept no ids) is dropped from the refits: 331 of 200,000 and 30 of
49,998. The stored arms were fit before the decks grew and saw them.

## The owner's content deck

5,754 chips on 717 images, 2,847 present; § 14ib's two rulers, each difference
paired against stored and bootstrapped over images.

| arm | within one image | against stored | same noun across images | against stored |
|---|---|---|---|---|
| stored | 0.8635 | | 0.8071 | |
| weight | 0.8470 | -0.0166 [-0.0213, -0.0118] | 0.7942 | -0.0129 [-0.0218, -0.0038] |
| cap 50k | 0.8591 | -0.0045 [-0.0087, -0.0002] | 0.8047 | -0.0025 [-0.0097, +0.0054] |
| vlm 50k | 0.8788 | +0.0151 [+0.0092, +0.0212] | 0.8378 | +0.0306 [+0.0204, +0.0408] |
| long | 0.8767 | +0.0131 [+0.0052, +0.0203] | 0.8073 | +0.0001 [-0.0068, +0.0074] |
| long vlm | 0.8890 | +0.0255 [+0.0172, +0.0339] | 0.8405 | +0.0333 [+0.0228, +0.0438] |
| stored + vlm | 0.8758 | +0.0121 [+0.0075, +0.0167] | 0.8294 | +0.0222 [+0.0148, +0.0296] |
| long, rate out | 0.8520 | -0.0116 [-0.0202, -0.0031] | 0.8073 | as long: a per-noun shift |
| long vlm, rate out | 0.8758 | +0.0123 [+0.0047, +0.0200] | 0.8405 | as long vlm |
| long + long vlm | 0.8775 | +0.0141 [+0.0070, +0.0220] | 0.8351 | +0.0279 [+0.0189, +0.0367] |
| long vlm less vlm 50k (the fit alone) | | +0.0104 [+0.0030, +0.0180] | | +0.0027 [-0.0029, +0.0080] |

**Across images the fit was already there.** Converging the caption-label
head moves the same-noun ruler by +0.0001 [-0.0068, +0.0074], and converging
the P(yes) head by +0.0027 [-0.0029, +0.0080]: the bound is 0.007-0.008, about
a fifth of the +0.033 that changing the *label* from the caption to qwen3-vl's
answer is worth on the same ruler. 300 steps had the weights; what the head
lacks across images is a better label, not more steps.

**Within an image the gain is the bias.** `long` is +0.013 and its P(yes) twin
+0.010 over its stored fit, and taking the rate back out of `long` leaves it
at -0.012: the lift is the per-noun offset a converged fit learns jointly with
its weights. § 14ib measured the opposite sign, -0.032, for the caption rate
added post hoc to the *stored* weights. Both are measured; the difference is
that here the weights were fit around the offset. Not reconciled further.

## Entry 140's deck, where the cut lives

1,245 in-vocabulary chips of the captions' own nouns on 103 images, 367
absent. Pooled AUC of present over absent, alone and as `arm + 4 x judge`
(the score `caption_invented.cut` is placed on), bootstrapped over images and
paired against stored; then the share of absent nouns among those kept when
the cut keeps 0.80 of the present ones.

| arm | AUC alone | against stored | AUC arm + 4 judge | against stored | absent among kept |
|---|---|---|---|---|---|
| stored | 0.7731 | | 0.8245 | | 0.138 |
| weight | 0.7594 | -0.0137 [-0.0206, -0.0064] | 0.8181 | -0.0063 [-0.0112, -0.0017] | 0.145 |
| cap 50k | 0.7687 | -0.0044 [-0.0113, +0.0021] | 0.8221 | -0.0024 [-0.0061, +0.0011] | 0.150 |
| vlm 50k | 0.7821 | +0.0092 [-0.0018, +0.0204] | 0.8184 | -0.0062 [-0.0146, +0.0027] | 0.146 |
| long | 0.7696 | -0.0035 [-0.0193, +0.0112] | 0.8117 | -0.0132 [-0.0270, -0.0001] | 0.154 |
| long vlm | 0.7829 | +0.0102 [-0.0066, +0.0265] | 0.8125 | -0.0121 [-0.0264, +0.0017] | 0.151 |
| stored + vlm | 0.7820 | +0.0090 [+0.0012, +0.0169] | 0.8224 | -0.0021 [-0.0078, +0.0036] | 0.144 |
| long, rate out | 0.7470 | -0.0266 [-0.0503, -0.0043] | 0.7984 | -0.0270 [-0.0485, -0.0062] | 0.165 |
| long vlm, rate out | 0.7777 | +0.0047 [-0.0195, +0.0290] | 0.8131 | -0.0117 [-0.0314, +0.0076] | 0.150 |
| long + long vlm | 0.7743 | +0.0010 [-0.0217, +0.0231] | 0.8131 | -0.0121 [-0.0306, +0.0069] | 0.152 |

**No arm beats the stored head beside the judge.** Every one is below it in
the cut's score, from -0.0021 to -0.0270, and every one keeps more absent
nouns (0.144-0.165 against 0.138). Alone, the P(yes) heads are ahead by about
+0.010 and only `stored + vlm` clears zero (+0.0090 [+0.0012, +0.0169]). That
is the reading: a head distilled from qwen3-vl's P(yes) is the better head on
its own and redundant beside the judge, which *is* qwen3-vl's P(yes). The
caption-fit head is the witness that says something the judge does not, and
converging it (`long`, -0.0132 [-0.0270, -0.0001]) costs the pair rather than
helps it.

## Limits

* The filter deck is 103 images, so its intervals are 0.01-0.03 wide; "not
  better" is established, "worse" only for `weight`, `long` and `long, rate
  out`. The smallest gain it could have seen in the cut's score is about
  +0.006 (`stored + vlm`'s upper bound +0.0036 rules that arm out to there).
* The weight on the judge stayed at 4, picked for the stored head. Re-picking
  it per arm on these chips would fit the ruler.
* The stored arms saw 331 / 30 deck images as caption-labelled training rows;
  the refits did not. The leak favours stored by an unmeasured amount, on a
  label that is the caption's and not the owner's.
* One seed, one learning rate (3e-3), patience 3.

## Verdict

Not adopted. The stored `plain` head stays in entry 140's cut and (c) is
closed: the head is fit, its remaining error across images is the caption
label, and the better-labelled head adds nothing next to its own teacher. If
a head is ever wanted *without* the judge beside it - a matmul-only filter -
`long vlm` is the one (within-image 0.889, same-noun 0.841). What is left of
140 is (a), the owner's chips on the trimmed deck.
