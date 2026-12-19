# § 14ib. A noun chain and a caption-rate prior both lose to the head as stored: each trades the image for how captions talk (2026-10-11)

The owner's idea for the noun head (entry 140): take the likeliest noun, hold
it true, pick the next under that assumption. That is a classifier chain, and
its cheapest form is the head (`content_heads.py`, one logit per noun off the
stored vector) plus a noun x noun bias, `logit(j | image, committed S) = z_j +
sum of B[k, j] over k in S`. `probes/noun_chain.py` fits B by teacher forcing
on the head's 200,000 training captions (a random share of a caption's nouns
committed, the rest the target; 40 epochs of Adam on the card, 55s a fit at
34% utilisation - the batches are fed from host memory and the fit is not
tuned), and reads every arm on the owner's 5,754 answered chips (717 images,
2,849 present), paired against the head alone, on two rulers.

**The chain needs the head's biases moved first, and that move is itself a
loss.**

* The head's biases never arrived. Its mean probability over nouns is 0.1108
  where the captions' rate is 0.0031: 300 Adam steps at 1e-2 from zero travel
  at most 3.0, and the median noun needs -5.56 more (5-95%: -7.25 to -2.32).
  `noun_chain.calib` shifts each noun to its caption rate. Unshifted and
  unpenalised, B spent itself repairing the offset (four million entries at
  -0.7, "the owner's present nouns, committed" at -0.086) - not the result.
* No same-noun ruler sees a per-noun offset, so a second ruler was added:
  `within`, the share of one image's (present, absent) chip pairs ordered
  right, 706 images with both. It is the list a chain is meant to improve,
  and on it **the shift costs 0.0319 [0.0202, 0.0446]**: 0.8634 as stored,
  0.8316 shifted. The top noun agrees - present on 0.946 of the images where
  it was a chip as stored, 0.913 [0.879, 0.940] shifted (335 of 367). How
  often captions say a noun is not how often it is there; the under-trained
  bias is nearer a flat prior and the flat prior reads the owner better. So
  the offset is **not** a fix for the head, which an earlier draft of this
  section said it was.

**The chain does learn the captions.** On the 20,000 captions the head was not
fit on, summed loss per caption 15.50 -> **13.51** at the lightest penalty tried
(1e-5; 14.23, 14.98, 15.38 at 1e-4 to 1e-2 - the best is the edge of the grid,
so B is not at its optimum for that loss). Its largest entries are what one
would hope: `speech>bubble` +5.6, `fiction>science` +6.5, `lightning>bolt` +5.2,
`treasure>chest` +4.7; `woman>girl` -2.4, `jean>pant` -2.4, `cottage>house` -2.1.

**On the owner's chips** (paired against the shifted head; same-noun pairs
0.8068 [0.7825, 0.8312], within-image 0.8316 [0.8191, 0.8439]):

| arm | chain, same noun | chain, within image | suppress only, same noun | suppress only, within image |
|---|---|---|---|---|
| oracle first: one other present noun committed | -0.0130 [-0.0236, -0.0023] | +0.0118 [+0.0067, +0.0169] | -0.0075 [-0.0165, +0.0015] | +0.0060 [+0.0021, +0.0100] |
| oracle all: every other present noun | -0.0412 [-0.0582, -0.0252] | +0.0266 [+0.0198, +0.0338] | -0.0361 [-0.0520, -0.0208] | +0.0247 [+0.0195, +0.0301] |
| greedy 1 | -0.0117 [-0.0206, -0.0032] | +0.0097 [+0.0050, +0.0143] | -0.0084 [-0.0164, +0.0001] | +0.0057 [+0.0016, +0.0100] |
| beam 1 (4 wide) | -0.0034 [-0.0106, +0.0038] | +0.0131 [+0.0093, +0.0171] | -0.0029 [-0.0098, +0.0037] | +0.0079 [+0.0048, +0.0110] |
| greedy 3 | -0.0179 [-0.0300, -0.0068] | +0.0145 [+0.0078, +0.0213] | -0.0170 [-0.0268, -0.0069] | +0.0127 [+0.0074, +0.0188] |
| beam 3 | -0.0133 [-0.0255, -0.0011] | **+0.0190 [+0.0128, +0.0259]** | -0.0141 [-0.0243, -0.0040] | +0.0123 [+0.0071, +0.0181] |
| greedy 12 | -0.0376 [-0.0530, -0.0230] | +0.0040 [-0.0079, +0.0158] | -0.0410 [-0.0545, -0.0281] | +0.0079 [-0.0028, +0.0188] |
| beam 12 | -0.0394 [-0.0539, -0.0237] | +0.0035 [-0.0079, +0.0161] | -0.0436 [-0.0582, -0.0296] | +0.0042 [-0.0066, +0.0153] |

* **Within an image the chain is a real gain over the head it was fit on**,
  and in the order the idea predicts: a beam over greedy (+0.0047 [+0.0009,
  +0.0086] at 3 commitments, +0.0034 [-0.0001, +0.0068] at 1, nothing at 12),
  three commitments over one, twelve back to level, the full chain over
  suppress-only (+0.0069 [+0.0027, +0.0111] at beam 3).
* **And it is under the head as stored.** Beam 3 against the unshifted head,
  within image: **-0.0131 [-0.0243, -0.0024]**; with every true noun committed,
  -0.0055 [-0.0176, +0.0063]. The chain wins back three fifths of what the
  shift it requires gave away, and the truth committed does not clear it.
* **Across images it is worse outright**, with a true noun committed too
  (-0.0130): B adds the same amount to a noun on every image whose company it
  keeps, which reorders one image's list and blurs which images have the noun.
  A filter thresholds one noun across images, so this is the ruler that
  decides entry 140's use of it. (Oracle all also varies how many nouns are
  committed per image, which a same-noun pair reads as an image offset; oracle
  first commits one everywhere and is the clean row.)
* The premise held: the first pick is right nine times in ten. It is not what
  fails. What fails is what B and the offset both are - how nouns keep company
  and how often they are said *in the captions*, beyond what the vector says.
  B predicts the captions 13% better and the owner worse: the invented noun's
  mechanism, measured.

**Limits.** B's training logits are in-sample for the head on 90% of the rows;
the penalty grid did not bracket; one head (`plain`). A chain fit on the
unshifted logits with its own free bias was not run - the unpenalised first
attempt is the nearest thing and B absorbed the offset. The chips are nouns a
captioner or tagger named, so "present" rates are upper readings. **Not
adopted, chain or offset.** What survives is the second ruler (`within`) and
the direction: a re-read after a commitment has to come from the image, not
from the captions' co-occurrence.
