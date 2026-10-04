## 101. A content tagger from caption nouns, with a chip deck to score it

* **Status quo** - the subject tags come from wd-tagger, a booru model: its
  vocabulary is anime and game-sprite terms, and single-tag AUC is 0.68-0.76
  (entry 78). Its own confidence is a frequency prior, 0.3382 on the
  non-circular subset (§ 14u), and the best tag scorer is entry 5's ensemble at
  0.8038. Captions say more (four captioners plus `merged`, and the author's
  title), but a caption is free text, hard to measure, and the generator's
  content conditioning should not hinge on it. There is no human truth per
  noun: the subject deck grades captions, and the `tagconf` deck grades wd's
  own chips only.
* **Improvement** - three parts:
  1. **A content chip deck** (owner, 2026-09-27): 6-10 nouns per card, toggled
     present/absent, with a key to add a missing one. Chips mixed from the
     captions' nouns, wd's tags above *and* below its cut, and random decoys
     from the vocabulary, so every noun gets true negatives. `tagconf`'s card
     is the UI. Scheduled by entry 99; the target is set by how many nouns the
     eval needs at ±0.02 AUC.
  2. **Noun heads, no fine-tune first**: the top ~2k nouns from the captions
     (spaCy noun chunks, the medium/style/colour vocabulary stripped -
     `probes/content_ridge.py`'s `strip`, § 14fd), one linear head each over `emb_image`, trained on millions of
     caption rows. Each caption row carries **its agreement** - across
     captioners, the author's title, and the image's cosine to the noun's text
     vector - and the fit takes it **both ways, scored against each other**: as
     a sample weight, and as an input feature beside the vector. Not as a
     filter: an agreement filter keeps the images every teacher finds easy and
     the student learns vocabulary, not the hard cases.
  3. **The text-tower fine-tune** (the `emb_pixel` recipe, § 4c, the one
     fine-tune that won) on (image, noun phrase) pairs - only if the linear
     heads plateau below the chip deck's ceiling. The image tower has lost
     three times (§ 14bi, § 14bl, § 14cv).
* **Yardstick** - per-noun AUC on the chip deck, macro and frequency-weighted,
  against wd-tagger and entry 5's ensemble on the same chips, paired bootstrap
  over images. **Never on agreement-selected rows**: that is § 14u's trap, the
  label measuring its own construction. Entry 102 decides how much the image
  cosine may be trusted as one of the agreement terms.
* **Code ready** - partial. The captions, the text tower (`align`), the
  `tagconf` card, the harness. Missing: noun extraction, the chip deck's draw
  and save, the per-noun heads, the agreement terms.
* **Time** - ~a day of human work plus the chip labelling; heads are CPU.
  Its stoplist is `probes/content_ridge.py`'s `strip`. Entry 81 (a linear
  content span of `emb_image`) is ruled out (§ 14fd), so content for the
  generator is this entry's text-side answer.

**2026-09-30 - part 1 built: the vocabulary and the chip deck.**
`probes/content_chips.py --vocab` lemmatises NOUNs with spaCy
(`en_core_web_sm`, a new dependency) over 30,000 hash-ordered `merged`
captions, strips medium/colour/view words through `content_ridge.RX`/`BG`
plus a hand stoplist of layout words, and keeps the top 100 by document
frequency (`probes/content_vocab.json`, sky ... panel). The vocabulary is
closed on purpose: every noun then collects both yes and no chips, so a
per-noun AUC exists. `--draw 297` (after a 3-card trial) dealt 297 cards, 2,376 chips, blind as
`image_facts` `content:card` rows: up to 3 captioner nouns, 2 wd nouns
above its 0.35 cut and 1 below (scored by wd's best tag ending in the noun,
re-tagged on CPU), and decoys - the least-dealt nouns no source named
(chips by source, counting every source that named one: florence2 855,
wd-hi 786, decoy 789, merged 628, wd-lo 428, qwen3-vl 147; every noun
dealt 19-96 times). The
card never shows where a chip came from. Sized by Hanley-McNeil: +-0.02 at
AUC ~0.75 wants ~1,130 chips a side, which is ~300 cards. The deck is
`/label?q=content`, after fg in the default queue; a card is pending while
any chip lacks a `noun:` verdict, and "+ missing noun" (`a`) records a
noun the chips missed. `--tally` scores wd and each captioner (on the
images it captioned) as noun-stratified AUC, macro and positive-weighted,
bootstrapped over images, on nouns with >= 5 chips a side.

Left: the owner labels the ~300 content cards. Then part 2 - noun heads
(linear over `emb_image`, agreement as sample weight against agreement as a
feature) scored by `--tally` against wd and a zero-shot SigLIP2 text-cosine
baseline added to the tally; heads for the top ~2k nouns only once the 100
say they beat wd.

**2026-09-30 - part 2 built, waiting on the deck.** `probes/content_heads.py`
fits the 100 vocabulary nouns as one multi-label logistic layer over
`emb_image` on 200k md5-ordered captioned images (none of them a chip card),
label = `merged` names the noun, in three arms - plain, agreement as sample
weight, agreement (florence2 + qwen3-vl; the title witnesses only 70 of 200k
rows) as a feature - plus a zero-shot SigLIP2 text-cosine baseline, all on
CPU. `--tally` now scores all four beside wd and the captioners. The first
fit was underfit (unstandardised inputs, sd 0.017: 0.70 held-out macro where
sklearn's per-noun fits reach 0.77-0.97); standardised it matches sklearn to
within 0.02 per noun. The held-out caption-label AUC it prints is a
convergence line only - it is the label the arms were fit to (§ 14u). 26 of
~300 cards were answered on 2026-09-30, which scores no noun yet (>= 5 chips a
side); a first read wants ~150 cards.

**2026-09-30, first read at 46 cards / 337 chips.** No noun has 5 chips on
each side yet. The tally now also prints a **same-noun pair AUC**: the share of
(present, absent) pairs on the same noun that a scorer orders correctly,
bootstrapped over images. It is scored on 196 pairs:

| scorer | pair AUC [95% CI] |
|---|---|
| head:feature | 0.816 [0.684, 0.936] |
| head:plain | 0.811 [0.680, 0.927] |
| head:weight | 0.786 [0.644, 0.902] |
| wd-tagger | 0.768 [0.634, 0.892] |
| florence2 | 0.717 [0.610, 0.814] |
| merged | 0.658 [0.559, 0.755] |
| zeroshot | 0.617 [0.473, 0.772] |
| qwen3-vl | 0.548 on 135 pairs |

The heads lead, but the intervals are about 0.25 wide, so nothing is resolved
yet. What this read does rule out is a zero-shot head good enough to make
training unnecessary.

**2026-09-30, second read: 54 cards / 392 chips (235 present), 308 same-noun
pairs.** head:plain 0.802 [0.683, 0.906], head:feature 0.795 [0.672, 0.904],
head:weight 0.769 [0.648, 0.879], wd 0.760 [0.655, 0.849], florence2 0.700,
merged 0.679, zeroshot 0.591 [0.451, 0.741], qwen3-vl 0.540 (188 pairs). The
order matches the first read and the intervals have hardly narrowed. The
weight arm has dropped back to wd's level. No noun reaches 5 chips a side yet.

**2026-10-01, third read: 122 cards / 937 chips (515 present), 1,989
same-noun pairs - the heads beat wd.** The tally now prints each head's
paired difference from wd. It uses the same seeded resamples of the same
images, so it is the paired bootstrap the yardstick asks for:

| scorer | pair AUC [95% CI] | minus wd [95% CI] |
|---|---|---|
| head:feature | 0.826 [0.777, 0.871] | +0.093 [+0.031, +0.152] |
| head:plain | 0.816 [0.761, 0.865] | +0.085 [+0.026, +0.143] |
| head:weight | 0.803 [0.752, 0.852] | +0.071 [+0.017, +0.127] |
| wd-tagger | 0.732 [0.678, 0.781] | |
| florence2 | 0.690 | |
| merged | 0.653 | |
| zeroshot | 0.630 [0.552, 0.704] | -0.103 [-0.174, -0.032] |
| qwen3-vl | 0.554 on 1,193 pairs | |

All three intervals clear zero. **head:plain is the one to ship**: it is
image-only, and it is within 0.01 of the feature arm, which also needs the
card's own captions. Weighting by agreement does no better than plain.
Noun-stratified AUC now covers 8 nouns at 5 or more chips a side: wd scores
0.783 macro and head:plain 0.800, both with intervals about 0.2 wide.

The typed "name a thing" card (`1aa1959`) collected 12 nouns, only 3 of them
in the vocabulary: moon, wheel, ramp, fly, menu, ogre, man, axe, animal,
dragon, milkshake and corpse. On those images the captioners named parts
(blade, handle) or nothing at all, and qwen3-vl was empty on 8 of the 12. The
nouns sit outside a closed 100-word vocabulary, so the tally cannot score
them. They are the case for the ~2k-noun heads.

Next: fit head:plain for the top ~2k `merged` nouns (the same script, a
bigger `--vocab`, CPU). The chip deck scores only its 100 nouns, so the
other ~1,900 rest on the same recipe and have no ruler of their own.

**Fourth read, 189 cards / 1,470 chips: qwen3-vl as a teacher** (2026-10-01,
`probes/content_vlm.py`, `probes/content_distill.py`). Next-token
probabilities from a listing prompt top out at 0.778. Telling the model the
rules makes it worse: strict scores 0.688 and a self-refine turn 0.652, because
the more confident the model is, the fewer alternatives the score can read. A
yes/no per noun scores **0.895**, and that question's P(yes) is the teacher.
Putting the image before the question lets llama-server reuse the image prefix:
a request then prefills 38-47 tokens instead of 258, and the rate rises from
7.3 to 52 req/s. Image-first says yes more often, so 17% of absent chips get a
yes, against 9%. It scores 0.889 alone, but blended with the head it adds only
half as much. Asking about only the head's top-k nouns adds little:
+0.020 [+0.006, +0.035] at k=100, simulated on the image-first answers. The
VLM's value is in the nouns the head ranks low, so as a scorer it can never
cover the corpus.
As a label it can: 10k images × 15.3 candidates took 50 minutes. Heads fit on
P(yes) against heads fit on the merged nouns, over the same rows: **+0.043
[+0.022, +0.067]**. Against the 200k caption head: +0.017 [-0.001, +0.034],
so 10k labelled rows already match 20x the caption rows.
**Fifth read: 50k labelled rows** (2026-10-01, same probe, `N = 50_000`;
the 10k rows are its md5 prefix). 40k more images took 3h18m at 202 img/min.
P(yes) disagrees with the caption on 353,639 of 765,246 asked entries:
60,162 caption nouns denied and 293,477 added. Same-noun pairs on today's deck:
cap 0.807, vlm **0.839**, 200k caption head 0.818.
vlm - cap on the same rows is +0.031 [+0.015, +0.047], down from +0.043 at
10k, because the caption arm gains more from 5x rows. vlm - 200k head is
**+0.020 [+0.006, +0.035]**, up from +0.017 [-0.001, +0.034]. That is the first
read to exclude zero, but the point estimate barely moved. 5x the teacher rows
bought about +0.003, so the student is near what this head on these vectors can
take from the label. More rows are not the next step: a bigger head, or the
teacher at score time, is.
**Sixth read: the teacher at score time** (2026-10-01,
`probes/content_distill.py verify`, the 189 cards with image-first answers,
4,969 same-noun pairs). The P(yes) head ranks all of V for each image, and only
its top k get 4 × P(yes) added (w carried over from 60ff29f, not refit). Head
alone 0.855. k=5 -0.003 [-0.010, +0.002], k=10 -0.001 [-0.008, +0.004],
k=20 +0.006 [-0.004, +0.015], k=50 +0.010 [-0.001, +0.021], k=100 **+0.013
[+0.002, +0.024]**; every noun +0.037 [+0.015, +0.058], which is level with
P(yes) alone (+0.035). The head proposes the nouns it is already right about:
the teacher's gain is on present nouns the head ranks below 100. At 52 req/s,
k=10 over 6.56M images is 14.6 days of card for nothing measurable, and k=100
is 146 days for +0.013. Ruled out as a corpus scorer. And with every noun
asked, the P(yes) head adds nothing to P(yes) (0.891 against 0.889), where the
caption head added +0.019: the student has learnt the teacher's answers,
mistakes included.

**Where it stands after six reads.** Same-noun pairs on the deck: the image
head on P(yes) labels scores 0.839-0.855, the caption-label heads 0.807-0.818,
wd 0.732, and qwen3-vl's yes/no 0.889. The labels have been changed twice (caption
nouns, then P(yes)), and that is where the gain came from. More rows,
ensembling the two heads (-0.006 [-0.013, +0.002], b9f0f1a) and checking at
score time are all spent. What is left is the
student's capacity: a nonlinear per-noun head on the 50k P(yes) rows. This is
not § 14fe, which was a caption-vector regression scored on retrieval. A
different image vector is the other option. Either one is measured against
the 0.889 ceiling the teacher sets. Separately, the ~2k-noun vocabulary, which
the typed nouns asked for, can use the P(yes) recipe as it stands.

**Seventh read: the student's capacity** (2026-10-01,
`probes/content_distill.py mlp`, GPU, about a minute per fit). Same 50k
P(yes) rows, a linear skip plus 1-2 GELU layers of 2048 or 4096, BCE against
P(yes), early-stopped on the last 10% of the md5 order (never on the deck).
The linear arm refit by the same loop scores 0.847. The MLPs fit the teacher
better held-out (val BCE 0.0092 against 0.0112) and the deck barely follows:
d1w2048 +0.004 [-0.008, +0.016], d1w4096 +0.008 [-0.004, +0.018], d2w2048
+0.007 [-0.003, +0.017], d2w4096 +0.004 [-0.006, +0.015]. The best is 0.854.
The upper bound of +0.018 is under half of the 0.035 left to the teacher, so
head capacity is not where the gap lives either.

**Eighth read: is content independent of the style axes?** (`content_distill.py
ablate`). § 14ff's stored bases at their ranks (colour 64, medium 6, dither 23,
aa 25, bg 32; joint rank 150) are projected out of both the 50k rows and the
deck, and the same two heads (linear, d1w4096) are refit. Paired against the
same head on the full vector:

| removed / kept | linear | MLP |
|---|---|---|
| - all style (150) | -0.019 [-0.040, +0.002] | -0.007 [-0.026, +0.013] |
| - random 150 | +0.001 [-0.003, +0.006] | -0.000 [-0.007, +0.007] |
| - colour / medium / bg | +0.001 / -0.000 / +0.000 | -0.002 / -0.000 / -0.004 |
| - dither / aa | -0.008 / -0.003 | -0.003 / +0.002 |
| only style (150) | -0.006 [-0.024, +0.014] | -0.010 [-0.027, +0.006] |
| only random 150 | -0.028 [-0.051, -0.005] | -0.027 [-0.045, -0.008] |

Two readings. First, content does not need the style flats: with all 150 gone
the MLP loses -0.007, bounded at -0.026, and no single axis costs more than
-0.015 at its bound. A style-free content head is therefore affordable.
Second, the flats are not content-free: alone they score 0.841-0.844, about
+0.02 over a random 150-dim span. "Sky" is blue, and "background" is a scene.
And any random 13% of the vector already scores 0.82-0.83. Content is spread
redundantly across all 1152 dimensions, so neither more dimensions nor more
capacity over them closes the gap. That leaves the vector itself: a different
or fine-tuned image encoder, scored against the 0.889 ceiling.

**Ninth read: the vector itself** (2026-10-02, § 14fv). This was a LoRA on
SigLIP2's image tower trained on captions plus the 2,000-noun P(yes), leashed
to the stored vectors. Fresh heads on the tuned tower score +0.004 [-0.002,
+0.010] MLP and +0.002 [-0.005, +0.009] linear. That is under a third of the
0.035 left to the teacher, and variant retrieval loses 0.048 mAP. Run 2
also sent the nouns through the frozen text tower, and it is the same:
+0.004 [-0.002, +0.011] MLP, +0.002 [-0.005, +0.009] linear, variants
-0.045. Both runs are flat, so this line stops here, as planned, and the
VISReg arm is not run. Realigning the text tower instead adds nothing to the
image vector, so this gate cannot see it. **The image-vector route is spent;
the remaining gap is the teacher reading the image at score time.**

**Tenth read: the text tower instead** (entry 110, § 14gf). With the image
side frozen, the text tower tuned on P(yes) scores 0.854 zero-shot, the
heads' level. On 415 nouns it never trained on it scores 0.804, against
0.546 before tuning. The open-vocabulary half of this entry, the ~2k nouns
and the typed ones, therefore needs no per-noun heads.


**Closed: the last incumbent** (2026-10-04, § 14gv). Entry 5's ensemble, the
yardstick's other incumbent, scores 0.788 [0.763, 0.812] on today's deck
(4,379 chips, 551 images), against the head's 0.825 and wd's 0.726. The head
leads it by +0.037 [+0.013, +0.060], and by +0.030 [+0.006, +0.052] even when
the ensemble is refit on the chips. Every part is spent. Content lives in the
heads over `emb_image` (closed vocabulary) and entry 110's tuned text tower
(open vocabulary); what reads them is entry 110's call.
