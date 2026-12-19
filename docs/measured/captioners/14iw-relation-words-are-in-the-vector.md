# § 14iw. Relation words are in the stored vector, beyond the caption's own nouns: verbs +0.051 [+0.046, +0.054] AUC on `merged` where a noun is +0.062, counts +0.140; left against right is 0.666 [0.627, 0.707] (2026-10-14)

todo/139's step 3, the gate in front of the prefix captioner (option 2): a
captioner on `emb_image` can only write what the vector holds, so if
"holding", "beside" and "two" sat near chance its card hour would buy prose
around the nouns the heads already give. `probes/relation_words.py`, 12
E-cores with the pipeline up, no card; ~4 min a teacher.

## What was asked

200,000 gated live captions a teacher (md5 order), POS and lemma by spaCy.
Targets: the 40 commonest verbs and prepositions on at least 0.5% of
captions, the count words, and 40 vocabulary nouns spread over the same
frequency range. One multi-label logistic per feature set, scored on the
held-out fifth of *families* (a recolour shares its caption).

**The label is "the captioner wrote this lemma".** Nobody has graded a
relation (that ruler is 139's step 4), so every AUC here is what a student of
these captions can learn, not that the relation is true.

**A verb rides on its nouns** - "wear" is 0.944 from the caption's other
nouns alone - so the vector's raw AUC on a verb is mostly a noun AUC. The
column that answers the entry is the last one: nouns + vector against the
caption's own nouns, i.e. against a captioner that was handed the *true* noun
list. Nouns get the same treatment (each from the other 1,960, with and
without the vector) as the scale.

## Result

Held-out AUC, median over the class's words, 95% bootstrap over rows (200
resamples, seed 139).

`merged` (40,174 held-out rows, 5.7 vocabulary nouns a caption):

| class | words | vector | its nouns | vector beyond its nouns |
|---|---|---|---|---|
| verb | 40 | 0.862 [0.856, 0.870] | 0.831 | **+0.051 [+0.046, +0.054]** |
| preposition | 32 | 0.823 [0.813, 0.834] | 0.795 | **+0.031 [+0.031, +0.037]** |
| count | 13 | 0.913 [0.903, 0.918] | 0.781 | **+0.140 [+0.136, +0.155]** |
| noun | 40 | 0.960 [0.956, 0.963] | 0.892 | +0.062 [+0.056, +0.065] |

`qwen3-vl` (39,755 held-out rows, scene rows, 2.1 nouns a caption):

| class | words | vector | its nouns | vector beyond its nouns |
|---|---|---|---|---|
| verb | 33 | 0.942 [0.935, 0.946] | 0.860 | **+0.095 [+0.088, +0.102]** |
| preposition | 20 | 0.910 [0.901, 0.913] | 0.799 | **+0.097 [+0.091, +0.105]** |
| count | 5 | 0.924 [0.916, 0.934] | 0.685 | **+0.232 [+0.211, +0.262]** |
| noun | 40 | 0.972 [0.968, 0.974] | 0.817 | +0.147 [+0.138, +0.152] |

Not near chance, and not only through the nouns. On the scale of what the
vector adds for a *noun* the caption did not otherwise imply, a verb is 0.8x
on `merged` and 0.65x on qwen3-vl, a preposition 0.5x and 0.66x, a count word
2.3x and 1.6x. Every lower bound is clear of zero; the smallest, +0.031, is
half the noun's increment.

Some words (vector / its nouns / both):

| word | `merged` | `qwen3-vl` |
|---|---|---|
| hold | 0.926 / 0.886 / 0.947 | 0.958 / 0.877 / 0.966 |
| stand | 0.906 / 0.839 / 0.917 | 0.934 / 0.746 / 0.938 |
| sit | 0.908 / 0.822 / 0.917 | 0.979 / 0.860 / 0.981 |
| beside | 0.880 / 0.790 / 0.886 | 0.904 / 0.737 / 0.912 |
| atop | 0.860 / 0.805 / 0.874 | 0.953 / 0.811 / 0.956 |
| on | 0.712 / 0.743 / 0.777 | 0.823 / 0.780 / 0.860 |
| two | 0.812 / 0.704 / 0.844 | 0.917 / 0.656 / 0.926 |
| three | 0.782 / 0.638 / 0.801 | 0.924 / 0.641 / 0.928 |
| row | 0.955 / 0.823 / 0.963 | 0.955 / 0.748 / 0.958 |
| wear | 0.935 / 0.944 / 0.956 | under the floor |

The words the vector adds least to are the ones a noun already decides:
`wear` +0.012, `outstretche[d]` +0.009 (arms), `during` +0.005 (sunset).

## The control: left against right

§ 14ff found the flip is not an axis of the pooled vector, so "facing left"
is the word expected to be missing. On the `merged` captions that name
exactly one side (4,159 of 200,000, 0.327 left; 867 held out) the vector
reads which: **AUC 0.666 [0.627, 0.707]**. Above chance, and under every one
of the 85 relation words above (the lowest is `to` at 0.68). So the probe is
not saying yes to everything, and the direction is the weak one as predicted
- weak, not absent. qwen3-vl names a side on 32 of 200,000 captions and
gives no reading.

## A fit that had not finished nearly wrote this section

The first run used minibatch AdamW, 10 epochs. Its own check - the noun arm
again at twice the epochs - moved the median AUC 0.674 -> 0.743, and nouns +
vector scored *under* the vector alone on most words, so the "beyond"
column (+0.085 verbs, +0.177 counts on `merged`) was partly the noun arm's
shortfall. The problem is convex; full-batch L-BFGS reaches 0.839 on the same
arm, moves 0.0000 at twice the iterations, and leaves no word where adding
the nouns loses. The numbers above are that fit.

## What it decides

The step-3 gate passes: option 2's 50k-pair gate (139's step 5) is not
spending its hour on a vector that holds only nouns. What it does not show:
that the relations are *right* (no ruler), or that a decoder gets them out in
a sentence - a per-word logistic is an upper bound on neither. The count
words are the cheapest thing found here: 0.91-0.92 from the vector alone and
the largest increment, so "two / three / four / a row of" is a tag head for
the cost of the noun head's fit.
