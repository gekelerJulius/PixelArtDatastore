# § 14gg. The noun head and qwen3-vl split their disagreements about evenly, and the paired gap between them is +0.016 [-0.011, +0.044], not 0.035; a combiner fit on the owner's chips helps only with the teacher at score time, +0.032 [+0.011, +0.052] (2026-10-02)

Entry 115 asked which ceiling binds the noun head on entry 101's chip deck. It
could be the stored vector, the teacher's errors, or the owner. Entry 108
asked whether the owner's answers can correct the head. Both are
`probes/content_distill.py`, on the CPU, with no new asks.

**The head.** `gap` refits § 14fe's MLP (linear skip plus one 4096-wide
layer, dropout 0.5) on the 50k P(yes) rows and scores every card. It reads
0.859 [0.833, 0.885] on all 355 cards, which is 14fv's `mlp/full` reproduced.

**The tally** (`content_distill.py gap`). qwen3-vl's image-first yes/no
answers on file cover 189 of the 355 cards: 1,466 chips, 763 of them present.
The table counts who orders each same-noun (present, absent) pair right, so
the four cells add up to both AUCs exactly. It also counts each chip with
both scorers cut at the threshold that maximises their own deck accuracy.
That cut is picked on the deck and flatters both alike. Intervals are
bootstraps over images.

```
                 both right            teacher only          head only             both wrong
pairs            0.810 [0.774, 0.845]  0.079 [0.061, 0.098]  0.063 [0.043, 0.086]  0.048 [0.030, 0.066]
chips            0.761 [0.737, 0.785]  0.083 [0.070, 0.099]  0.073 [0.060, 0.087]  0.083 [0.068, 0.099]

teacher only - head only   pairs +0.016 [-0.011, +0.044]   chips +0.010 [-0.006, +0.032]
both wrong / teacher only  pairs 0.61 [0.38, 0.90]         chips 1.00 [0.77, 1.31]
cuts: P(yes) >= 0.400 at accuracy 0.844; head logit >= -3.18 at 0.834
```

* **The gap was mostly a subset.** Paired on the same 189 cards, the head
  reads 0.873 and the teacher 0.889. The 0.035 that entries 101, 114 and 115
  quote set the head's full-deck 0.854 against the teacher's number on its
  own cards, which are easier ones for the head.
* **The disagreements split about evenly.** The two scorers disagree on 14%
  of pairs. The teacher wins 56% of those, and the interval on the
  difference includes zero. By entry 115's rule that is not "the teacher is
  right on most disagreements", so it is not evidence that the vector is
  missing what the teacher sees. 94's content step loses its case.
* **Shared errors match the teacher's wins.** On chips, the errors both
  scorers make equal the ones only the teacher avoids (ratio 1.00). Entry
  115 wrote that as "the label is the limit", which points at 108 and a
  combiner.

**The combiner** (`content_distill.py combine`). A per-noun bias and scale,
which is what 108 proposed, cannot reorder a same-noun pair. The pair
yardstick reads it as zero by construction, so it is not run. A logistic
combiner can move the yardstick. Its features are signals the corpus has for
every image:
- the MLP head's logit
- wd's best probability for the noun, as a logit
- one flag per captioner (merged, florence2, qwen3-vl, dataset) for whether
  it named the noun

It is fit on the owner's chips with image-grouped 5-fold cross-validation,
so every chip is scored by a fit that never saw its image, and it is paired
against the head.

```
all 355 cards, 2,820 chips           pair AUC
  head                               0.859 [0.833, 0.885]
  combiner                           0.863 [0.836, 0.889]   - head +0.004 [-0.002, +0.011]

the 189 cards qwen3-vl was asked about
  head                               0.873 [0.846, 0.903]
  combiner                           0.882 [0.855, 0.911]   - head +0.009 [-0.000, +0.017]
  teacher                            0.889 [0.858, 0.920]   - head +0.016 [-0.014, +0.044]
  combiner + teacher's P(yes)        0.904 [0.874, 0.930]   - head +0.032 [+0.011, +0.052]
                                                            - teacher +0.015 [-0.001, +0.032]
```

* **Without the teacher, the owner's answers add nothing usable.** The
  corpus-wide combiner's upper bound, +0.011, is under half of the +0.02
  that any of these entries would act on.
* **With the teacher it is the best scorer measured on this deck**, and the
  first that clears the head with its lower bound above zero. qwen3-vl
  cannot score the corpus at 29-42 requests/s. It can score a head's top-k
  per image, as `verify` simulates. So the lever left is the teacher at
  score time on a shortlist, with a combiner fit on the owner's chips. It
  is not a better student.
* **The owner's own ceiling is still open.** 50 answered cards (400 chips)
  were re-dealt whole and blind to `/label?q=again`
  (`content_chips.py --reask 50`). `content_chips.py --self` reads them.
