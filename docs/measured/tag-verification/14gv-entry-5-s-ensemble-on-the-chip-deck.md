# § 14gv. Entry 5's ensemble on the chip deck: 0.788, between wd (0.726) and the noun head (0.825) - -0.037 [-0.060, -0.013] behind the head, and refit on the chips themselves it is still -0.030 [-0.052, -0.006] (2026-10-04)

Entry 101's yardstick named two incumbents to score the noun heads against on
the owner's chips: wd-tagger and entry 5's ensemble (0.8038 on the negative
control, § 14z). Only wd had been scored. `probes/ensemble_chips.py` scores the
ensemble on the same chips, in two arms:

* **shipped** - `verify.FEATURES`' logistic regression fit on § 14z's draw,
  `verify.triples(tags, 1000, seed 0)`, applied to every answered chip;
* **chip OOF** - the same features refit on the chips themselves, five
  folds grouped by image, so a loss cannot be blamed on the negative control
  being a different population.

The deck is the 2026-10-04 state: 4,379 chips on 551 images, 2,190 yes, on
the vocabulary each card was dealt from. "Pair AUC" is `content_chips.pairs`,
the share of same-noun (yes, no) pairs ordered right, 25,865 pairs; intervals
are 95% over its seeded bootstraps of images, and the differences are paired
over the same resamples.

```
scorer                 pair AUC [95%]
wd-tagger              0.726 [0.700, 0.756]
head:plain             0.825 [0.800, 0.850]
ensemble (shipped)     0.788 [0.763, 0.812]
ensemble (chip OOF)    0.795 [0.771, 0.820]
  cosine               0.692 [0.661, 0.722]
  neighbour            0.713 [0.685, 0.738]
  agree:florence2      0.646 [0.622, 0.669]
  agree:qwen3-vl       0.532 [0.503, 0.560]
  family               0.504 [0.495, 0.512]
  agree:dataset        0.500   (never spoke)
  freq                 0.500   (never spoke)

ensemble (shipped)  - wd-tagger   +0.061 [+0.035, +0.091]
ensemble (shipped)  - head:plain  -0.037 [-0.060, -0.013]
ensemble (chip OOF) - wd-tagger   +0.069 [+0.039, +0.100]
ensemble (chip OOF) - head:plain  -0.030 [-0.052, -0.006]
```

**The noun head dominates the ensemble on the one human truth per noun.**
The loss clears zero in both arms, and fitting the ensemble's weights on the
chips themselves recovers 0.007 of the 0.037. So the gap is in its features,
not in where it was fit. A feature reads silence as a term of its own, so a
per-feature AUC of 0.500 means "never spoke on these chips", not "useless":
`freq` and `agree:dataset` say nothing about a closed 100-noun vocabulary, and
`family` almost nothing. The ensemble's lead over wd (+0.061) is the cosine
and the neighbour vote, both reads of the same SigLIP2 vector the head is fit
on, and the head reads that vector better.

The head's 0.825 is on today's larger deck. 101's earlier 0.839 was on fewer
cards; the comparison here is paired and on one deck.

The run: on the card with the pipeline stopped. A CPU run beside the live
pipeline was killed for system memory, in `verify.neighbour`'s corpus-wide
search (7.9M vectors against the 845k of § 14z).
