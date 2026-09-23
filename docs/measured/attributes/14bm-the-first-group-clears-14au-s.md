# § 14bm. The first group that clears § 14au's bar: LPC's `edges` answer is settled (2026-09-08)


§ 14au asked whether a group's few labels can stand in for the group and
answered "almost never": a clean sweep certifies far less than it reads, and 19
of the 20 sources cannot beat the corpus rate they would be replacing. The one
worked example there - `hf:lpc-4view` is 13 of 13 `no dithering` - was *worse*
than saying "no dithering" everywhere (lb 0.79 against a 0.94 base).

The same group on `edges` is the opposite case, and it is the first one in the
store. `probes/groupprop.py`, unchanged:

```
######## edges: 323 unbiased labels {hard pixels: 104, anti-aliased: 77,
                                     soft shading only: 142}  corpus rate 0.440
-- source: 14 groups with >= 5 labels, 1 differs at p < 0.01
   hf:lpc-4view    44/44 = 1.00 'soft shading o'  lb 0.93  p 0.0000  corpus 248798
```

**0.93 against 0.440** is the whole argument: the bar is not "the rule is true",
it is "the rule beats the majority answer on the same rows", and this clears it
by more than 2x. `dataset` names the same group and reads the same; the only
other sweeps that clear it are one opengameart author and the sheet that
contains them (`andi` / `sheet208404` / `g124415`, 39/39, lb 0.93) - which is
221 corpus images, so the certificate is real and the payoff is not.

**The sample is not the deck's aa-high tail.** The `edges` worklist was refilled
aa-high (§ 14az), so the 44 could have been the group's most anti-aliased rows -
which would make the sweep evidence *against* itself. They are not: the 44
labelled LPC rows sit at mean `stats.aa` **0.0321** against **0.0312** over all
248,798. A representative draw, and 44/44 on a tail-weighted one would have been
stronger still.

**What it buys.** 132 of the 410 cards in the `edges` deck were LPC, plus 145 of
the 587 worklist overrides - so a third of that labelling was re-confirming a
number already paid for. `facets.SETTLED` now removes the question: the deck's
answered-count threshold drops by the group's settled attributes (under a focus
that is `0 < 1 - 1`, which excludes the group outright), the card filters them
out of its shuffle, and `label_save` subtracts them from what "done" means -
without that last one a settled row can never enter `JUDGED` and the cached 400
hand back the same twelve images, which is that bug's fourth door.

**Nothing is written to `attributes`.** The propagated answer is a rule about a
group, not a human's look at an image, and the answer key is what every probe on
`edges` is scored against - 248,798 synthetic `soft shading only` rows would
make the next AUC a measurement of this paragraph. The rule lives in one dict
and the labels stay 323.

`hf:lpc-4view` keeps its place in the joint draw: it is settled on `edges` and
on nothing else, and dropping the source would spend three attributes to buy
one.

**Read against the corrected base rate.** The 0.440 above is the pooled rate on
the 323 answers this was measured on, and the next session moved it: at 528 the
pooled rate for `soft shading only` is 0.390 and the *source-weighted* corpus
rate is **0.549** (§ 14bn). The certificate is unaffected - lb 0.93 clears both -
but the honest comparison for any future group is the source-weighted number,
which is a much higher bar than the deck's own majority.
