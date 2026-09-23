# § 14j. The tags are right and wd-tagger is still not a labeller (2026-09-05)


Entry 18's yardstick, and it comes back "no change". § 2d and § 2e were scored
on tags produced from R/B-swapped images (§ 14d), so both numbers had to be
re-read on honest input before entry 12's verdict or entry 4's wait meant
anything. Re-scored on the whole hand-labelled set as it stood that day (860 labels,
**801 scorable**; the set grows, so an arm is only ever comparable against
another arm scored on the same draw):

| | before (swapped) | after (§ 14i re-tag) |
|---|---|---|
| wd-tagger subj@12 | 0.129 | **0.140** [0.117, 0.164] |
| P(qwen3-vl right \| agrees with wd-tagger) | 0.520 | **0.509** [0.454, 0.562] |
| P(qwen3-vl right \| agrees with florence2) | 0.516 | 0.496 [0.452, 0.538] |

Both differences are inside the interval and the florence2 control moved the
same way, which is the sign that what moved is the label set, not the tags.
It is not a paired comparison and cannot be one - the re-tag overwrote the rows
it would be paired against - so the honest reading is "no detectable change",
not "+0.011".

**What that settles.** wd-tagger stays out of `image_tags` as subject evidence
and stays in `bench.agreement` as corroboration, exactly as entry 12 already
ruled - and the ruling now rests on tags the model was actually fed correctly.
Entry 4 stops waiting on the question. The colour words are fixed and the
corpus is better for it (§ 14i's hue table); what is *not* true is that fixing
them bought a second opinion on the subject. A booru tagger applied to pixel
art is out of domain for reasons that have nothing to do with channel order.

**The third yardstick is not collectible yet.** `bench.tag_precision` reads
/label's tag chips, and of its 184 verdicts **10** were cast after the image's
tags were rewritten (0.80 on those ten, 0.724 on the 174 stale ones - n=10 says
nothing). Per-tag precision against corrected tags needs new labelling, so it
rides along with entry 14 rather than being a measurement anyone can run today.
`blue theme` scoring 0/4 on the old chips is the channel bug being judged by a
person, which is a pleasing confirmation of § 14d and no use as a precision.
