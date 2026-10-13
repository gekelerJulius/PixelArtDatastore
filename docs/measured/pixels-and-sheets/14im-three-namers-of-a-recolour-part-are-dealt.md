# § 14im. Three namers of a recolour part are on 300 cards, and the read is fixed before one is answered (2026-10-13)

Entry 119's kill-gate, up to the point where it needs a person
(`probes/parts_named.py --draw 300`, then `--deal`; the cards are
`probes/parts_named.json`). **No arm has a rate yet.** This section is the
draw, what it already says without a label, and the read that the 300 cards
will be held to.

**The crops.** 53,310 gated recolour families (`state = 'live' AND
pg.gate_sql()`), taken in hash order; `variants.parts` on each, and one part
kept per family when it is a part and not the drawing: 2-40% of the image's
pixels, a box of at most half the image, at least 32 px and 6 px on the short
side, the image at most 512 px. **28.9% of families carry one** (300 from
1,039) - the rest recolour the whole sprite or swap the backdrop. The crop is
`variants.crop`: the part's colours only, alpha-weighted, on black (the
backdrop `convert("RGB")` gave the stored vectors' own cut-out sprites), and
`caption.prepare` does the integer NEAREST enlargement.

**The three names**, all over one vocabulary (the 2,000 nouns of
`content_vocab.json`):

| arm | how | cards with a top noun |
|---|---|---|
| neighbours | the crop's SigLIP2 vector, its 32 nearest live images through `idx_emb_image_hnsw` (the family left out), their captions' nouns ranked by binomial z against the base rate on 4,766 random captioned images, at least 2 neighbours | 284 / 300 |
| zero-shot | the same vector against the text tower's 2,000 nouns | 300 / 300 |
| prior | the whole image's own caption nouns, in caption order | 143 / 300 |

Only half the neighbours are captioned (p50 16 of 32, min 0), which is where
the 16 empty neighbour cards come from; **the prior is empty on 157 cards
because the family's image has no caption at all**, so it is an arm on under
half the deck and its paired comparison has ~143 cards, not 300.

**What is visible before a label.** The arms disagree almost completely: of
690 distinct (card, noun) chips, 252 are the neighbours' alone, 284
zero-shot's alone, 121 the prior's alone, and 4 are shared by all three. The
neighbours' top nouns read as parts and wearers (skirt 15, bear 9, outfit 9,
blouse 8, person 8); zero-shot's most common answer is "ahoge" on 44 cards,
then void, jean, roguelike, twintail - the text tower's favourites, not the
crop's. The neighbours' top noun is already among the image's own nouns on 55
cards, which is the circular subset the read sets aside. None of this is a
rate.

**The read, written first.** Each chip is one question at `/label` (deck
`parts`, priority 155): the whole image beside the crop, "is this what the
cut-out part shows?". Verdicts are `part:<noun>` facts under source `human`,
cards are `parts:card` under `probe:parts`. `--tally` gives each arm's top-1
rate with `util.ci`, on all cards and on the non-circular subset (cards where
no noun judged right is one the image's captions already name), and the
paired difference neighbours - other arm with a bootstrap over cards. **The
arm holds if both paired intervals exclude zero on the non-circular subset.**
300 cards bound a paired difference to about +-0.07 (two arms that disagree on
half the cards, sd ~0.6), so a lead under that reads as a tie; the prior's
comparison, on ~143 cards, is about +-0.10. The tally prints the interval it
actually got.

**Cost.** 451 s for 300 crops and 692 s for the text tower on cores 8-19 with
the pipeline up and holding the card (93%); nothing here took the GPU.
