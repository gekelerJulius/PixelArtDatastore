# § 14cm. Five rounds: the rule reads 99% and still cannot pass, and a third of the corpus is rejectable (2026-09-12)


The loop of § 14cl, run by a person through five decks (698 answered cards).
Each `v<N>:top` row is 100 cards drawn uniformly from where that round's frozen
model fires, none of which its fit had seen - the rule's own precision:

| round | fitted on | held-out AUC | threshold | top band | two-sided lb | one-sided lb |
|---|---|---|---|---|---|---|
| v1 | 134 | 0.853 | 0.9690 | 96/100 | 0.9007 | 0.9108 |
| v2 | 274 | 0.9032 | 0.9675 | **99/100** | 0.9455 | 0.9534 |
| v3 | 414 | 0.9271 | 0.9786 | 98/100 | 0.9296 | 0.9384 |
| v4 | 554 | 0.9493 | 0.9807 | **99/100** | 0.9455 | 0.9534 |
| v5 | 694 | 0.9358 | 0.9813 | **99/100** | 0.9455 | 0.9534 |
| v6 | 978 | 0.9346 | 0.9850 | **149/150** | **0.9634** | 0.9704 |
| v7 | 1,168 | 0.948 | 0.9861 | 150 cards, open | | |

**v6 is the first rule to clear a first look**, at the 150-card band that made
it possible; its second, independent 150 cards (`certify:v6`, fire set 5,365)
are open. Nothing retires on one look.

**The ruler is a person pressing a key, and they put their slip rate at one or
two per 150 cards.** Symmetric slips pull any measured rate toward 0.5, so they
*understate* a precision above it: at 1% the 149/150 band is really 0.9729 and
not 0.9634, and one slip in 150 is the single most likely outcome of a perfect
rule at that rate (a clean 150 has probability 0.22). The bound is therefore
read as it stands - the person's call on 2026-09-12, and the conservative one.
What it does not cover is a *lopsided* hand (reject easier to hit than keep),
which would inflate the reading instead; measuring that needs repeat cards
planted in a deck under a second verdict model, and was declined as not worth
the cards.

**Nothing has passed, and 100 cards cannot pass at the precision they read.**
The bar is the two-sided lower bound (as `dupes.low` reads one): 72/72 clean,
109/110 with one miss, 140/142 with two. 99/100 is 0.9455. The cohort is now
150 - one miss is 0.9634 there, two are 0.9527 - and no `certify:` cohort has
ever been drawn, because the gate that draws one has never been met.

**The deck's own random cards say the corpus is a third junk.** Pooled over the
pilot and four rounds, 29/100 uniform-random images were rejected
[0.204, 0.389]: **287,000 to 549,000 images**, against a rule that fires on
5,000 at a time. Per round 3, 9, 2, 6, 9 - no trend to read.

**Where the rejects come from is a stronger signal than any pixel statistic**
(`probes/suspects_groups.py`; a group is `meta.url`, the OpenGameArt
submission, else `meta.sub`, else the source). Read on the random bands only,
which are uniform over the population:

| group | random | [exact 95%] | live images |
|---|---|---|---|
| `hf:lpc-4view` | 1/18 | [0.00, 0.27] | 250,725 |
| `lpc-expanded-sit-run-jump-more` | 6/14 | [0.18, 0.71] | 193,217 |
| r/PixelArt | 2/12 | [0.02, 0.48] | 257,370 |
| `hf:opengameart` (no submission url) | 7/11 | [0.31, 0.89] | 188,772 |
| `lpc-expanded-socks-shoes` | 3/5 | [0.15, 0.95] | 54,673 |

The source is too coarse to act on - `hf:opengameart` holds both the 47% group
and the packs the person keeps - and the submission is the unit that separates
them. The 138 pilot cards predate the snapshot's `path`, so they carry no group
and are counted apart, not folded into a baseline.

A group is a rule like any other: `pad suspects --certify group:<url>` draws a
uniform cohort from that submission's live images and reads it on the same
bound, which is the only unbiased per-group number a 20-card random band per
round will not reach on its own.

**The first group cohort says the pack is not junk as a pack.** 150 cards drawn
uniformly from `lpc-expanded-sit-run-jump-more`, 144 answered (6 images were
retired as byte copies of other rejects before their card was reached, which if
anything drags the rate down): **102/144 rejected, 0.708 [0.627, 0.781]**.
Nowhere near 0.95, and the random band's 6/14 was not misleading - it was the
same number with a wider interval. Retiring the submission would take about
56,000 images the person keeps, out of 193,052 live. So a submission is a
feature, not a rule: worth giving the model, not worth acting on alone.
