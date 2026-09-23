# § 14cx. The three-tier deck, soft labels from re-asks, and a reject takes its recolours (2026-09-13)


Requirements the owner set after § 14cw: a **train tier** at most 2% bad (read on
uniform cards), a **reject tier** a round retires once `:top` clears lb 0.95 on
both looks, and a **middle** kept but never trained on. Their answers have got
stricter (§ 14cw), so old keeps are asked again a few per deck and averaged
into a soft label rather than overwritten. And a colour never decides a keep,
so a reject takes its recolours.

**What changed** (`pad/suspects.py`, `pad/ingest.py`, `pad/browse.py`):

* `fit` trains LightGBM on the share of a card's answers that rejected it
  (`objective="cross_entropy"`, identical to the binary head on 0/1 labels -
  `tests/test_suspects_lgbm.py`). Its out-of-fold scores on the uniform cards
  place both cuts (`_cuts`): the widest low-score prefix at most 2% bad, the
  widest high-score prefix at least 99% bad (above BAR, because `:top`
  certifies at one miss in 110), each over at least 30 cards.
* A round's deck: `:top` 110 (uniform over the reject tier, the certification),
  `:train` 110 (uniform over the train tier), `:trainedge` and `:rejectedge` 90
  each (the 1,400 rows nearest each cut), `:random` 60, and 40 `again:keep`
  re-asks, oldest answer first, blind among the deck's cards and never retiring.
  No two cards share a recolour family, and no card is a recolour of an image
  already holding one; `certify` and `_eligible` use the same population.
* `ingest.retire_family` replaces `retire_copies`: byte copies, equal
  `shape_sha`, and shade-merging recolours proved by `variants.relation`
  against the 50 nearest same-size `dupes` rows. A file a person kept stays.
  Undo is `restore(copies=True)`, which also takes `<reason>: recolour of <path>`.

**v25**, the first such round: 11,444 cards, AUC 0.979 on cards whose answers
agree, **train cut s <= 0.0950**, and **no reject cut** - no top prefix of 30+
uniform cards is 99% rejects - so the reject tier fell back to the top 5,000
(s >= 0.9992, 4,992 unanswered). 460 cards dealt in 460 distinct families, plus
40 re-asks; v24's 490 unanswered cards were shelved as
`reject_suspect:shelved` (renamed, not deleted). The corpus pass took ~20
minutes on cores 8-19 beside the running pipeline, against 1.6 on an idle box
(§ 14cv).

**The backlog of recolours** (`pad variants --rejected manual_review
'reject_suspect:v%'`, dry run): **128,650 live recolours of 4,783 of the 22,035
earlier rejects** - 125,976 of 4,500 manual, 1,622 of 197 from v9, 1,052 of 86
from v17. Per reject p50 23, p90 46, max 220; the top 100 rejects hold 11,916.
128,603 are OpenGameArt, mostly LPC layers (hair, clothes, bows) in every
palette; ten rejects drawn at random showed recolours only. An undercount: the
reject's original file is signed against live cleaned files, and merged
recolours are not found for a reject whose `dupes` rows are gone. Not applied -
TODO 50.

**Applied the same day, on the owner's go** (TODO 50 closed): all 128,650
retired in 206s as `<reason>: recolour of <path>`; the live corpus is 1,264,920.
It took 103 of v25's 460 unanswered cards with it - 53 of its 110 `:top`, 46 of
90 `:rejectedge`, 4 of 60 `:random` - because a round's recolour exclusion
(`_spent`) only knows families with a live member. A `:top` of 57 cannot clear
lb 0.95 even clean, and nobody had answered a card, so v25 and its 40 re-asks
were shelved and v26 dealt on the corpus as it now stands.
