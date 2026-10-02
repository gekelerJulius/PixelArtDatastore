# § 14go. The owner re-answering 53 chip cards blind agrees on 0.905 [0.870, 0.933] of chips; as a yes/no ranker that beats the teacher cut to a yes/no by +0.129 [+0.036, +0.240], so the deck is not what caps the content line (2026-10-02)

Entry 115 part 2 asked whether the owner's own consistency is the ceiling on
entry 101's chip deck. If so, a 0.889 teacher would be near the top of what
the deck can show.

**Setup** (`probes/content_chips.py --reask 50`, then `--self`, CPU).

- **Cards.** 50 answered cards re-dealt whole and blind at
  `/label?q=again`. 53 cards and 368 chips came back answered twice; three
  cards had been answered twice before the re-deal. `answers` keeps every
  answer, so the first one is compared with the newest.
- **Same chips.** The teacher (qwen3-vl image-first P(yes)) and the MLP head
  (`content_distill.GAP`) are scored on the 362 of those chips the teacher
  was asked about, on 47 cards.
- **Teacher as a yes/no.** The teacher is also cut at its best-accuracy
  threshold on the whole deck (0.418).
- **Measures.** Same-noun pair AUC against the newest answer, bootstrapped
  over images.

```
agreement, first vs newest     0.905 [0.870, 0.933]   (17 no->yes, 18 yes->no)

pair AUC vs the newest answer, 290 pairs
  first answer (yes/no)        0.878 [0.817, 0.929]
  teacher P(yes)               0.828 [0.717, 0.913]
  teacher yes/no               0.748 [0.663, 0.819]
  head                         0.855 [0.762, 0.929]

first answer - teacher         +0.051 [-0.061, +0.183]
first answer - teacher yes/no  +0.129 [+0.036, +0.240]
first answer - head            +0.024 [-0.067, +0.133]
```

**Reading.**

- **The entry's bar compared unlike things.** Its rule was "under ~0.93 and
  the line stops". A yes/no ranker ties every pair whose two chips share an
  answer, and those pairs count half. So 0.878 is a *lower* bound on the
  owner's ceiling, not that ceiling.
- **Like for like, the owner leads.** Cut to a yes/no, the teacher trails
  the owner's first answer by +0.129, with the lower bound well above zero.
  Kept continuous, it trails by +0.051 [-0.061, +0.183]. That interval is
  wide, but its point is three times the +0.016 that separated head and
  teacher in § 14gg.
- **The flips are symmetric.** 17 one way and 18 the other, so the owner is
  not drifting more lenient or strict. The ~9.5% of chips that flip are
  borderline mentions, and no labelling rule fixes those.
- **This subset is hard.** The teacher reads 0.828 here against 0.889 on
  the deck. The intervals are over 47 cards, and the subset's absolute
  level does not transfer.

So the deck's label noise does not bind at 0.889. A better scorer than the
teacher would still show on the owner's answers, and the content line does
not stop on this read. Part 1 had already ruled out the vector (§ 14gg) and
the teacher at score time (§ 14gi). The headroom is in the teacher's own
errors. No lever measured so far reaches it: a combiner fit on the owner's
chips was +0.004 alone (§ 14gg). So the gap is real but has no candidate,
and this read does not create one.
