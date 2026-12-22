# § 14gm. `pixel_nouns` tags the live corpus with nouns outside the 2,000 at precision@50 0.848 [0.800, 0.890], against 0.726 for `pixel` (2026-10-02)

Entry 113 asked whether `emb_pixel_nouns`' text tower can make any noun a
content tag. The question is precision at the top of the whole live corpus,
which § 14gf's deck AUC on 56 nouns does not answer.

**Setup** (`probes/content_distill.py opennouns rank|ask|read`).

- **Nouns.** 50 nouns mined from 269,624 merged captions. Each is:
  - outside the wide vocabulary;
  - at df >= 3 in that sample;
  - a physical entity in at least one WordNet sense.

  They are drawn 10 per log-df band (3-6, 6-12, 12-23, 23-46, 46-90). The
  physical-entity filter is loose: "hope", "force" and "personality" pass
  through some sense. VOCAB_SAMPLE's 30k captions held only 430 candidates,
  all at df 3-5, so the larger sample was needed.
- **Ranking.** "pixel art of a {noun}" is scored against all 7,858,173 live
  `emb_image` vectors, on the CPU.
- **Samples.** For each noun:
  - the top 50 under `pixel_nouns`;
  - the top 50 under `pixel`;
  - 50 drawn at random from `pixel_nouns`' ranks 1,000-10,000.
- **Judge.** qwen3-vl's image-first yes/no, counted yes at P(yes) > 0.5.
  That was 6,817 asks in 12 minutes: 541 img/min at one noun per image,
  9.1 req/s, with the card at 82-100% and ~190W.
- **Intervals.** Bootstraps over nouns.

```
top 50 pixel_nouns     0.848 [0.800, 0.890]
top 50 pixel           0.726 [0.660, 0.792]
ranks 1k-10k           0.465 [0.388, 0.534]   (pixel_nouns)
pixel_nouns - pixel    +0.122 [+0.068, +0.180]
```

The worst nouns under `pixel_nouns`:

| Noun | Precision@50 |
| --- | --- |
| mainland | 0.24 |
| designer | 0.46 |
| stilt | 0.50 |
| hauberk | 0.60 |
| neutral | 0.62 |
| cavity | 0.62 |

Nine nouns read 1.00, among them taxi, musician, rampart and headstone.
Under `pixel` the gains are largest on "dairy" (0.20 -> 0.90), "stamina"
(0.14 -> 0.78) and "opponent" (0.36 -> 0.92).

**Reading.**

- **The gate passes.** The point is 0.848 >= 0.80, and the lower bound,
  0.800, is above `pixel`'s 0.726.
- **The judge is also the teacher.** `pixel_nouns` was tuned on qwen3-vl's
  P(yes), but for other nouns. That shares the judge's leniency without
  giving the answers away. Part of the +0.122 may still be "agrees with
  qwen3-vl's taste" rather than "right". An owner's 100-chip read of one
  noun's top 50 would bound that, and has not been done.
- **No fixed rank is a cut.** Ranks 1k-10k are still 47% yes, so a fixed
  top-k is not a calibrated tag. Where precision crosses a bar differs by
  noun: taxi is 0.28 there, maw 1.00. A stored tag would need a per-noun cut,
  and a per-noun cut needs asks.
- **Computed on query, not stored.** A noun costs one text forward plus a
  pass over the vectors, which is seconds once they are resident. That is
  the shape of 111's search with a top-k, not an `image_facts` row per noun.
  The corpus pass that 113 would have booked is therefore not the next step.
  The next step is serving the query, and it waits on the same owner's call
  as 111: putting `emb_pixel_nouns` behind `embed.search`.
