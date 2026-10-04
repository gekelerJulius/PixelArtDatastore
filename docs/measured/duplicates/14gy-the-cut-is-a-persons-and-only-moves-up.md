# § 14gy. After the rescore every suspect has a cosine, and the cut a person sets can only move up: 0.995 releases 233,432 of 653,257, 0.95 holds 14,556 more (2026-10-04)

Entry 16 part 2. Before a person can set the cut that holds suspects back, the
cut has to mean something on every edge: 376,475 suspect edges had no cosine
(a side embedded after the last `dupes.rescore`), and `last()` holds a NULL
edge whatever the cut is. `pad-job-rescore` re-scored 1,668,939 edges on the
CPU (the 18 GB matrix does not fit beside the pipeline) and `propose` rewrote
653,413 live `veto` pairs.

`probes/suspect_cut.py`, read-only, pipeline up:

```
at 0.99: 1,308,176 edges, 653,257 suspects, 0 edges with no cos, 502,291 seeds
  veto 653,412   arrival 647,573   dedupe 4,123   dhash 1,588   phash 1,479
suspects held:  0.95 667,813  0.97 663,211  0.98 659,170  0.985 656,448
                0.99 653,257  0.995 419,825  0.999 143,943
star size (suspects per seed): 1: 399,233 | 2: 74,616 | 3-4: 24,256
                               5-9: 3,878 | 10-24: 295 | 25-99: 13
```

Readings:

* **Live suspects 717,487 -> 653,257** (-64,230) with no rule changed: those
  were held on a NULL cosine and score under 0.99 once both sides have a
  vector.
* **The ladder is lopsided by construction.** `arrive` and `propose` only
  store an edge at >= `VETO`, so a cut below 0.99 finds the 14,556 extra
  suspects the hash origins left behind, and nothing more. Above it the
  population moves: 0.995 releases 233,432 suspects to the captioners and
  0.999 releases 509,314.
* **What a person would be trading.** Of the judged pairs with an edge, the
  share a person called the same image (copy or recolour) is 42/50 at 0.99
  [0.709, 0.928] and 27/28 at 0.995 [0.817, 0.999] (`group_stats`, exact
  intervals). Both rows are too thin to pick a cut on: the group deck exists
  to grow them.
* **A star, not a component, is the card.** The largest connected component
  is 77,637 images chained one near-copy at a time. The largest star is under
  100 images, and 79% of seeds have exactly one suspect, so a 24-image grid
  shows the whole star 99.99% of the time.

Built on it (owner, 2026-10-04): `settings.dupe_cut`, which `dupes.CUT`
reads as an InitPlan (one index probe per statement, `first()` at 15.9 ms), so
a cut set from `/pairs?draw=groups` reaches the running lanes without a
restart. The group card on the same page writes `different` for a tapped
member, the proof for a proved copy or recolour, and `frame` for the rest, and
it puts the frames in a `frames` group with the seed as rep. No cut has been
set: `VETO` still holds.
