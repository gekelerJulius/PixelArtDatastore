# § 14hb. The shared caption plus the member's own distinctive tags matches the member's own merge on content, for no card: +0.072 [+0.033, +0.110] over the shared caption, and within ±0.045 of A (2026-10-04)

§ 14ha left entry 17 choosing between A (each member's own merge, ≥44.7h of
card) and C by filter (the rep's merge with colour words stripped, ~0). On
`pixel_nouns` C trails A by 0.070. This section asks whether text that
already exists for every member can close that gap. florence2 and wd-tagger
are tier-0 stages and run on every image, members included.

Same sample, ruler and bootstrap as § 14ha: 485 members in 436 families, R@1
among 20 non-family neighbours, colour words stripped from every arm, 5,000
family draws. Script: `probes/recolour_caption.py sources`, `remerge` (the
card), then `close [strict]`.

**Arms**, each built on the rep's merge (C):

1. C plus all of the member's wd tags, in either order.
2. C plus the member's florence2 caption.
3. The member's *diff tags* (its wd tags that the rep's wd output lacks; p50 4
   per member, none for 9%) prepended to C.
   * 3s: the same, with every tag that names a colour dropped (catches
     "green skin" and "colored skin").
   * 3r, the control: the rep's tags the member lacks, in the same place.
4. The control for 1: C plus the rep's own tags.
5. A text-only re-merge on qwen3-vl. Its input is the rep's merge plus the
   member's florence2 and wd output, with no image. It ran at 195 calls/min
   against 62 for vision `attrs`.
6. Search only, since it is not a string: the vectors of C and the member's
   tags averaged.

```
R@1 of the member, colour stripped     siglip2                  pixel_nouns
A own merge                            0.223                    0.313
C filter (rep merge)                   0.202                    0.243
1  C + member tags (94% over 64 tok)   0.169                    0.282
2  C + member florence2                0.175                    0.245
3  diff tags + C                       0.233                    0.309
3s diff tags, colour tags out + C      0.235                    0.315
3r control: rep-diff tags + C          0.179                    0.245
4  control: rep tags + C               0.157                    0.280
5  text re-merge                       0.204                    0.301
6  fused vectors (search only)         0.227                    0.351
3s - C                                +0.033 [-0.002, +0.068]  +0.072 [+0.033, +0.110]
3s - A                                +0.012 [-0.030, +0.055]  +0.002 [-0.041, +0.045]
3  - 3r                               +0.054 [+0.018, +0.090]  +0.064 [+0.020, +0.110]
5  - C                                +0.002 [-0.030, +0.033]  +0.058 [+0.021, +0.094]
mirror, R@1 of the rep:  C 0.328, 3 0.260, 3r 0.346 (pixel_nouns)
strict filter:  3s - A  +0.010 [-0.030, +0.051]  +0.000 [-0.043, +0.043]
                3s - C  +0.027 [-0.006, +0.061]  +0.064 [+0.026, +0.103]
```

Readings:

* **The diff tags close the gap.** 3s against C is +0.072 [+0.033, +0.110] on
  `pixel_nouns`, the whole of A's 0.070 lead, and lands on A: +0.002
  [-0.041, +0.045]. That bound is ±0.045, about two thirds of the gap it
  closes. So "ties A" is the point estimate on both towers, not a TOST at a
  tight margin. On SigLIP2 it is ahead of A by +0.012.
* **The gain comes from what the member's tags say, not from adding tags.**
  The control (3r) puts the rep's diff tags in the same slot. It does nothing
  on the member (+0.002) and helps on the rep (0.346 against 0.328), while 3
  costs the rep (0.260). The member's distinctive tags are about the member,
  which is the same mirror § 14ha used to show that A's lead was a fit to the
  image.
* **That lead is not colour carried by other words.** Dropping every tag that
  names a colour (3s) keeps the whole lead, and so does the strict filter.
  What is left is what the tagger read differently on the recolour ("robot",
  "no humans", "lance" against "knight"), which is about the drawing.
* **All of the member's tags are worse than its diff tags.** Arm 1 is long:
  94% of captions run past the 64-token tower and lose their end. Arm 4 shows
  that most of what tags add on `pixel_nouns` comes from any tags. The diff is
  short and holds only what is the member's own.
* **The text re-merge (5) reaches A on `pixel_nouns` (-0.012) but not on
  SigLIP2 (+0.002 over C).** It costs 14.2h of card for 166,253 members, so
  the diff tags, which cost nothing, dominate it.
* **The fused vectors (6) beat A on `pixel_nouns`, +0.037 [-0.008, +0.084].**
  That is for `pad search` only, as a later question. A generator reads a
  string.

**Cost.** wd-tagger already runs on every image (48,329 of 166,253 members so
far, in the pipeline's pending set). The arm is a set difference and a
concatenation at read time, so nothing is written to the store and nothing
new is called.

Nothing deployed moves. Arm 3s is built as `variants.captions`, read-time
only: on this sample it was the scored text word for word for 483 of 485 members,
until § 14hc replaced the word filter with a phrase cut (-0.010 [-0.032, +0.012]).
