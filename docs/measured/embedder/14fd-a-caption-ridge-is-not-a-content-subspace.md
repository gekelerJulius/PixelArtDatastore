# 14fd. A caption ridge does not name a content subspace (2026-09-28)

TODO 81 asked for "content" defined positively: fit `W: emb_image -> text
vector of the caption's subject` in closed form, take its row space as the
content span, and check it against the subtractive one (§ 14ed / § 14ee's
complement of colour+medium) and a random span at matched rank. **Every
reading of the fit ties random on the two reads that decide it** - KnownWorld
class cat@1 and § 14ee's neighbour material - and the entry is ruled out.

Scripts: `probes/content_ridge.py` (fit, bases, energies) and
`probes/content_eval.py` (the four reads); log `logs/pad-job-content-eval2.log`.

## The fit

* **Target.** `merged`'s first sentence with the medium/style vocabulary,
  viewpoint words **and colour words** stripped (owner, 2026-09-27), clause
  by clause - "broken sword", "bow and arrow weapon, blocks forming a
  bird-like shape on the handle". Encoded with the SigLIP2 text tower on the
  card: 269,832 live rows with `clean_path` and a stored vector, ~750
  strings/s at 100% util (the CPU tower did ~10/s beside the pipeline).
* **Two arms**, per the owner: unweighted, and weighted by *captioner
  agreement* - the text-tower cosine of the stripped `merged` against
  florence2 (present on 0.910 of rows, mean 0.504) and qwen3-vl (0.672,
  0.627); author titles were present on 97 rows and carry nothing. p10/p50/p90
  of the weight 0.334 / 0.563 / 0.753. **No image cosine** in the weight: it
  would let SigLIP2 vouch for the rows SigLIP2 is being fitted on, and entry
  102 (whether the two fail on the same images) is unmeasured.
* **Held-out cos(prediction, caption vector)**, 50,000 rows by md5 tail:
  unweighted 0.7277 at n=219,832, λ=1e-4; agreement 0.7264. A shuffled-target
  fit reaches **0.5653** - the mean caption vector - so the image explains
  0.16 cos above the floor. The learning curve is flat: 20k -> 80k +0.011,
  80k -> 220k +0.0026. The full 7M rows the entry proposed would not change
  the map.

## Three readings of one map

* **W's singular vectors**, and **`-rrr`** (reduced-rank: the image directions
  that predict the top-r text directions). Both are *clean* by construction:
  0.001-0.002 of their energy in colour-64 (chance 0.056), 0.001-0.003 in
  medium (chance 0.0052), and nearly orthogonal to the subtractive span
  (0.014 / 0.027 of energy inside its top-256, chance 0.222; median principal
  angle 84-88°). A ridge weights by `(XᵀX)⁻¹`, so its row space lives in the
  image's *low*-variance directions - which is why it misses colour, and also
  why keeping only it throws away the directions retrieval ranks on.
* **`-load`** (PLS loadings, `XᵀX Wᵀ U_r`: the high-variance image directions
  that co-vary with the prediction). The reverse failure: 0.44 of its top-16
  energy is colour-64, 0.41 is inside subtractive top-16, and at r=256 it is
  within 20° of the subtractive span. It rediscovers the image's own principal
  axes.

The two arms are indistinguishable everywhere below (weighting moved no row by
more than its interval), so the tables quote the unweighted one.

## The reads (paired bootstrap over items, 95%)

**KnownWorld cat@1**, 105 live sprites, 8 classes, stored 0.8476:

| r | W | rrr | load | subtractive | random |
|---|---|---|---|---|---|
| 16 | -0.029 [-0.095,+0.029] | -0.029 | +0.010 [-0.048,+0.067] | -0.010 | -0.086 [-0.171,-0.010] |
| 64 | +0.000 [-0.048,+0.048] | -0.048 [-0.105,+0.010] | +0.010 [-0.038,+0.057] | -0.019 | -0.010 |
| 256 | -0.019 | -0.019 | +0.000 | +0.000 | +0.029 [+0.000,+0.057] |

**§ 14ee neighbour material ("any")**, 365 opus subjects against a
766,031-image pool, stored 0.4658:

| r | W | rrr | load | subtractive | random |
|---|---|---|---|---|---|
| 16 | -0.104 [-0.151,-0.058] | -0.082 | -0.080 | -0.077 | -0.181 |
| 64 | -0.030 [-0.074,+0.016] | -0.027 | -0.022 | -0.011 | -0.022 |
| 128 | -0.016 | -0.011 | +0.016 [-0.014,+0.047] | +0.008 | +0.016 [-0.022,+0.052] |
| 256 | -0.003 | +0.014 [-0.030,+0.055] | +0.000 | +0.016 | +0.003 |

**Recolour cat@1**, § 14ed's 20,000 held-out family images, stored 0.6918:
W/rrr +0.115 to +0.128 at r ≥ 64, load +0.006 to +0.015, subtractive
**+0.191 to +0.195**, random ±0.01. The content span does part of what
dropping colour does - it has no colour in it - and less of it than the
complement, which keeps everything *else* the family shares.

**Kind head**, 1,925 `human_medium` labels, 7 kinds, chance 0.143, stored
0.719: W/rrr fall to 0.07-0.31, subtractive to 0.076, load keeps 0.39-0.61
(it is the principal axes, so it keeps what the head reads), random 0.14-0.42.
Medium does leave the content spans - the one read that behaved as specified.

## What the null bounds

The probe is not blind on retrieval: the same four arms separate by +0.19 on
recolour and by 0.5 on the kind head. On the discriminating reads, the
intervals exclude a content-span gain over the stored vector of **more than
+0.067 KnownWorld cat@1 (7.9% of the 0.85 base) and +0.055 neighbour material
(12% of 0.47)** at any rank, and no content arm beats random at the same rank
by more than its own interval. The effect that would have mattered is § 14ed's
+0.28 on recolour, the size a real nuisance removal gives; the widest upper
bound on a content arm is a quarter of that, and its point estimate ties the
random line.

The reason is on the first line of the fit: a subject caption is 0.16 cos
of image signal above its own mean. What `emb_image` knows about a
sprite's subject is spread thinly through directions that also carry
composition and style, and a 1152 -> 1152 linear map with a flat learning
curve at 220k rows cannot cut it out. That agrees with § 14eh, where the
same basis could not tell a right caption from a wrong one.

## Consequences

* Entry 81 is ruled out as a *linear projection of `emb_image`*, and § 14fe
  rules out a nonlinear head as well. "Content" for
  the generator's conditioning comes from text instead: the caption subject
  itself (entry 101's tagger, which shares this probe's `strip`) or the text
  tower's vector of it, not a span of the image vector.
* Entry 103 no longer has a content map to project out. Its style subspace is
  fitted against authors and scored on triplets, and it keeps the subtractive
  colour projection (§ 14ed), which *is* licensed.
* Entry 82's "content is the remainder of a catalogue" holds as a remainder,
  not as a named axis. This fit is the evidence that the remainder cannot be
  named linearly.
