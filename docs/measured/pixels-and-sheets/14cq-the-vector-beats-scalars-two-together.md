# § 14cq. The vector beats the scalars, the two together beat the vector, and cutting the near-duplicates widens the gap rather than closing it


§ 14cp measured entry 45's yardstick at n=272, got an interval that straddled
zero, and named the remedy: half-width ±0.031, resolving +0.0193 needs n≈**700**.
450 uniform cards were dealt in one draw and hand-labelled. The prediction held.

Same form as § 14cp - every arm trains on the biased strata only, is read on the
unbiased random stratum alone, and is paired on identical cards, so no arm is
scored on what it fitted. 6,062 cards paired, **754** held out (329 reject / 425
keep). `C` by CV on the training portion, never touching the held-out cards.

| instrument | width | held-out AUC | C |
|---|---|---|---|
| 22 scalars + cos | 22 | 0.9198 | 1.0 |
| 1152-d embedding | 1,152 | 0.9430 | 0.001 |
| both, concatenated | 1,174 | **0.9441** | 0.001 |

Paired bootstrap, 2,000 resamples, all three arms read on the same resample:

| difference | point | 95% CI | |
|---|---|---|---|
| embedding − scalars | **+0.0232** | [+0.0078, +0.0390] | excludes zero |
| both − scalars | **+0.0243** | [+0.0090, +0.0397] | excludes zero |
| both − embedding | **+0.0011** | [+0.0001, +0.0021] | excludes zero |

**1. Entry 45's yardstick clears.** The stored vector ranks rejects better than
the 22 hand scalars on a uniformly drawn sample, +0.0232 with an interval clear
of zero. It is only askable because entry 44 stopped `retire` deleting the
positive class.

**2. The winner is both, not the vector.** +0.0011 over the embedding alone is
small but its interval excludes zero, so the scalars are **not** redundant: they
carry something 1,152 semantic dimensions do not, which is what § 14cn already
showed when `opaque_area` was worth 2.15x the fire set at equal precision. The
cheap reading - "the embedding wins, drop the scalars" - is the wrong one, and
the scalars are already computed and already in the snapshot. Note this margin
is held down by the form: one shared `C` lands at the vector's 0.001, 1000x the
scalars' own, so 22 columns are penalised at the strength 1,152 demand. A
per-block penalty can only raise +0.0011, not lower it.

> **Superseded by § 14cr.** At n=803 this margin reads +0.0010 [−0.0000,
> +0.0020] and straddles zero. The point estimate barely moved; the interval was
> always sitting on zero. "The scalars are not redundant" is **not** supported -
> the margin is simply unresolvable at this n. The rest of this § stands, and
> keeping both feature sets is still right for reasons that do not rest on it.

**3. Variant leakage was flattering the scalars, not the vector.** A copy,
recolour or frame sits at p50 cosine 0.98980 from its sibling (§ 13) and the
corpus holds 96,084 live suspects, so a held-out card whose variant was trained
on is nearly free for a vector arm - the shape of the trap that took wd from
0.8546 pooled to 0.3382 non-circular. Cutting the held-out set by its nearest
training-card cosine:

| cut | n | 22 scalars | embedding | both | gap |
|---|---|---|---|---|---|
| none | 754 | 0.9198 | 0.9430 | 0.9441 | +0.0232 |
| < 0.99 | 740 | 0.9191 | 0.9425 | 0.9436 | +0.0234 |
| < 0.98 | 698 | 0.9181 | 0.9386 | 0.9399 | +0.0205 |
| < 0.95 | 463 | **0.8728** | **0.9168** | 0.9191 | **+0.0440** |

The gap does not collapse, it nearly doubles: the scalars lose 0.047 when their
near-duplicates are removed and the vector loses 0.026. Nearest-neighbour cosine
over the held-out set is p50 **0.9364**, so most cards were never near-duplicates
of anything trained on. The subset is a robustness check and not the headline -
cutting on "no similar training card" removes dense regions of the corpus, which
is its own selection, and no interval was computed on it.

**4. Cross-section AUCs are not comparable; only the paired differences are.**
The scalar arm reads 0.9198 here against § 14cp's 0.8791 and § 14co's 0.8719.
Nothing about the scalars changed: the training set grew 5,079 -> 6,062 cards
and the held-out sample is a different, larger, easier-mixed 754. Compare the
differences across sections, never the levels.

**5. A by-product: the unbiased reject rate is 329/754 = 43.6%.** Drawn over the
scored population rather than the raw corpus and pooled across versions whose
pools differ slightly, so not a corpus-wide constant - but the largest uniform
sample this loop has had, against the 280 § 14co priced the question on.

Nothing was retired for this and nothing is wired: the bar stays entry 43's two
looks at lb >= 0.95. Produced by `probes/suspects_embed.py`.
